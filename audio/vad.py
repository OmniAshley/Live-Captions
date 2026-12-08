"""Incremental speech segmentation with configurable timings and explicit EOF flush."""
from collections import deque
from dataclasses import dataclass
from math import ceil

from audio.frames import AudioFrame, SAMPLE_RATE, FRAME_MS, FRAME_BYTES, pcm_levels
from config import VadConfig


@dataclass(frozen=True)
class SpeechClip:
    utterance_id: int
    stage: str
    pcm: bytes
    start_s: float
    end_s: float
    captured_at: float
    speech_ms: int = 0
    end_reason: str = ""


class SpeechSegmenter:
    def __init__(self, config=None, vad=None):
        self.config = config or VadConfig()
        if vad is None:
            import webrtcvad
            vad = webrtcvad.Vad(self.config.mode)
        self.vad = vad
        self.pre_roll = deque(maxlen=ceil(self.config.pre_roll_ms / FRAME_MS))
        self.utterance_id = 0
        self.last_is_speech = False
        self.last_rms = 0.0
        self.discarded_short = 0
        self._reset()

    def _reset(self):
        self.frames = []
        self.pre_roll.clear()
        self.start_streak = self.voiced_frames = self.silent_frames = 0
        self.last_preview_ms = 0
        self.continuing = False

    def _make_clip(self, stage, reason=""):
        return SpeechClip(self.utterance_id, stage, b"".join(f.pcm for f in self.frames),
                          self.frames[0].start_s, self.frames[-1].end_s,
                          self.frames[-1].captured_at, self.voiced_frames * FRAME_MS, reason)

    def flush(self, reason="end_of_stream"):
        events = []
        if self.frames:
            if self.voiced_frames * FRAME_MS >= self.config.min_speech_ms:
                events.append(self._make_clip("final", reason))
            else:
                self.discarded_short += 1
        self._reset()
        return events

    def push(self, frame: AudioFrame):
        if len(frame.pcm) != FRAME_BYTES:
            raise ValueError(f"VAD requires exactly {FRAME_BYTES} bytes per 20 ms frame")
        self.last_rms = pcm_levels(frame.pcm)["rms"]
        # Feed even quiet frames to WebRTC to preserve detector state.
        detected = self.vad.is_speech(frame.pcm, SAMPLE_RATE)
        speech = self.last_is_speech = detected and self.last_rms >= self.config.min_rms
        if not self.frames:
            self.pre_roll.append((frame, speech))
            self.start_streak = self.start_streak + 1 if speech else 0
            if self.continuing or self.start_streak * FRAME_MS >= self.config.start_trigger_ms:
                self.utterance_id += 1
                self.frames = [f for f, _ in self.pre_roll]
                self.voiced_frames = sum(v for _, v in self.pre_roll)
                self.silent_frames = 0 if speech else 1
                self.pre_roll.clear()
                self.continuing = False
            return []

        self.frames.append(frame)
        self.voiced_frames += int(speech)
        self.silent_frames = 0 if speech else self.silent_frames + 1
        elapsed_ms = len(self.frames) * FRAME_MS
        pause = self.silent_frames * FRAME_MS >= self.config.end_silence_ms
        limit = elapsed_ms >= self.config.max_speech_seconds * 1000
        if pause or limit:
            events = self.flush("silence" if pause else "duration_limit")
            # Start the next contiguous chunk immediately: don't lose the first
            # syllables waiting for another start trigger after a duration split.
            self.continuing = limit and not pause
            return events

        if (self.config.previews
                and self.voiced_frames * FRAME_MS >= self.config.min_speech_ms
                and elapsed_ms >= self.config.first_preview_ms
                and elapsed_ms - self.last_preview_ms >= self.config.preview_interval_ms
                and speech):
            self.last_preview_ms = elapsed_ms
            return [self._make_clip("preview")]
        return []
