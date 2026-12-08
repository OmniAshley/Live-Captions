"""Capture -> ASR -> translation orchestration, independent of Qt."""
from dataclasses import dataclass
import logging
from threading import Event, Thread
from time import perf_counter

from asr.jobs import JobMailbox
from asr.quality import assess_transcription, validate_translation
from asr.whisper_client import WhisperClient
from audio.frames import stream_frames, wav_chunks, pcm_levels
from audio.vad import SpeechSegmenter
from translation.argos_engine import ArgosEngine, TranslationUnavailableError
from ui.events import SubtitleEvent

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranslationJob:
    utterance_id: int
    stage: str
    text: str
    source_language: str | None
    start_s: float
    end_s: float
    asr_seconds: float


class Pipeline:
    def __init__(self, settings, diagnostics, publish, *, replay=None,
                 recognizer=None, translator=None, frames=None, segmenter=None):
        self.settings, self.diagnostics, self.publish = settings, diagnostics, publish
        self.replay, self.frames, self.segmenter = replay, frames, segmenter
        self.recognizer, self.translator = recognizer, translator
        self.stop_event = Event()
        self.finished = Event()
        self.asr_jobs = JobMailbox(settings.max_pending_finals)
        self.translation_jobs = JobMailbox(settings.max_pending_finals)
        self.failed = False
        self.translation_errors = 0
        self.threads = []

    def _fatal(self, stage):
        self.failed = True
        log.exception("%s failed", stage)
        self.stop()

    def start(self):
        for name, target in (("TranslationWorker", self._translate),
                             ("ASRWorker", self._recognize), ("AudioWorker", self._capture)):
            thread = Thread(name=name, target=target, daemon=True)
            self.threads.append(thread)
            thread.start()

    def stop(self):
        self.stop_event.set()
        # A user stop cancels pending work. Natural EOF instead drains in order.
        self.asr_jobs.close(discard=True)
        self.translation_jobs.close(discard=True)

    def join(self, timeout=5.0):
        deadline = perf_counter() + timeout
        for thread in self.threads:
            thread.join(max(0, deadline - perf_counter()))
        alive = [thread.name for thread in self.threads if thread.is_alive()]
        if alive:
            log.warning("Still stopping: %s; an in-flight model/HTTP call cannot be interrupted", alive)
        return not alive

    def _capture(self):
        try:
            segmenter = self.segmenter or SpeechSegmenter(self.settings.vad)
            frames = self.frames
            if frames is None:
                chunks = wav_chunks(self.replay) if self.replay else None
                frames = stream_frames(chunks, self.settings.audio, self.stop_event)
            interval = self.settings.diagnostics.meter_interval_seconds
            next_meter = interval
            frame_count = voiced_count = 0
            energy = peak = clipped = 0.0
            for frame in frames:
                if self.stop_event.is_set():
                    break
                clips = segmenter.push(frame)
                levels = pcm_levels(frame.pcm)
                frame_count += 1
                voiced_count += int(segmenter.last_is_speech)
                energy += levels["rms"] ** 2
                peak = max(peak, levels["peak"])
                clipped += levels["clipped_fraction"]
                if frame.end_s >= next_meter:
                    rms = (energy / frame_count) ** 0.5
                    self.diagnostics.event("audio_meter", time_s=frame.end_s, rms=rms,
                                           peak=peak, speech_fraction=voiced_count / frame_count,
                                           clipped_fraction=clipped / frame_count)
                    log.info("Audio RMS=%.5f peak=%.3f voiced=%.0f%%", rms, peak,
                             100 * voiced_count / frame_count)
                    if peak == 0:
                        log.warning("Captured silence: check the output device and selected channel")
                    if clipped / frame_count > 0.01:
                        log.warning("Audio is clipping: reduce audio.gain or playback volume")
                    frame_count = voiced_count = 0
                    energy = peak = clipped = 0.0
                    next_meter = frame.end_s + interval
                for clip in clips:
                    self._submit_clip(clip)
            if not self.stop_event.is_set():
                for clip in segmenter.flush():
                    self._submit_clip(clip)
            self.diagnostics.event("capture_finished", discarded_short_segments=segmenter.discarded_short)
        except Exception:
            self._fatal("Audio capture")
        finally:
            self.asr_jobs.close()

    def _submit_clip(self, clip):
        self.diagnostics.save_clip(clip)
        self.diagnostics.event("speech_clip", utterance_id=clip.utterance_id, stage=clip.stage,
                               start_s=clip.start_s, end_s=clip.end_s, speech_ms=clip.speech_ms,
                               end_reason=clip.end_reason, **pcm_levels(clip.pcm))
        # Replay uses backpressure so files cannot outrun the bounded live queue.
        self.asr_jobs.submit(clip, block=bool(self.replay))

    def _recognize(self):
        recognizer = None
        try:
            recognizer = self.recognizer or WhisperClient(self.settings.whisper)
            while (clip := self.asr_jobs.receive()) is not None:
                if self.stop_event.is_set():
                    break
                started = perf_counter()
                result = recognizer.transcribe(clip)
                elapsed = perf_counter() - started
                decision = assess_transcription(result, clip.end_s - clip.start_s, self.settings.quality)
                self.diagnostics.event("asr_response", level=logging.DEBUG,
                                       utterance_id=clip.utterance_id, stage=clip.stage, response=result.raw)
                self.diagnostics.event("asr_result", utterance_id=clip.utterance_id, stage=clip.stage,
                                       language=result.language, text=decision.text,
                                       accepted=decision.accepted, reasons=decision.reasons,
                                       seconds=elapsed, realtime_factor=elapsed / max(.02, clip.end_s - clip.start_s))
                if not decision.accepted:
                    log.info("ASR rejected #%s: %s", clip.utterance_id, decision.reasons)
                    continue
                self.translation_jobs.submit(
                    TranslationJob(clip.utterance_id, clip.stage, decision.text, result.language,
                                   clip.start_s, clip.end_s, elapsed), block=bool(self.replay))
        except Exception:
            self._fatal("Whisper transcription")
        finally:
            try:
                if recognizer is not None:
                    recognizer.close()
            finally:
                self.translation_jobs.close()

    def _translate(self):
        try:
            translator = self.translator or ArgosEngine(self.settings.translation)
            while (job := self.translation_jobs.receive()) is not None:
                if self.stop_event.is_set():
                    break
                translated = error = None
                started = perf_counter()
                should_translate = self.settings.translation.backend != "none" and (
                    job.stage == "final" or self.settings.translation.translate_previews)
                if should_translate:
                    try:
                        if job.source_language is None:
                            raise TranslationUnavailableError("Whisper did not report a source language; set --source hi")
                        translated = translator.translate(job.text, job.source_language,
                                                          self.settings.translation.target)
                        valid, reason = validate_translation(translated, self.settings.translation.target,
                                                             job.text, self.settings.quality)
                        if not valid:
                            raise TranslationUnavailableError(reason)
                    except Exception as exc:
                        error, translated = str(exc), None
                        self.translation_errors += 1
                        log.exception("Translation failed for #%s; preserving source text", job.utterance_id)
                elapsed = perf_counter() - started
                event = SubtitleEvent(job.utterance_id, job.stage, job.text, translated,
                                      job.source_language, self.settings.translation.target,
                                      job.start_s, job.end_s, job.asr_seconds, elapsed, error)
                self.diagnostics.event("subtitle", **vars(event))
                self.publish(event)
        except Exception:
            self._fatal("Subtitle publication")
        finally:
            self.finished.set()
