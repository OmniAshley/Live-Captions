"""Shared, streaming PCM conversion used by live capture and WAV replay."""
from dataclasses import dataclass
from time import perf_counter
import wave

import numpy as np
import soxr

from audio.loopback import AudioChunk, stream_system_audio
from config import AudioConfig

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2


@dataclass(frozen=True)
class AudioFrame:
    pcm: bytes
    start_s: float
    end_s: float
    captured_at: float


def pcm_levels(pcm):
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if not samples.size:
        return {"rms": 0.0, "peak": 0.0, "clipped_fraction": 0.0}
    return {"rms": float(np.sqrt(np.mean(samples * samples))),
            "peak": float(np.max(np.abs(samples))),
            "clipped_fraction": float(np.mean(np.abs(samples) >= 0.999))}


def wav_chunks(path, frames_per_buffer=4096):
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != 2 or source.getcomptype() != "NONE":
            raise ValueError("Replay requires an uncompressed 16-bit PCM WAV file")
        while pcm := source.readframes(frames_per_buffer):
            yield AudioChunk(pcm, source.getframerate(), source.getnchannels(), perf_counter())


def stream_frames(chunks=None, config=None, stop_event=None):
    """Convert to mono 16 kHz without resetting the resampler at chunk boundaries."""
    config = config or AudioConfig()
    if chunks is None:
        chunks = stream_system_audio(config, stop_event)
    source_format = None
    resampler = None
    buffer = bytearray()
    frame_index = 0
    captured_at = 0.0

    def frames_from_buffer(final=False):
        nonlocal frame_index
        # Preserve a partial final frame by zero-padding, at most 19.94 ms.
        if final and buffer and len(buffer) % FRAME_BYTES:
            buffer.extend(bytes(FRAME_BYTES - len(buffer) % FRAME_BYTES))
        while len(buffer) >= FRAME_BYTES:
            pcm = bytes(buffer[:FRAME_BYTES])
            del buffer[:FRAME_BYTES]
            start = frame_index * FRAME_MS / 1000
            frame_index += 1
            yield AudioFrame(pcm, start, frame_index * FRAME_MS / 1000, captured_at)

    def append_samples(converted):
        buffer.extend(np.clip(np.rint(converted * 32768.0), -32768, 32767)
                      .astype("<i2").tobytes())

    for chunk in chunks:
        if stop_event is not None and stop_event.is_set():
            break
        if chunk.sample_rate <= 0 or chunk.channels < 1:
            raise ValueError("Invalid input audio format")
        if len(chunk.pcm) % (2 * chunk.channels):
            raise ValueError("PCM chunk contains an incomplete multichannel sample")
        current_format = (chunk.sample_rate, chunk.channels)
        if source_format is None:
            source_format = current_format
            if config.channel is not None and config.channel >= chunk.channels:
                raise ValueError(f"Channel {config.channel} is unavailable; input has {chunk.channels} channels")
            if chunk.sample_rate != SAMPLE_RATE:
                resampler = soxr.ResampleStream(chunk.sample_rate, SAMPLE_RATE, 1,
                                               dtype="float32", quality="HQ")
        elif current_format != source_format:
            raise RuntimeError("Audio format changed; restart capture for the new output device")
        captured_at = chunk.captured_at
        samples = np.frombuffer(chunk.pcm, dtype="<i2").reshape(-1, chunk.channels).astype(np.float32)
        if not samples.size:
            continue
        mono = samples.mean(axis=1) if config.channel is None else samples[:, config.channel]
        mono = np.ascontiguousarray(mono * (config.gain / 32768.0), dtype=np.float32)
        append_samples(resampler.resample_chunk(mono) if resampler else mono)
        yield from frames_from_buffer()

    if resampler is not None:
        append_samples(resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True))
    yield from frames_from_buffer(final=True)
