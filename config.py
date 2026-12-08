"""Typed settings. Precedence: defaults < JSON < environment < CLI overrides."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import math
import os
from pathlib import Path
from urllib.parse import urlsplit


@dataclass
class AudioConfig:
    device: int | str | None = None  # WASAPI loopback index or unique name fragment
    channel: int | None = None      # None averages channels; otherwise zero-based
    gain: float = 1.0
    frames_per_buffer: int = 1024


@dataclass
class VadConfig:
    mode: int = 2
    min_rms: float = 0.002
    start_trigger_ms: int = 60
    pre_roll_ms: int = 240
    end_silence_ms: int = 600
    min_speech_ms: int = 240
    max_speech_seconds: float = 12.0
    previews: bool = False
    first_preview_ms: int = 2400
    preview_interval_ms: int = 1600


@dataclass
class WhisperConfig:
    url: str = "http://127.0.0.1:8080/inference"
    language: str = "hi"
    connect_timeout: float = 3.0
    read_timeout: float = 90.0
    beam_size: int = 5
    temperature: float = 0.0
    temperature_inc: float = 0.0
    no_speech_threshold: float = 0.6
    logprob_threshold: float = -1.0
    entropy_threshold: float = 2.4
    prompt: str = ""
    language_probabilities: bool = False


@dataclass
class QualityConfig:
    enabled: bool = True
    min_avg_logprob: float = -1.0
    max_no_speech_prob: float = 0.6
    max_chars_per_second: float = 50.0
    repetition_limit: int = 4


@dataclass
class TranslationConfig:
    backend: str = "argos"  # "none" displays source subtitles
    target: str = "en"
    translate_previews: bool = False
    allow_pivot: bool = False
    chunk_type: str = "MINISBD"
    device: str = "cpu"


@dataclass
class OverlayConfig:
    mode: str = "bilingual"
    screen: int = 0
    bottom_margin: int = 100
    preview_hold_ms: int = 2500
    final_hold_ms: int = 5000


@dataclass
class DiagnosticsConfig:
    directory: str = "logs"
    level: str = "INFO"
    save_audio: bool = False
    max_audio_clips: int = 50
    meter_interval_seconds: float = 2.0


@dataclass
class Settings:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    max_pending_finals: int = 8

    def validate(self):
        defaults = Settings()
        for section in fields(self):
            actual = getattr(self, section.name)
            default = getattr(defaults, section.name)
            if not hasattr(default, "__dataclass_fields__"):
                if type(actual) is not int or actual < 1:
                    raise ValueError(f"{section.name} must be a positive integer")
                continue
            for item in fields(default):
                value, expected = getattr(actual, item.name), getattr(default, item.name)
                name = f"{section.name}.{item.name}"
                if expected is None:
                    allowed = (int, str) if item.name == "device" else (int,)
                    if value is not None and type(value) not in allowed:
                        raise ValueError(f"Invalid type for {name}")
                elif type(expected) is float:
                    if type(value) not in (int, float) or not math.isfinite(value):
                        raise ValueError(f"{name} must be a finite number")
                elif type(value) is not type(expected):
                    raise ValueError(f"Invalid type for {name}")
        from asr.languages import normalise_language
        for section, key, allow_auto in ((self.whisper, "language", True),
                                         (self.translation, "target", False)):
            value = getattr(section, key).strip().lower()
            normalised = normalise_language(value)
            if not normalised and not (allow_auto and value == "auto"):
                raise ValueError(f"Unknown language: {value!r}; use a Whisper language code")
            setattr(section, key, normalised or "auto")
        if self.audio.channel is not None and self.audio.channel < 0:
            raise ValueError("audio.channel must be zero-based and nonnegative")
        if not 0 < self.audio.gain <= 20 or self.audio.frames_per_buffer < 1:
            raise ValueError("audio.gain must be in (0, 20]; buffer must be positive")
        if self.vad.mode not in range(4) or not 0 <= self.vad.min_rms <= 1:
            raise ValueError("VAD mode must be 0..3 and min_rms must be 0..1")
        for name in ("start_trigger_ms", "pre_roll_ms", "end_silence_ms",
                     "min_speech_ms", "first_preview_ms", "preview_interval_ms"):
            if getattr(self.vad, name) < 20:
                raise ValueError(f"vad.{name} must be at least 20 ms")
        if self.vad.pre_roll_ms < self.vad.start_trigger_ms:
            raise ValueError("vad.pre_roll_ms must cover start_trigger_ms")
        if self.vad.min_speech_ms < self.vad.start_trigger_ms:
            raise ValueError("vad.min_speech_ms must cover start_trigger_ms")
        if self.vad.max_speech_seconds * 1000 <= max(
                self.vad.pre_roll_ms, self.vad.min_speech_ms, self.vad.end_silence_ms):
            raise ValueError("vad.max_speech_seconds is too short for the VAD timings")
        url = urlsplit(self.whisper.url)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError("whisper.url must be an HTTP(S) inference URL")
        if min(self.whisper.connect_timeout, self.whisper.read_timeout) <= 0:
            raise ValueError("Whisper timeouts must be positive")
        if self.whisper.beam_size < 1 or min(self.whisper.temperature, self.whisper.temperature_inc) < 0:
            raise ValueError("Invalid Whisper decoding parameters")
        for value in (self.whisper.no_speech_threshold, self.quality.max_no_speech_prob):
            if not 0 <= value <= 1:
                raise ValueError("No-speech probabilities must be 0..1")
        if self.quality.min_avg_logprob > 0 or self.whisper.logprob_threshold > 0:
            raise ValueError("Log-probability thresholds must be <= 0")
        if self.whisper.entropy_threshold <= 0 or self.quality.max_chars_per_second <= 0:
            raise ValueError("Entropy and character-rate limits must be positive")
        if self.quality.repetition_limit < 3:
            raise ValueError("quality.repetition_limit must be at least 3")
        if self.translation.backend not in ("argos", "none"):
            raise ValueError("translation.backend must be argos or none")
        if self.translation.chunk_type not in ("DEFAULT", "MINISBD", "STANZA", "SPACY", "NONE"):
            raise ValueError("Unknown Argos chunk_type")
        if self.translation.device not in ("cpu", "cuda", "auto"):
            raise ValueError("Unknown Argos device")
        if self.overlay.mode not in ("bilingual", "translated"):
            raise ValueError("overlay.mode must be bilingual or translated")
        if min(self.overlay.screen, self.overlay.bottom_margin) < 0:
            raise ValueError("Overlay screen and margin must be nonnegative")
        if min(self.overlay.preview_hold_ms, self.overlay.final_hold_ms) <= 0:
            raise ValueError("Overlay hold times must be positive")
        if self.diagnostics.level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            raise ValueError("Invalid diagnostics.level")
        if self.diagnostics.max_audio_clips < 1 or self.diagnostics.meter_interval_seconds <= 0:
            raise ValueError("Diagnostic limits must be positive")
        if not self.diagnostics.directory.strip():
            raise ValueError("diagnostics.directory cannot be empty")
        return self


def load_settings(path=None, overrides=None, environ=None):
    settings = Settings()
    env = os.environ if environ is None else environ
    path = path or env.get("LIVECAPTION_CONFIG")
    if path:
        with Path(path).open(encoding="utf-8-sig") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("Config must be a JSON object")
        for name, values in payload.items():
            if name not in asdict(settings):
                raise ValueError(f"Unknown setting: {name}")
            section = getattr(settings, name)
            if hasattr(section, "__dataclass_fields__"):
                if not isinstance(values, dict):
                    raise ValueError(f"{name} must be a JSON object")
                for key, value in values.items():
                    if key not in asdict(section):
                        raise ValueError(f"Unknown setting: {name}.{key}")
                    setattr(section, key, value)
            else:
                setattr(settings, name, values)
    aliases = {"LIVECAPTION_SOURCE": "whisper.language",
               "LIVECAPTION_TARGET": "translation.target",
               "LIVECAPTION_WHISPER_URL": "whisper.url"}
    updates = {key: env[name] for name, key in aliases.items() if name in env}
    updates.update(overrides or {})
    for key, value in updates.items():
        section, name = key.split(".", 1)
        if not hasattr(settings, section) or not hasattr(getattr(settings, section), name):
            raise ValueError(f"Unknown override: {key}")
        setattr(getattr(settings, section), name, value)
    return settings.validate()
