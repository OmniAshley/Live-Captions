"""whisper.cpp HTTP adapter. Keeps raw metadata for reproducible diagnostics."""
from dataclasses import dataclass, field
from io import BytesIO
import math
import wave

import requests

from asr.languages import normalise_language
from config import WhisperConfig

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class Segment:
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    mean_text_logprob: float | None = None


@dataclass(frozen=True)
class Transcription:
    text: str
    language: str | None
    segments: tuple[Segment, ...] = ()
    raw: dict = field(default_factory=dict)


def pcm_to_wav(pcm: bytes) -> bytes:
    if not pcm or len(pcm) % 2:
        raise ValueError("Whisper requires nonempty 16-bit mono PCM")
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm)
    return output.getvalue()


def _optional_number(value):
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Invalid numeric confidence in Whisper response")
    return float(value)


class WhisperClient:
    def __init__(self, config=None, *, session=None, url=None, language=None):
        self.config = config or WhisperConfig()
        self.url = url or self.config.url
        self.language = language or self.config.language
        if self.language != "auto":
            self.language = normalise_language(self.language)
            if self.language is None:
                raise ValueError("Unknown Whisper source language")
        self.session = session if session is not None else requests.Session()
        # The local endpoint must not accidentally use an inherited HTTP proxy.
        self.session.trust_env = False

    def close(self):
        self.session.close()

    def health(self):
        health_url = self.url.rsplit("/", 1)[0] + "/health"
        response = self.session.get(health_url, timeout=(self.config.connect_timeout, 5))
        response.raise_for_status()
        return response.json()

    def transcribe(self, clip):
        cfg = self.config
        if not clip.pcm or len(clip.pcm) % 2:
            raise ValueError("Whisper requires nonempty 16-bit mono PCM")
        if not any(clip.pcm):
            # Some models emit plausible text even for all-zero input, with
            # unreliable no_speech_prob. Never send digital silence to them.
            return Transcription("", normalise_language(self.language), raw={
                "text": "", "skipped": "digital_silence"})
        response = self.session.post(
            self.url,
            files={"file": ("speech.wav", pcm_to_wav(clip.pcm), "audio/wav")},
            data={
                "language": self.language,
                "translate": "false",
                "detect_language": "false",  # detection-only mode does not transcribe
                "response_format": "verbose_json",
                "no_timestamps": "false",
                "token_timestamps": "false",
                "no_language_probabilities": str(not cfg.language_probabilities).lower(),
                "temperature": str(cfg.temperature),
                "temperature_inc": str(cfg.temperature_inc),
                "beam_size": str(cfg.beam_size),
                "no_speech_thold": str(cfg.no_speech_threshold),
                "logprob_thold": str(cfg.logprob_threshold),
                "entropy_thold": str(cfg.entropy_threshold),
                "suppress_nst": "true",
                "max_context": "0",
                "prompt": cfg.prompt,
                "carry_initial_prompt": "false",
                "vad": "false",  # Python already segments speech
            },
            timeout=(cfg.connect_timeout, cfg.read_timeout),
        )
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict) or not isinstance(result.get("text"), str):
            raise ValueError("Whisper response must be a JSON object containing text")
        if result.get("task", "transcribe") != "transcribe":
            raise ValueError("Whisper returned translated text instead of a source transcript")
        reported = normalise_language(result.get("language"))
        if self.language != "auto" and reported and reported != self.language:
            raise ValueError(f"Whisper returned {reported} for requested {self.language}. "
                             "Check that the server loaded a multilingual model (not .en).")
        language = reported or normalise_language(result.get("detected_language"))
        if self.language != "auto":
            language = self.language
        raw_segments = result.get("segments", [])
        if not isinstance(raw_segments, list):
            raise ValueError("Invalid Whisper segments")
        segments = []
        for segment in raw_segments:
            if not isinstance(segment, dict) or not isinstance(segment.get("text"), str):
                raise ValueError("Invalid Whisper segment text")
            word_logprobs = []
            words = segment.get("words", [])
            if not isinstance(words, list):
                raise ValueError("Invalid Whisper segment words")
            for word in words:
                if not isinstance(word, dict):
                    raise ValueError("Invalid Whisper word metadata")
                probability = _optional_number(word.get("probability"))
                if probability is not None:
                    if not 0 <= probability <= 1:
                        raise ValueError("Invalid text-token probability")
                    word_logprobs.append(math.log(max(probability, 1e-12)))
            # This server divides avg_logprob by a count that includes special
            # tokens. Retain an independent mean over the reported text tokens.
            text_logprob = sum(word_logprobs) / len(word_logprobs) if word_logprobs else None
            segments.append(Segment(segment["text"],
                                    _optional_number(segment.get("avg_logprob")),
                                    _optional_number(segment.get("no_speech_prob")), text_logprob))
        return Transcription(result["text"].strip(), language, tuple(segments), result)
