
from dataclasses import dataclass
from io import BytesIO
import wave

import requests

from audio.frames import SAMPLE_RATE


LANGUAGE_CODES = {
    "english": "en",
    "italian": "it",
    "french": "fr",
    "spanish": "es",
    "german": "de",
    "japanese": "ja",
    "korean": "ko",
    "chinese": "zh",
    "mandarin": "zh",
    "portuguese": "pt",
    "russian": "ru",
    "dutch": "nl",
    "polish": "pl",
    "arabic": "ar",
    "hindi": "hi",
    "turkish": "tr",
    "ukrainian": "uk",
}


def normalise_language(value):
    if not isinstance(value, str):
        return None

    value = value.strip().lower()

    if len(value) == 2 and value.isalpha():
        return value

    return LANGUAGE_CODES.get(value)


@dataclass(frozen=True)
class Transcription:
    text: str
    language: str | None


def pcm_to_wav(pcm: bytes) -> bytes:
    output = BytesIO()

    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm)

    return output.getvalue()


class WhisperClient:
    """Local whisper.cpp multilingual ASR client."""

    def __init__(
        self,
        url="http://127.0.0.1:8080/inference",
        language="auto",
    ):
        self.url = url
        self.language = language
        self.session = requests.Session()

    def transcribe(self, clip) -> Transcription:
        wav_bytes = pcm_to_wav(clip.pcm)

        response = self.session.post(
            self.url,
            files={
                "file": (
                    "speech.wav",
                    wav_bytes,
                    "audio/wav",
                )
            },
            data={
                "language": self.language,
                "translate": "false",
                "response_format": "verbose_json",
                "no_timestamps": "true",
                "token_timestamps": "false",
                "no_language_probabilities": "true",
                "temperature": "0.0",
                "suppress_nst": "true",
            },
            timeout=(3, 90),
        )

        response.raise_for_status()
        result = response.json()

        if not isinstance(result, dict):
            raise ValueError(
                "Invalid Whisper server response."
            )

        text = result.get("text", "")

        if not isinstance(text, str):
            raise ValueError(
                "Invalid transcription text."
            )

        # Prefer the language used for transcription.
        detected = normalise_language(
            result.get("language")
            or result.get("detected_language")
        )

        # A manually selected source takes precedence.
        if self.language != "auto":
            detected = normalise_language(
                self.language
            )

        return Transcription(
            text=text.strip(),
            language=detected,
        )