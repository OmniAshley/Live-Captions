
from dataclasses import dataclass


@dataclass(frozen=True)
class SubtitleEvent:
    utterance_id: int
    stage: str                 # "preview" or "final"

    original: str
    translated: str | None

    source_language: str | None
    target_language: str

    start_s: float
    end_s: float

    asr_seconds: float = 0.0
    translation_seconds: float = 0.0

    error: str | None = None