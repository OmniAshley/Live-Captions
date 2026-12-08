"""Configurable plausibility checks, not a guarantee of semantic accuracy."""
from dataclasses import dataclass
import re

from config import QualityConfig


@dataclass(frozen=True)
class QualityDecision:
    text: str
    accepted: bool
    reasons: tuple[str, ...] = ()


def _repetitive(text, limit):
    words = re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
    for width in range(1, min(8, len(words) // limit) + 1):
        for start in range(len(words) - width * limit + 1):
            phrase = words[start:start + width]
            if words[start:start + width * limit] == phrase * limit:
                return True
    return False


def validate_asr(text, language, duration, config=None):
    cfg = config or QualityConfig()
    if not text or not text.strip():
        return False, "Empty transcription"
    if not cfg.enabled:
        return True, None
    if not any(char.isalnum() for char in text):
        return False, "No speech text"
    if len(text) > max(100, duration * cfg.max_chars_per_second):
        return False, "Implausible transcript length"
    if _repetitive(text, cfg.repetition_limit):
        return False, "Repeated phrase"
    # Script is not evidence of correctness. Hindi/English code switching,
    # proper names, numbers and other supported scripts must remain possible.
    return True, None


def assess_transcription(result, duration, config=None):
    cfg = config or QualityConfig()
    text = result.text
    reasons = []
    if cfg.enabled and result.segments:
        accepted = []
        for index, segment in enumerate(result.segments):
            reason = None
            if segment.no_speech_prob is not None and segment.no_speech_prob > cfg.max_no_speech_prob:
                reason = f"no_speech_prob={segment.no_speech_prob:.3f}"
            elif segment.avg_logprob is not None and segment.avg_logprob < cfg.min_avg_logprob:
                reason = f"avg_logprob={segment.avg_logprob:.3f}"
            elif segment.mean_text_logprob is not None and segment.mean_text_logprob < cfg.min_avg_logprob:
                reason = f"mean_text_logprob={segment.mean_text_logprob:.3f}"
            if reason:
                reasons.append(f"segment {index}: {reason}")
            else:
                accepted.append(segment.text)
        if reasons:
            # Keep valid speech in mixed speech/noise clips.
            text = " ".join(part.strip() for part in accepted).strip()
    valid, reason = validate_asr(text, result.language, duration, cfg)
    if reason:
        reasons.append(reason)
    return QualityDecision(text, valid, tuple(reasons))


def validate_translation(text, target, original, config=None):
    cfg = config or QualityConfig()
    if not isinstance(text, str) or not text.strip():
        return False, "Empty translation"
    if not cfg.enabled:
        return True, None
    if len(text) > max(200, len(original) * 6):
        return False, "Excessively long translation"
    if _repetitive(text, cfg.repetition_limit):
        return False, "Repeated phrase in translation"
    # Don't reject an unchanged name, number, or a code-switched source phrase.
    return True, None
