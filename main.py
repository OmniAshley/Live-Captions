
from dataclasses import dataclass
from threading import Thread, Lock
from time import perf_counter

import requests

from config import (
    SOURCE_LANGUAGE,
    TARGET_LANGUAGE,
    TRANSLATE_PREVIEWS,
    WHISPER_URL,
)

from audio.frames import stream_frames
from audio.vad import SpeechSegmenter
from asr.jobs import JobMailbox
from asr.whisper_client import WhisperClient
from translation.argos_engine import (
    ArgosEngine,
    TranslationUnavailableError,
)


print_lock = Lock()


def log(message):
    with print_lock:
        print(message, flush=True)


@dataclass(frozen=True)
class TranslationJob:
    utterance_id: int
    stage: str
    text: str
    source_language: str | None
    start_s: float
    end_s: float
    captured_at: float
    asr_seconds: float


def recognition_worker(asr_jobs, translation_jobs):
    recognizer = WhisperClient(
        url=WHISPER_URL,
        language=SOURCE_LANGUAGE,
    )

    last_final_id = 0

    while True:
        clip = asr_jobs.receive()

        if clip is None:
            break

        if (
            clip.stage == "preview"
            and clip.utterance_id <= last_final_id
        ):
            continue

        started = perf_counter()

        try:
            result = recognizer.transcribe(clip)

        except (requests.RequestException, ValueError) as exc:
            log(f"[ASR ERROR] {exc}")
            continue

        elapsed = perf_counter() - started

        if clip.stage == "final":
            last_final_id = max(
                last_final_id,
                clip.utterance_id,
            )

        if not result.text:
            continue

        if (
            clip.stage == "preview"
            and not TRANSLATE_PREVIEWS
        ):
            continue

        translation_jobs.submit(
            TranslationJob(
                utterance_id=clip.utterance_id,
                stage=clip.stage,
                text=result.text,
                source_language=result.language,
                start_s=clip.start_s,
                end_s=clip.end_s,
                captured_at=clip.captured_at,
                asr_seconds=elapsed,
            )
        )


def translation_worker(translation_jobs):
    translator = ArgosEngine()
    last_final_id = 0

    while True:
        job = translation_jobs.receive()

        if job is None:
            break

        if (
            job.stage == "preview"
            and job.utterance_id <= last_final_id
        ):
            continue

        started = perf_counter()

        try:
            if job.source_language is None:
                raise TranslationUnavailableError(
                    "Source language not reported by "
                    "Whisper. Set SOURCE_LANGUAGE "
                    "manually in config.py."
                )

            translated = translator.translate(
                text=job.text,
                source=job.source_language,
                target=TARGET_LANGUAGE,
            )

        except Exception as exc:
            log(
                f"\n[TRANSLATION ERROR "
                f"#{job.utterance_id}] {exc}"
                f"\n  Original: {job.text}\n"
            )
            if job.stage == "final":
                last_final_id = max(
                    last_final_id, job.utterance_id
                )
            continue

        translation_seconds = (
            perf_counter() - started
        )

        post_capture_lag = (
            perf_counter() - job.captured_at
        )

        if job.stage == "final":
            last_final_id = max(
                last_final_id, job.utterance_id
            )

        label = job.stage.upper()
        source = job.source_language

        message = (
            f"\n[{label} #{job.utterance_id}] "
            f"{source} -> {TARGET_LANGUAGE}\n"
            f"  Original: {job.text}\n"
            f"  Translated: {translated}"
        )

        if job.stage == "final":
            message += (
                f"\n  Audio: {job.start_s:.2f}"
                f"-{job.end_s:.2f}s"
                f" | ASR: {job.asr_seconds:.2f}s"
                f" | MT: {translation_seconds:.2f}s"
                f" | Lag: {post_capture_lag:.2f}s"
            )

        log(message)


def main():
    print("=" * 55)
    print("LiveCaption V0.3 - Multilingual Translation")
    print("=" * 55)
    print(f"Source language: {SOURCE_LANGUAGE}")
    print(f"Target language: {TARGET_LANGUAGE}")
    print("Translation engine: Argos (offline)")
    print(f"Provisional translation: {TRANSLATE_PREVIEWS}")
    print("Press Ctrl+C to stop.\n")

    segmenter = SpeechSegmenter()

    asr_jobs = JobMailbox(max_finals=8)
    translation_jobs = JobMailbox(max_finals=8)

    translation_thread = Thread(
        target=translation_worker,
        args=(translation_jobs,),
        daemon=True,
        name="TranslationWorker",
    )

    recognition_thread = Thread(
        target=recognition_worker,
        args=(asr_jobs, translation_jobs),
        daemon=True,
        name="ASRWorker",
    )

    translation_thread.start()
    recognition_thread.start()

    try:
        for frame in stream_frames():
            for clip in segmenter.push(frame):
                asr_jobs.submit(clip)

    except KeyboardInterrupt:
        log("\nStopping LiveCaption...")

    finally:
        asr_jobs.close()
        recognition_thread.join(timeout=12)

        translation_jobs.close()
        translation_thread.join(timeout=10)

        if recognition_thread.is_alive():
            log(
                "[WARNING] ASR worker did not "
                "finish before shutdown."
            )

        if translation_thread.is_alive():
            log(
                "[WARNING] Translation worker did "
                "not finish before shutdown."
            )

        if asr_jobs.dropped_finals:
            log(
                f"[WARNING] Dropped "
                f"{asr_jobs.dropped_finals} "
                "ASR final segments."
            )

        if translation_jobs.dropped_finals:
            log(
                f"[WARNING] Dropped "
                f"{translation_jobs.dropped_finals} "
                "translation final segments."
            )

        log("LiveCaption stopped.")


if __name__ == "__main__":
    main()