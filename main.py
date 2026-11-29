
import signal
import sys

from dataclasses import dataclass
from threading import Event, Thread
from time import perf_counter

import requests

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication

from config import (
    SOURCE_LANGUAGE,
    TARGET_LANGUAGE,
    TRANSLATE_PREVIEWS,
    WHISPER_URL,
    OVERLAY_MODE,
    OVERLAY_SCREEN,
    OVERLAY_BOTTOM_MARGIN,
    OVERLAY_PREVIEW_HOLD_MS,
    OVERLAY_FINAL_HOLD_MS,
)

from audio.frames import stream_frames
from audio.vad import SpeechSegmenter

from asr.jobs import JobMailbox
from asr.whisper_client import WhisperClient

from translation.argos_engine import (
    ArgosEngine,
    TranslationUnavailableError,
)

from ui.events import SubtitleEvent
from ui.bridge import SubtitleBridge
from ui.overlay import SubtitleOverlay


@dataclass(frozen=True)
class TranslationJob:
    utterance_id: int
    stage: str

    text: str
    source_language: str | None

    start_s: float
    end_s: float

    asr_seconds: float


def audio_worker(stop_event, asr_jobs):
    """Capture audio without blocking Qt."""

    segmenter = SpeechSegmenter()

    try:
        for frame in stream_frames():
            if stop_event.is_set():
                break

            events = segmenter.push(frame)

            for clip in events:
                asr_jobs.submit(clip)

    except Exception as exc:
        print(f"[AUDIO ERROR] {exc}", flush=True)


def recognition_worker(asr_jobs, translation_jobs):
    """Run the existing multilingual ASR pipeline."""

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
            print(f"[ASR ERROR] {exc}", flush=True)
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
                asr_seconds=elapsed,
            )
        )


def translation_worker(translation_jobs, bridge):
    """Translate speech and publish subtitle events."""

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

        error = None
        translated = None

        try:
            if job.source_language is None:
                raise TranslationUnavailableError(
                    "Whisper did not report a source "
                    "language."
                )

            translated = translator.translate(
                text=job.text,
                source=job.source_language,
                target=TARGET_LANGUAGE,
            )

        except Exception as exc:
            error = str(exc)
            print(
                f"[TRANSLATION ERROR] {error}",
                flush=True,
            )

        elapsed = perf_counter() - started

        if job.stage == "final":
            last_final_id = max(
                last_final_id,
                job.utterance_id,
            )

        event = SubtitleEvent(
            utterance_id=job.utterance_id,
            stage=job.stage,
            original=job.text,
            translated=translated,
            source_language=job.source_language,
            target_language=TARGET_LANGUAGE,
            start_s=job.start_s,
            end_s=job.end_s,
            asr_seconds=job.asr_seconds,
            translation_seconds=elapsed,
            error=error,
        )

        # Qt delivers this to the GUI thread.
        bridge.subtitle_ready.emit(event)

        if job.stage == "final":
            print(
                f"\n[FINAL #{job.utterance_id}] "
                f"{job.source_language} -> "
                f"{TARGET_LANGUAGE}\n"
                f"Original: {job.text}\n"
                f"Translated: {translated}\n"
                f"ASR: {job.asr_seconds:.2f}s | "
                f"MT: {elapsed:.2f}s\n",
                flush=True,
            )


def main():
    demo_mode = "--demo" in sys.argv

    # Qt must run on the main thread.
    app = QApplication(sys.argv[:1])

    screens = app.screens()

    if 0 <= OVERLAY_SCREEN < len(screens):
        screen = screens[OVERLAY_SCREEN]
    else:
        screen = app.primaryScreen()

    overlay = SubtitleOverlay(
        screen=screen,
        mode=OVERLAY_MODE,
        bottom_margin=OVERLAY_BOTTOM_MARGIN,
        preview_hold_ms=OVERLAY_PREVIEW_HOLD_MS,
        final_hold_ms=OVERLAY_FINAL_HOLD_MS,
    )

    bridge = SubtitleBridge()

    bridge.subtitle_ready.connect(
        overlay.on_subtitle,
        Qt.ConnectionType.QueuedConnection,
    )

    overlay.show()

    # Optional visual-only demonstration.
    if demo_mode:
        demo = SubtitleEvent(
            utterance_id=1,
            stage="final",
            original="नमस्ते, आप कैसे हैं?",
            translated="Hello, how are you?",
            source_language="hi",
            target_language="en",
            start_s=0.0,
            end_s=2.0,
        )

        QTimer.singleShot(
            300,
            lambda: bridge.subtitle_ready.emit(demo),
        )

    else:
        stop_event = Event()

        asr_jobs = JobMailbox(max_finals=8)
        translation_jobs = JobMailbox(max_finals=8)

        audio_thread = Thread(
            target=audio_worker,
            args=(stop_event, asr_jobs),
            daemon=True,
            name="AudioWorker",
        )

        asr_thread = Thread(
            target=recognition_worker,
            args=(asr_jobs, translation_jobs),
            daemon=True,
            name="ASRWorker",
        )

        translation_thread = Thread(
            target=translation_worker,
            args=(translation_jobs, bridge),
            daemon=True,
            name="TranslationWorker",
        )

        translation_thread.start()
        asr_thread.start()
        audio_thread.start()

        def shutdown():
            stop_event.set()

            asr_jobs.close()
            translation_jobs.close()

            for thread in (
                audio_thread,
                asr_thread,
                translation_thread,
            ):
                thread.join(timeout=1.0)

                if thread.is_alive():
                    print(
                        f"[WARNING] {thread.name} "
                        "is still stopping.",
                        flush=True,
                    )

            print(
                "LiveCaption stopped.",
                flush=True,
            )

        app.aboutToQuit.connect(shutdown)

    # Allows Ctrl+C to exit Qt from the terminal.
    signal.signal(
        signal.SIGINT,
        lambda *_: app.quit(),
    )

    heartbeat = QTimer()
    heartbeat.timeout.connect(lambda: None)
    heartbeat.start(200)

    print("=" * 55)
    print("LiveCaption V0.4")
    print("Professional Subtitle Overlay")
    print("=" * 55)
    print(f"Mode: {OVERLAY_MODE}")
    print(f"Target language: {TARGET_LANGUAGE}")
    print(f"Monitor: {OVERLAY_SCREEN}")
    print("Press Ctrl+C to stop.\n")

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())