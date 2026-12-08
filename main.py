"""Command-line diagnostics and optional Qt overlay for Live-Captions."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import signal
import sys
from threading import Event, Timer

from config import load_settings

log = logging.getLogger(__name__)


def build_parser():
    parser = argparse.ArgumentParser(description="Offline Hindi/English live subtitles and diagnostics")
    parser.add_argument("--config", help="JSON settings file (defaults to config.local.json if present)")
    parser.add_argument("--source", help="Spoken language, e.g. hi, en, or auto")
    parser.add_argument("--target", help="Subtitle language, e.g. en")
    parser.add_argument("--device", help="Loopback device index or unique name fragment")
    parser.add_argument("--channel", type=int, help="Zero-based input channel; default averages all channels")
    parser.add_argument("--debug", action="store_true", help="Log raw Whisper responses and tracebacks")
    parser.add_argument("--save-audio", action="store_true", help="Save a capped number of final speech clips")
    parser.add_argument("--headless", action="store_true", help="Print subtitles without opening Qt")
    parser.add_argument("--seconds", type=float, help="Stop live capture after this duration; recording defaults to 10")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--print-config", action="store_true")
    action.add_argument("--doctor", action="store_true", help="Check environment, devices, server, and translation route")
    action.add_argument("--list-devices", action="store_true")
    action.add_argument("--record", metavar="WAV", help="Record converted loopback audio before VAD/ASR")
    action.add_argument("--replay", metavar="WAV", help="Replay PCM16 WAV through the full pipeline, draining every final")
    action.add_argument("--transcribe-wav", metavar="WAV", help="Test Whisper directly, bypassing VAD (maximum 60 seconds)")
    action.add_argument("--translate-text", metavar="TEXT", help="Test translation without audio or Whisper")
    action.add_argument("--demo", action="store_true", help="Show a visual-only subtitle demonstration")
    return parser


def print_subtitle(event):
    print(f"[{event.stage.upper()} #{event.utterance_id}] {event.source_language or '?'} -> {event.target_language}")
    print(f"Original: {event.original}")
    print(f"Translation: {event.translated or '(source only)'}")
    if event.error:
        print(f"Translation unavailable: {event.error}")
    print(f"ASR: {event.asr_seconds:.2f}s | MT: {event.translation_seconds:.2f}s", flush=True)


def record_audio(path, seconds, settings, diagnostics):
    import wave
    from audio.frames import stream_frames, pcm_levels, SAMPLE_RATE
    destination = Path(path)
    if destination.exists():
        raise ValueError(f"Recording already exists: {destination}; choose a new filename")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stop = Event()
    timer = Timer(seconds, stop.set)
    timer.daemon = True
    timer.start()
    count = 0
    peak = energy = 0.0
    frames = stream_frames(config=settings.audio, stop_event=stop)
    try:
        with wave.open(str(destination), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(SAMPLE_RATE)
            for frame in frames:
                remaining = round(seconds * SAMPLE_RATE) - count
                pcm = frame.pcm[:remaining * 2]
                if not pcm:
                    break
                output.writeframesraw(pcm)
                levels = pcm_levels(pcm)
                samples = len(pcm) // 2
                count += samples
                peak = max(peak, levels["peak"])
                energy += levels["rms"] ** 2 * samples
                if count >= round(seconds * SAMPLE_RATE):
                    break
    finally:
        stop.set()
        frames.close()
        timer.cancel()
    diagnostics.event("recording", path=str(destination), duration=count / SAMPLE_RATE,
                      rms=(energy / count) ** .5 if count else 0, peak=peak)
    if count == 0 or peak == 0:
        raise RuntimeError(f"No audible audio captured in {destination}. Check playback and --device.")
    print(f"Saved {destination.resolve()} | {count / SAMPLE_RATE:.2f}s | "
          f"RMS={(energy / count) ** .5:.5f} | peak={peak:.3f}")


def transcribe_file(path, settings, diagnostics):
    from time import perf_counter
    from asr.quality import assess_transcription
    from asr.whisper_client import WhisperClient
    from audio.frames import stream_frames, wav_chunks
    from audio.vad import SpeechClip
    frames = []
    for frame in stream_frames(wav_chunks(path), settings.audio):
        if frame.end_s > 60:
            raise ValueError("Direct transcription is limited to 60 seconds; use --replay for longer files")
        frames.append(frame)
    if not frames:
        raise ValueError("WAV file is empty")
    clip = SpeechClip(1, "final", b"".join(f.pcm for f in frames), 0, frames[-1].end_s,
                      frames[-1].captured_at)
    diagnostics.save_clip(clip)
    client = WhisperClient(settings.whisper)
    started = perf_counter()
    try:
        result = client.transcribe(clip)
    finally:
        client.close()
    decision = assess_transcription(result, clip.end_s, settings.quality)
    diagnostics.event("asr_response", level=logging.DEBUG, response=result.raw)
    diagnostics.event("asr_result", language=result.language, text=decision.text,
                      accepted=decision.accepted, reasons=decision.reasons,
                      seconds=perf_counter() - started)
    print(json.dumps({"language": result.language, "text": decision.text,
                      "accepted": decision.accepted, "reasons": decision.reasons},
                     ensure_ascii=False, indent=2))
    return int(not decision.accepted)


def run_app(args, settings, diagnostics):
    from ui.events import SubtitleEvent
    pipeline = None
    if not args.demo:
        from asr.whisper_client import WhisperClient
        client = WhisperClient(settings.whisper)
        try:
            client.health()
        finally:
            client.close()
        from pipeline import Pipeline

    if args.headless:
        if args.demo:
            raise ValueError("--demo requires the graphical overlay")
        pipeline = Pipeline(settings, diagnostics, print_subtitle, replay=args.replay)
        timer = Timer(args.seconds, pipeline.stop) if args.seconds else None
        if timer:
            timer.daemon = True
            timer.start()
        try:
            pipeline.start()
            while not pipeline.finished.wait(.2):
                pass
        except KeyboardInterrupt:
            pipeline.stop()
        finally:
            if timer:
                timer.cancel()
            # Respect the configured HTTP timeout on shutdown; no session is
            # closed by another thread while requests is using it.
            stopped = pipeline.join(settings.whisper.read_timeout + settings.whisper.connect_timeout + 2)
        return int(pipeline.failed or pipeline.translation_errors > 0 or not stopped)

    from PySide6.QtCore import QTimer, Qt
    from PySide6.QtWidgets import QApplication
    from ui.bridge import SubtitleBridge
    from ui.overlay import SubtitleOverlay
    app = QApplication(sys.argv[:1])
    screens = app.screens()
    screen_index = settings.overlay.screen
    if screen_index >= len(screens):
        log.warning("Monitor %s unavailable; using primary monitor", screen_index)
    screen = screens[screen_index] if screen_index < len(screens) else app.primaryScreen()
    cfg = settings.overlay
    overlay = SubtitleOverlay(screen, cfg.mode, cfg.bottom_margin, cfg.preview_hold_ms, cfg.final_hold_ms)
    bridge = SubtitleBridge()
    bridge.subtitle_ready.connect(overlay.on_subtitle, Qt.ConnectionType.QueuedConnection)
    overlay.show()
    if args.demo:
        demo = SubtitleEvent(1, "final", "नमस्ते, आप कैसे हैं?", "Hello, how are you?",
                             "hi", "en", 0.0, 2.0)
        QTimer.singleShot(300, lambda: bridge.subtitle_ready.emit(demo))
    else:
        pipeline = Pipeline(settings, diagnostics, bridge.subtitle_ready.emit, replay=args.replay)
        pipeline.start()
        app.aboutToQuit.connect(pipeline.stop)
    if args.seconds:
        QTimer.singleShot(round(args.seconds * 1000), app.quit)
    old_handler = signal.signal(signal.SIGINT, lambda *_: app.quit())
    heartbeat = QTimer()
    # Live errors must not leave an apparently running but dead overlay.
    def check_workers():
        if pipeline and pipeline.finished.is_set() and not args.replay:
            app.quit()
    heartbeat.timeout.connect(check_workers)
    heartbeat.start(200)
    try:
        status = app.exec()
    finally:
        signal.signal(signal.SIGINT, old_handler)
        if pipeline:
            pipeline.stop()
            pipeline.join(settings.whisper.read_timeout + settings.whisper.connect_timeout + 2)
    return status or int(bool(pipeline and (pipeline.failed or pipeline.translation_errors)))


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if sys.version_info < (3, 11):
        parser.error("Use Python 3.11+ (conda activate live-captions)")
    if args.seconds is not None and (not 0 < args.seconds < float("inf")):
        parser.error("--seconds must be a finite positive number")
    overrides = {}
    for name, key in (("source", "whisper.language"), ("target", "translation.target"),
                      ("channel", "audio.channel")):
        if getattr(args, name) is not None:
            overrides[key] = getattr(args, name)
    if args.device is not None:
        overrides["audio.device"] = int(args.device) if args.device.isdigit() else args.device
    if args.debug:
        overrides["diagnostics.level"] = "DEBUG"
    if args.save_audio:
        overrides["diagnostics.save_audio"] = True
    local = Path(__file__).with_name("config.local.json")
    import os
    config = args.config or os.getenv("LIVECAPTION_CONFIG") or (local if local.exists() else None)
    try:
        settings = load_settings(config, overrides)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.print_config:
        print(json.dumps(asdict(settings), ensure_ascii=False, indent=2))
        return 0
    from diagnostics import Diagnostics, doctor
    diagnostics = Diagnostics(settings)
    try:
        if args.doctor:
            return doctor(settings)
        if args.list_devices:
            from audio.loopback import list_devices
            print(json.dumps(list_devices(), ensure_ascii=False, indent=2))
            return 0
        if args.record:
            record_audio(args.record, args.seconds or 10, settings, diagnostics)
            return 0
        if args.transcribe_wav:
            return transcribe_file(args.transcribe_wav, settings, diagnostics)
        if args.translate_text is not None:
            from translation.argos_engine import ArgosEngine
            from asr.quality import validate_translation
            if settings.whisper.language == "auto":
                raise ValueError("--translate-text requires an explicit --source language")
            if settings.translation.backend == "none":
                raise ValueError("--translate-text requires translation.backend=argos")
            result = ArgosEngine(settings.translation).translate(
                args.translate_text, settings.whisper.language, settings.translation.target)
            valid, reason = validate_translation(result, settings.translation.target,
                                                 args.translate_text, settings.quality)
            diagnostics.event("translation_test", original=args.translate_text, translated=result,
                              accepted=valid, reason=reason)
            print(result)
            if not valid:
                log.error("Translation rejected: %s", reason)
            return int(not valid)
        return run_app(args, settings, diagnostics)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        log.exception("Cannot complete command: %s", exc)
        print("Run python main.py --doctor and check the diagnostics directory above.", file=sys.stderr)
        return 1
    finally:
        diagnostics.close()


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
