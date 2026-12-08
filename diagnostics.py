"""Per-run rotating logs, structured events, and optional capped audio samples."""
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
from uuid import uuid4


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {"time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
                   "level": record.levelname, "module": record.name,
                   "thread": record.threadName, "message": record.getMessage()}
        payload.update(getattr(record, "event_data", {}))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class Diagnostics:
    def __init__(self, settings):
        self.config = settings.diagnostics
        self.directory = Path(self.config.directory) / (
            datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6])
        self.directory.mkdir(parents=True, exist_ok=True)
        self.audio_count = 0
        self.handlers = []
        root = logging.getLogger()
        root.setLevel(self.config.level)
        logging.getLogger("argostranslate").setLevel(
            logging.DEBUG if self.config.level == "DEBUG" else logging.WARNING)
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        file = RotatingFileHandler(self.directory / "events.jsonl", maxBytes=5_000_000,
                                   backupCount=3, encoding="utf-8")
        file.setFormatter(JsonFormatter())
        for handler in (console, file):
            root.addHandler(handler)
            self.handlers.append(handler)
        (self.directory / "settings.json").write_text(
            json.dumps(asdict(settings), ensure_ascii=False, indent=2), encoding="utf-8")
        logging.getLogger(__name__).info("Diagnostics: %s", self.directory.resolve())

    def event(self, event, *, level=logging.INFO, **data):
        logging.getLogger("pipeline").log(level, event, extra={"event_data": {"event": event, **data}})

    def save_clip(self, clip):
        if not self.config.save_audio or clip.stage != "final":
            return
        if self.audio_count >= self.config.max_audio_clips:
            return
        from asr.whisper_client import pcm_to_wav
        path = self.directory / f"clip-{clip.utterance_id:06d}.wav"
        path.write_bytes(pcm_to_wav(clip.pcm))
        self.audio_count += 1
        self.event("audio_saved", utterance_id=clip.utterance_id, path=str(path))

    def close(self):
        for handler in self.handlers:
            logging.getLogger().removeHandler(handler)
            handler.close()
        self.handlers.clear()


def doctor(settings):
    """Inspect component availability without loading or downloading model weights."""
    failures = 0
    print(f"Python: {sys.executable}\nVersion: {sys.version.split()[0]}")
    for name in ("numpy", "soxr", "requests", "webrtcvad-wheels", "PyAudioWPatch", "PySide6", "argostranslate"):
        try:
            print(f"  {name}=={importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"  MISSING: {name}")
            failures += 1
    try:
        from audio.loopback import list_devices
        for device in list_devices():
            print(f"  Audio {device['index']}: {device['name']} | "
                  f"{int(device['defaultSampleRate'])} Hz | {device['maxInputChannels']} channels"
                  + (" [default]" if device["default"] else ""))
    except Exception as exc:
        print(f"Audio ERROR: {exc}")
        failures += 1
    try:
        from asr.whisper_client import WhisperClient
        client = WhisperClient(settings.whisper)
        try:
            print(f"Whisper {settings.whisper.url}: {client.health()}")
        finally:
            client.close()
    except Exception as exc:
        print(f"Whisper ERROR: {exc}\nStart whisper-server with a multilingual model and --max-context 0.")
        failures += 1
    if settings.translation.backend == "argos":
        try:
            from translation.argos_engine import ArgosEngine
            engine = ArgosEngine(settings.translation)
            print(f"Installed Argos pairs: {engine.installed_routes()}")
            if settings.whisper.language != "auto":
                route = engine.route_status(settings.whisper.language, settings.translation.target)
                print(f"Translation {settings.whisper.language}->{settings.translation.target}: {route}")
            else:
                print("Auto language: translation requires an installed route for each detected language.")
        except Exception as exc:
            print(f"Translation ERROR: {exc}")
            failures += 1
    print(f"Doctor: {failures} failed check(s). Health checks do not measure transcription/translation accuracy.")
    return int(failures > 0)
