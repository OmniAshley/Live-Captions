"""Windows loopback capture; the driver is imported only for live capture."""
from dataclasses import dataclass
import logging
from threading import Event
from time import perf_counter

from config import AudioConfig

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioChunk:
    pcm: bytes
    sample_rate: int
    channels: int
    captured_at: float


def list_devices():
    import pyaudiowpatch as pyaudio
    with pyaudio.PyAudio() as audio:
        default = audio.get_default_wasapi_loopback()["index"]
        return [dict(device, default=device["index"] == default)
                for device in audio.get_loopback_device_info_generator()]


def select_device(audio, selection=None):
    if selection is None:
        return audio.get_default_wasapi_loopback()
    devices = list(audio.get_loopback_device_info_generator())
    if isinstance(selection, int):
        matches = [d for d in devices if d["index"] == selection]
    else:
        matches = [d for d in devices if selection.casefold() in d["name"].casefold()]
    if len(matches) != 1:
        raise ValueError(f"Loopback device {selection!r} matched {len(matches)} devices. "
                         "Run python main.py --list-devices and choose a unique name or index.")
    return matches[0]


def stream_system_audio(config=None, stop_event=None):
    import pyaudiowpatch as pyaudio
    config = config or AudioConfig()
    stop_event = stop_event or Event()
    with pyaudio.PyAudio() as audio:
        device = select_device(audio, config.device)
        sample_rate = int(device["defaultSampleRate"])
        channels = int(device["maxInputChannels"])
        if channels < 1:
            raise RuntimeError("Selected loopback device has no input channels")
        log.info("Capturing device %s: %s | %s Hz | %s channels",
                 device["index"], device["name"], sample_rate, channels)
        with audio.open(format=pyaudio.paInt16, channels=channels,
                        rate=sample_rate, input=True,
                        input_device_index=int(device["index"]),
                        frames_per_buffer=config.frames_per_buffer) as stream:
            last_audio = perf_counter()
            while not stop_event.is_set():
                # WASAPI can stop supplying packets when playback is idle.
                # Polling keeps shutdown and timed recordings responsive.
                available = stream.get_read_available()
                if available < 1:
                    if perf_counter() - last_audio >= 5:
                        log.warning("No loopback packets for 5 seconds. Check playback/output device.")
                        last_audio = perf_counter()
                    stop_event.wait(0.01)
                    continue
                count = min(available, config.frames_per_buffer)
                pcm = stream.read(count, exception_on_overflow=True)
                last_audio = perf_counter()
                if pcm:
                    yield AudioChunk(pcm, sample_rate, channels, last_audio)
