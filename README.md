# Live-Captions

Offline Windows subtitles: system audio → speech detection → whisper.cpp transcription → Argos translation → Qt overlay.

The defaults are **Hindi speech, English translation, both subtitle lines visible**. Run commands from this project directory in the `live-captions` Conda environment. The Python app and Whisper server are separate processes.

## Start on this machine

In the first PowerShell terminal:

```powershell
.\scripts\start-whisper.ps1 -ServerPath "K:\whisper-build\bin\Release\whisper-server.exe"
```

This uses the existing multilingual `engine\whisper.cpp\models\ggml-small.bin`, binds to localhost port 8080, selects Hindi, and disables prior text context with `--max-context 0`. Keep the terminal open.

In a second terminal:

```powershell
conda activate live-captions
python main.py --doctor
python main.py
```

Press Ctrl+C in the app terminal to stop. Stop the server separately with Ctrl+C in its terminal. The app does not install Whisper or Argos translation packages; Argos may initialize a sentence-boundary model on first translation (see installation below).

If PowerShell blocks the helper script, run the equivalent executable command directly:

```powershell
& "K:\whisper-build\bin\Release\whisper-server.exe" --model ".\engine\whisper.cpp\models\ggml-small.bin" --language hi --host 127.0.0.1 --port 8080 --threads 4 --max-context 0 --suppress-nst
```

Your installed server supports Vulkan on the Radeon RX 6600 XT. Add `-NoGpu` to the helper (or `--no-gpu` to the executable) to compare CPU behavior if GPU inference fails. The current server help does **not** list `--no-context`; use `--max-context 0`. Its source already defaults to independent audio context.

## Installation on another machine

Use Python 3.11+; the current environment was tested on Python 3.11.18.

```powershell
conda create -n live-captions python=3.11
conda activate live-captions
python -m pip install -r requirements.txt
python setup_models.py hi_en
```

`setup_models.py` explicitly installs missing Argos packages and tests the requested route. `python setup_models.py --list` only lists installed packages. Existing installed packages do not trigger an index update. A first translation can need an Argos sentence-boundary model; run the setup command while online before using the app offline.

The independently cloned `engine/whisper.cpp` and its weights are ignored by Git. Use a multilingual model for Hindi: `ggml-small.bin`, not an English-only `.en` model. If building a new server, follow the [upstream build instructions](https://github.com/ggml-org/whisper.cpp#quick-start); a typical Windows CMake build is:

```powershell
cmake -S engine/whisper.cpp -B engine/whisper.cpp/build -DWHISPER_BUILD_SERVER=ON
cmake --build engine/whisper.cpp/build --config Release --target whisper-server
```

The helper discovers common in-project build paths, or accepts an explicit `-ServerPath` and `-ModelPath`. It does not build or download anything.

## Configuration

```powershell
Copy-Item config.example.json config.local.json
python main.py --print-config
```

Edit `config.local.json` in VS Code. It is ignored by Git. Unknown fields, invalid types, invalid language codes, and inconsistent timings fail at startup with an explanation. Partial JSON files are supported.

Precedence is defaults → JSON → environment → command-line flags. The app automatically reads `config.local.json` beside `main.py`; use `--config other.json` or `LIVECAPTION_CONFIG` for another file. The supported environment overrides are `LIVECAPTION_SOURCE`, `LIVECAPTION_TARGET`, and `LIVECAPTION_WHISPER_URL`. Paths inside settings are relative to the working directory. `.env` files are not loaded.

| Section | Useful settings | Purpose |
| --- | --- | --- |
| `audio` | `device`, `channel`, `gain` | Choose the correct playback device and channel; avoid quiet input or clipping. |
| `vad` | `mode`, `min_rms`, `min_speech_ms`, `end_silence_ms`, `max_speech_seconds` | Decide when speech begins, ends, and is long enough to transcribe. |
| `vad` | `previews`, `first_preview_ms`, `preview_interval_ms` | Optional partial results. Disabled by default to reduce inference load. |
| `whisper` | `language`, `url`, `beam_size`, `prompt`, timeouts and decoder thresholds | Configure server requests. Prefer `hi` for known Hindi content; short-clip auto detection can be unstable. |
| `quality` | `min_avg_logprob`, `max_no_speech_prob`, `repetition_limit`, `enabled` | Filter implausible or low-confidence text; every rejection is logged. |
| `translation` | `backend`, `target`, `allow_pivot`, `translate_previews`, `device`, `chunk_type` | Use a direct Argos route by default. `backend: "none"` displays source-only captions. |
| `overlay` | `mode`, `screen`, `bottom_margin`, hold times | Position and duration of subtitles. Long phrases wrap instead of being silently truncated. |
| `diagnostics` | `level`, `directory`, `save_audio`, `max_audio_clips`, meter interval | Reproduce errors with settings, structured logs, and optional speech WAVs. |
| Root | `max_pending_finals` | Bound latency/memory. Live overflow is counted and logged; replay waits instead of dropping finals. |

For example, select a unique device name and only its left channel:

```json
{
  "audio": {
    "device": "NexiGo Meeting Studio",
    "channel": 0,
    "gain": 1.0
  },
  "whisper": { "language": "hi" },
  "translation": { "target": "en" },
  "overlay": { "mode": "bilingual" }
}
```

Use a device name from your own `--list-devices` output. Device indices can change after reconnecting hardware. `channel: null` averages channels; `0` and `1` select left/right on stereo devices. Averaging can cancel phase-inverted stereo and can dilute a centre dialogue channel in surround sound.

Explicit `ARGOS_*` environment settings override the Argos device/chunk defaults and are logged. Restart Python after changing them. Argos 1.11.0 does not implement `chunk_type: "NONE"`; use `MINISBD` in this environment. The backend requires `ARGOS_MODEL_PROVIDER=OPENNMT`.

## Debug one stage at a time

### 1. Check your environment and devices

```powershell
python main.py --doctor
python main.py --list-devices
```

Doctor reports the actual Python interpreter, dependencies, loopback devices, server health, and installed translation route. A successful health check is not a measurement of recognition accuracy.

### 2. Verify what the app actually hears

Play the Hindi content, then record ten seconds:

```powershell
python main.py --record recordings/check.wav --seconds 10
```

Listen to that file in your usual player. It contains the 16 kHz mono signal **before VAD**, so it reveals incorrect routing, cancellation, clipping, or low volume. The command will not overwrite an existing file. If playback uses another device:

```powershell
python main.py --device "NexiGo Meeting Studio" --record recordings/check-device.wav --seconds 10
```

No audible audio means capture/playback routing needs attention before model tuning. This machine's default device during the audit was the AMD monitor output.

### 3. Test Whisper without speech segmentation

```powershell
python main.py --transcribe-wav recordings/check.wav --source hi --debug
```

This bypasses VAD and prints the source transcript, detected/reported language, and quality decision. Input must be an uncompressed 16-bit PCM WAV; arbitrary sample rates and channel counts are converted. This command is capped at 60 seconds.

If the recording sounds right but this transcript is wrong, inspect the loaded model, source language, and raw response. Try a better multilingual model if needed; text filters cannot repair mistranscribed speech. The endpoint must be whisper.cpp's `/inference` endpoint, not an unrelated OpenAI-compatible server.

### 4. Compare with the complete pipeline

```powershell
python main.py --replay recordings/check.wav --source hi --headless --debug --save-audio
```

Replay uses the same conversion and VAD as live capture and flushes speech at EOF. It drains every final segment instead of letting a fast file reader overflow the queue. If direct transcription works but replay fails, compare saved clip boundaries and VAD decisions.

For quiet speech: lower `vad.min_rms` or `vad.mode` by one step, then replay the same file. For music/noise triggering speech: raise them cautiously. For clipped words or excessive phrase splitting: increase `pre_roll_ms` or `end_silence_ms`. Short answers can require a lower `min_speech_ms`.

The default energy threshold is 0.002 RMS (about -54 dBFS). This is a starting point, not a calibrated value for every programme. Raising gain can amplify noise and cause clipping; use the RMS/peak readings to guide changes.

### 5. Isolate translation

```powershell
python main.py --source hi --target en --translate-text "नमस्ते, आप कैसे हैं?"
python setup_models.py --list
```

If this works but live English is wrong, inspect the Hindi transcript first. Argos cannot reconstruct missing or mistranscribed words. Default translation waits for a final phrase; optional preview translation has less context and costs extra inference work. Direct routes are required by default; set `allow_pivot: true` only if you deliberately want translation through an intermediate language.

### 6. Check the overlay without models

```powershell
python main.py --demo --seconds 5
```

Translation errors keep the original text visible under “SOURCE ONLY · TRANSLATION UNAVAILABLE”. A preview with translation disabled is clearly labelled “SOURCE ONLY · LIVE”. Late previews cannot overwrite final subtitles.

## Logs and quality decisions

Each run creates `logs/<timestamp-id>/settings.json` and rotating `events.jsonl` files. Events include audio RMS/peak/clipping, voiced fraction, speech boundaries, queue drops, inference duration, real-time factor, quality decisions, and original/translated text. `--debug` also logs the raw Whisper JSON. `--save-audio` saves final speech clips up to the per-run cap (default 50).

For ASR taking longer than the captured clip, the real-time factor is greater than 1. Reduce `beam_size`, keep previews disabled, or compare models/backends to avoid backlog. The live queue drops oldest finals when full and reports the drop; increasing the queue indefinitely only increases subtitle delay.

Digital silence is discarded before inference. When available, segment confidence and the reported text-token probabilities are both checked: the installed server's aggregate log probability can be diluted by special tokens. Missing confidence fields are tolerated and remain visible in raw diagnostics. Mixed Hindi/English text, proper names, and numbers are not rejected merely for using another script. These checks reduce some hallucinations; they do not prove semantic correctness. To investigate a false rejection, replay with tuned thresholds or temporarily set `quality.enabled: false`.

Logs contain subtitle text. Audio files are saved only when you request recording or `save_audio`. Logs, recordings, and local settings are ignored by Git.

## Modules and tests

| File/module | Responsibility |
| --- | --- |
| `config.py` | Typed settings, precedence, validation |
| `audio/loopback.py` | Windows device discovery and cancellable capture |
| `audio/frames.py` | WAV input, channel mixing, gain, streaming resampling, levels |
| `audio/vad.py` | Speech segmentation, previews, duration splits, EOF flush |
| `asr/whisper_client.py` | WAV/HTTP contract, response parsing and confidence metadata |
| `asr/languages.py` | Language normalization |
| `asr/quality.py` | Explainable text/confidence checks |
| `asr/jobs.py` | Bounded queues and stale-preview handling |
| `translation/argos_engine.py` | Offline direct/pivot model routes |
| `pipeline.py` | Worker lifecycle, ordered shutdown, Qt-independent subtitle events |
| `diagnostics.py` | Structured diagnostics and environment checks |
| `main.py` | CLI and GUI wiring |
| `ui/` | Subtitle data, Qt signal bridge, overlay |

```powershell
python -m unittest discover -s tests -v
```

The regression suite uses generated PCM, deterministic VAD, a local HTTP fixture, and an offscreen Qt application. It needs no model downloads or live playback. It covers signal continuity, sample rates, channel cancellation, speech tails, queue draining, malformed responses, silent-input hallucinations, translation fallback, and subtitle ordering. The HTTP fixture checks the wire contract; it does not measure model accuracy.

For a real server smoke test, the bundled English speech sample can be used:

```powershell
python main.py --source en --transcribe-wav engine/whisper.cpp/samples/jfk.wav
python main.py --source en --replay engine/whisper.cpp/samples/jfk.wav --headless
```

This checks the real server and pipeline. A representative Hindi recording is still needed to evaluate accuracy on your shows. The Hindi translation model can be tested separately with `--translate-text`.

Server request details were checked against the local source and [whisper.cpp server implementation](https://github.com/ggml-org/whisper.cpp/blob/master/examples/server/server.cpp). Argos configuration behavior is documented in the [Argos settings reference](https://argos-translate.readthedocs.io/en/latest/source/settings.html).
