"""Regression tests run offline: python -m unittest discover -s tests -v."""
import dataclasses
from io import BytesIO
import json
from pathlib import Path
import tempfile
from threading import Event, Thread
import unittest
from unittest.mock import Mock
import wave

import numpy as np

from config import Settings, AudioConfig, VadConfig, TranslationConfig, load_settings
from audio.loopback import AudioChunk, select_device
from audio.frames import AudioFrame, stream_frames, pcm_levels, wav_chunks, FRAME_BYTES
from audio.vad import SpeechClip, SpeechSegmenter
from asr.languages import normalise_language
from asr.jobs import JobMailbox
from asr.whisper_client import WhisperClient, Transcription, Segment
from asr.quality import assess_transcription, validate_asr, validate_translation
from translation.argos_engine import ArgosEngine, TranslationUnavailableError
from pipeline import Pipeline


def frame(index, amplitude=2000):
    return AudioFrame(np.full(320, amplitude, dtype="<i2").tobytes(),
                      index * .02, (index + 1) * .02, index * .02)


def job(index, stage="final"):
    return SpeechClip(index, stage, frame(0).pcm, 0, .02, 0)


class FakeVad:
    def is_speech(self, pcm, rate):
        assert rate == 16000
        return np.frombuffer(pcm, dtype="<i2")[0] != 0


class SettingsTests(unittest.TestCase):
    def test_hindi_bilingual_defaults(self):
        cfg = load_settings(environ={})
        self.assertEqual((cfg.whisper.language, cfg.translation.target, cfg.overlay.mode),
                         ("hi", "en", "bilingual"))
        self.assertFalse(cfg.vad.previews)

    def test_precedence_and_partial_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text(json.dumps({"whisper": {"language": "fr"}, "audio": {"gain": 1.5}}))
            cfg = load_settings(path, {"whisper.language": "Hindi"},
                                {"LIVECAPTION_SOURCE": "ja", "LIVECAPTION_TARGET": "it"})
            self.assertEqual((cfg.whisper.language, cfg.translation.target, cfg.audio.gain), ("hi", "it", 1.5))

    def test_invalid_values_fail_early(self):
        for key, value in (("audio.gain", float("nan")), ("audio.channel", -1),
                           ("vad.mode", 4), ("vad.pre_roll_ms", 20),
                           ("translation.target", "auto"), ("whisper.language", "zz"),
                           ("vad.previews", "false"), ("whisper.read_timeout", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_settings(overrides={key: value}, environ={})

    def test_unknown_config_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text('{"vad":{"min_rmss":0.1}}')
            with self.assertRaisesRegex(ValueError, "min_rmss"):
                load_settings(path, environ={})

    def test_language_names_and_three_letter_codes(self):
        self.assertEqual(normalise_language("Hindi"), "hi")
        self.assertEqual(normalise_language("Cantonese"), "yue")
        self.assertEqual(normalise_language("haw"), "haw")


class AudioTests(unittest.TestCase):
    def test_streaming_resampling_preserves_frequency_length_and_chunk_boundaries(self):
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                t = np.arange(rate) / rate
                signal = np.rint(8000 * np.sin(2 * np.pi * 440 * t)).astype("<i2")
                chunks = [AudioChunk(signal[i:i + 997].tobytes(), rate, 1, 0)
                          for i in range(0, rate, 997)]
                result = list(stream_frames(chunks))
                self.assertEqual(len(result), 50)
                samples = np.frombuffer(b"".join(f.pcm for f in result), dtype="<i2")
                spectrum = np.abs(np.fft.rfft(samples))
                self.assertEqual(np.argmax(spectrum), 440)
                self.assertGreater(pcm_levels(samples.tobytes())["rms"], .16)
                whole = list(stream_frames([AudioChunk(signal.tobytes(), rate, 1, 0)]))
                self.assertEqual(b"".join(f.pcm for f in result), b"".join(f.pcm for f in whole))
                self.assertEqual(result[-1].end_s, 1.0)

    def test_channel_selection_avoids_phase_cancellation(self):
        stereo = np.column_stack((np.full(320, 5000), np.full(320, -5000))).astype("<i2")
        chunk = AudioChunk(stereo.tobytes(), 16000, 2, 0)
        averaged = list(stream_frames([chunk]))[0]
        selected = list(stream_frames([chunk], AudioConfig(channel=0)))[0]
        self.assertEqual(pcm_levels(averaged.pcm)["peak"], 0)
        self.assertGreater(pcm_levels(selected.pcm)["rms"], .15)

    def test_partial_tail_is_not_lost(self):
        data = np.ones(325, dtype="<i2")
        frames = list(stream_frames([AudioChunk(data.tobytes(), 16000, 1, 0)]))
        self.assertEqual(len(frames), 2)
        self.assertEqual(np.count_nonzero(np.frombuffer(b"".join(f.pcm for f in frames), dtype="<i2")), 325)

    def test_bad_channel_format_and_sample_alignment(self):
        for chunks, config in (
            ([AudioChunk(bytes(640), 16000, 1, 0)], AudioConfig(channel=2)),
            ([AudioChunk(bytes(3), 16000, 1, 0)], AudioConfig()),
            ([AudioChunk(bytes(640), 16000, 1, 0),
              AudioChunk(bytes(640), 48000, 1, 0)], AudioConfig()),
        ):
            with self.subTest(config=config), self.assertRaises((ValueError, RuntimeError)):
                list(stream_frames(chunks, config))

    def test_device_selection_rejects_ambiguous_or_missing_device(self):
        audio = Mock()
        audio.get_loopback_device_info_generator.side_effect = lambda: iter(
            [{"index": 1, "name": "Monitor A"}, {"index": 2, "name": "Monitor B"}])
        self.assertEqual(select_device(audio, 2)["name"], "Monitor B")
        self.assertEqual(select_device(audio, "monitor a")["index"], 1)
        with self.assertRaises(ValueError):
            select_device(audio, "Monitor")
        with self.assertRaises(ValueError):
            select_device(audio, 99)

    def test_wav_replay_rejects_non_pcm16(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "8bit.wav"
            with wave.open(str(path), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(1)
                out.setframerate(16000)
                out.writeframes(bytes(100))
            with self.assertRaisesRegex(ValueError, "16-bit"):
                list(wav_chunks(path))


class VadTests(unittest.TestCase):
    def segmenter(self, **values):
        return SpeechSegmenter(VadConfig(**values), FakeVad())

    def test_silence_never_becomes_speech(self):
        vad = self.segmenter()
        self.assertEqual([event for i in range(500) for event in vad.push(frame(i, 0))], [])
        self.assertEqual(vad.flush(), [])

    def test_end_of_file_flushes_speech_without_trailing_pause(self):
        vad = self.segmenter()
        for i in range(30):
            self.assertEqual(vad.push(frame(i)), [])
        result = vad.flush()
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].pcm, b"".join(frame(i).pcm for i in range(30)))
        self.assertEqual(result[0].speech_ms, 600)
        self.assertEqual(vad.flush(), [])

    def test_short_noise_discarded(self):
        vad = self.segmenter()
        result = []
        for i in range(40):
            result.extend(vad.push(frame(i, 2000 if i < 5 else 0)))
        self.assertEqual(result, [])
        self.assertEqual(vad.discarded_short, 1)

    def test_quiet_speech_gate_is_configurable(self):
        quiet = self.segmenter(min_rms=.01)
        tuned = self.segmenter(min_rms=.001)
        for i in range(30):
            quiet.push(frame(i, 100))
            tuned.push(frame(i, 100))
        self.assertEqual(quiet.flush(), [])
        self.assertEqual(len(tuned.flush()), 1)

    def test_duration_splits_do_not_drop_or_duplicate_samples(self):
        vad = self.segmenter(max_speech_seconds=.4, min_speech_ms=100, pre_roll_ms=60)
        result = []
        for i in range(50):
            result.extend(vad.push(frame(i, 1000 + i)))
        result.extend(vad.flush())
        self.assertEqual([clip.utterance_id for clip in result], [1, 2, 3])
        self.assertEqual(b"".join(clip.pcm for clip in result),
                         b"".join(frame(i, 1000 + i).pcm for i in range(50)))

    def test_preview_requires_enough_voiced_speech(self):
        vad = self.segmenter(previews=True, first_preview_ms=100, preview_interval_ms=100)
        results = [e for i in range(10) for e in vad.push(frame(i))]
        self.assertEqual(results, [])

    def test_wrong_frame_size_fails(self):
        with self.assertRaises(ValueError):
            self.segmenter().push(dataclasses.replace(frame(0), pcm=bytes(100)))


class WhisperTests(unittest.TestCase):
    def client(self, payload):
        session = Mock()
        session.post.return_value.json.return_value = payload
        return WhisperClient(session=session), session

    def test_multipart_wav_and_request_parameters(self):
        client, session = self.client({"text": "नमस्ते", "language": "hindi", "task": "transcribe",
                                      "segments": [{"text": "नमस्ते", "avg_logprob": -.2, "no_speech_prob": .01}]})
        result = client.transcribe(job(1))
        self.assertEqual(result.language, "hi")
        self.assertEqual(result.segments[0].avg_logprob, -.2)
        request = session.post.call_args.kwargs
        self.assertEqual(request["data"]["translate"], "false")
        self.assertEqual(request["data"]["detect_language"], "false")
        self.assertEqual(request["data"]["max_context"], "0")
        self.assertEqual(request["data"]["language"], "hi")
        with wave.open(BytesIO(request["files"]["file"][1]), "rb") as source:
            self.assertEqual((source.getframerate(), source.getnchannels(), source.getsampwidth()),
                             (16000, 1, 2))
            self.assertEqual(source.readframes(320), job(1).pcm)
        self.assertFalse(session.trust_env)

    def test_wrong_task_model_or_malformed_response_fails(self):
        for payload in ([], {"text": 123}, {"text": "hello", "language": "english"},
                        {"text": "hello", "task": "translate"},
                        {"text": "hi", "segments": "bad"},
                        {"text": "hi", "segments": [{"text": "hi", "avg_logprob": float("nan")}]}):
            client, _ = self.client(payload)
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                client.transcribe(job(1))

    def test_missing_language_uses_explicit_source_only(self):
        client, _ = self.client({"text": "नमस्ते"})
        self.assertEqual(client.transcribe(job(1)).language, "hi")
        client.language = "auto"
        self.assertIsNone(client.transcribe(job(1)).language)

    def test_digital_silence_never_reaches_server(self):
        client, session = self.client({"text": "you"})
        result = client.transcribe(dataclasses.replace(job(1), pcm=bytes(640)))
        self.assertEqual(result.text, "")
        self.assertEqual(result.raw["skipped"], "digital_silence")
        session.post.assert_not_called()

    def test_text_probability_detects_diluted_server_score(self):
        client, _ = self.client({"text": "you", "language": "hindi", "segments": [
            {"text": "you", "avg_logprob": -.48, "no_speech_prob": .000003,
             "words": [{"word": "you", "probability": .235}]}]})
        result = client.transcribe(job(1))
        decision = assess_transcription(result, 2)
        self.assertFalse(decision.accepted)
        self.assertIn("mean_text_logprob", decision.reasons[0])


class QualityTests(unittest.TestCase):
    def test_mixed_language_and_numbers_remain_valid(self):
        for text, language in (("Hello, राहुल!", "hi"), ("2026", "en"), ("Привет", "ru"), ("東京", "ja")):
            self.assertTrue(validate_asr(text, language, 3)[0])

    def test_low_confidence_segment_does_not_poison_good_text(self):
        result = Transcription("नमस्ते nonsense", "hi",
                               (Segment("नमस्ते", -.2, .01), Segment("nonsense", -2, .9)))
        decision = assess_transcription(result, 3)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.text, "नमस्ते")
        self.assertTrue(decision.reasons)

    def test_all_low_confidence_rejected_and_missing_confidence_supported(self):
        result = Transcription("garbage", "hi", (Segment("garbage", -2, .1),))
        self.assertFalse(assess_transcription(result, 3).accepted)
        self.assertTrue(assess_transcription(Transcription("नमस्ते", "hi"), 3).accepted)

    def test_repetition_and_empty_results_rejected(self):
        self.assertFalse(validate_asr("subscribe now " * 5, "en", 20)[0])
        self.assertFalse(validate_asr("", "hi", 1)[0])
        self.assertFalse(validate_translation("", "en", "नमस्ते")[0])
        self.assertTrue(validate_translation("Rahul", "en", "राहुल")[0])


class MailboxTests(unittest.TestCase):
    def test_final_replaces_preview_and_blocks_stale_preview(self):
        queue = JobMailbox()
        queue.submit(job(1, "preview"))
        queue.submit(job(1))
        self.assertFalse(queue.submit(job(1, "preview")))
        queue.close()
        self.assertEqual(queue.receive().stage, "final")
        self.assertIsNone(queue.receive())

    def test_live_overflow_is_counted_and_replay_waiters_wake_on_close(self):
        queue = JobMailbox(1)
        queue.submit(job(1))
        queue.submit(job(2))
        self.assertEqual(queue.dropped_finals, 1)
        self.assertEqual(queue.receive().utterance_id, 2)
        queue.submit(job(3))
        returned = Event()
        thread = Thread(target=lambda: (queue.submit(job(4), block=True), returned.set()))
        thread.start()
        queue.close(discard=True)
        thread.join(1)
        self.assertTrue(returned.is_set())
        self.assertIsNone(queue.receive())


class TranslationTests(unittest.TestCase):
    def test_diagnostic_route_check_does_not_initialize_models(self):
        backend = Mock()
        engine = ArgosEngine(backend=backend, installed_pairs={("hi", "en")})
        self.assertEqual(engine.route_status("hi", "en"), "direct")
        backend.get_language_from_code.assert_not_called()

    def test_identity_needs_no_argos_dependency(self):
        self.assertEqual(ArgosEngine().translate("Rahul", "en", "en"), "Rahul")

    def test_missing_direct_route_is_actionable(self):
        engine = ArgosEngine(backend=Mock(), installed_pairs={("hi", "de"), ("de", "en")})
        with self.assertRaisesRegex(TranslationUnavailableError, "setup_models.py hi_en"):
            engine.translate("नमस्ते", "hi", "en")

    def test_explicit_pivot_can_be_enabled(self):
        backend = Mock()
        backend.get_language_from_code.return_value.get_translation.return_value.translate.return_value = "Hello"
        engine = ArgosEngine(TranslationConfig(allow_pivot=True), backend=backend, installed_pairs=set())
        self.assertEqual(engine.translate("नमस्ते", "hi", "en"), "Hello")
        self.assertEqual(engine.check_route("hi", "en"), "pivot")


class PipelineTests(unittest.TestCase):
    def run_pipeline(self, *, fail_asr=False, fail_translation=False):
        cfg = Settings()
        cfg.max_pending_finals = 1
        published = []
        diag = Mock()
        recognizer = Mock()
        if fail_asr:
            recognizer.transcribe.side_effect = RuntimeError("test server failure")
        else:
            recognizer.transcribe.return_value = Transcription("नमस्ते", "hi")
        translator = Mock()
        if fail_translation:
            translator.translate.side_effect = TranslationUnavailableError("missing model")
        else:
            translator.translate.return_value = "Hello"
        frames = [frame(i, 2000 if i % 60 < 30 else 0) for i in range(240)]
        pipeline = Pipeline(cfg, diag, published.append, replay="test.wav",
                            frames=frames, recognizer=recognizer, translator=translator,
                            segmenter=SpeechSegmenter(cfg.vad, FakeVad()))
        pipeline.start()
        self.assertTrue(pipeline.finished.wait(5))
        self.assertTrue(pipeline.join(2))
        recognizer.close.assert_called_once()
        return pipeline, published

    def test_replay_drains_every_final(self):
        pipeline, published = self.run_pipeline()
        self.assertEqual([e.utterance_id for e in published], [1, 2, 3, 4])
        self.assertEqual(pipeline.asr_jobs.dropped_finals, 0)
        self.assertEqual(pipeline.translation_jobs.dropped_finals, 0)
        self.assertFalse(pipeline.failed)

    def test_translation_failure_preserves_source(self):
        pipeline, published = self.run_pipeline(fail_translation=True)
        self.assertEqual(len(published), 4)
        self.assertEqual(published[0].original, "नमस्ते")
        self.assertIsNone(published[0].translated)
        self.assertIn("missing model", published[0].error)
        self.assertEqual(pipeline.translation_errors, 4)

    def test_server_failure_stops_pipeline_and_unblocks_producers(self):
        pipeline, published = self.run_pipeline(fail_asr=True)
        self.assertTrue(pipeline.failed)
        self.assertTrue(pipeline.stop_event.is_set())
        self.assertEqual(published, [])


if __name__ == "__main__":
    unittest.main()
