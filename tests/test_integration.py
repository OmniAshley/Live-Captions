"""Transport and Qt regressions; no model download, speakers or display required."""
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from threading import Thread
import unittest
import wave

from config import WhisperConfig
from asr.whisper_client import WhisperClient
from audio.vad import SpeechClip
from ui.events import SubtitleEvent


class HttpTests(unittest.TestCase):
    def test_real_http_multipart_round_trip(self):
        requests = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                headers = ("Content-Type: " + self.headers["Content-Type"] + "\r\n\r\n").encode()
                parts = BytesParser(policy=default).parsebytes(headers + body)
                fields = {p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
                          for p in parts.iter_parts()}
                requests.append((self.path, fields))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                response = {"task": "transcribe", "language": "hindi", "text": "नमस्ते",
                            "segments": [{"text": "नमस्ते", "avg_logprob": -.1, "no_speech_prob": .01}]}
                self.wfile.write(json.dumps(response).encode())
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        config = WhisperConfig(url=f"http://127.0.0.1:{server.server_port}/inference")
        client = WhisperClient(config)
        try:
            self.assertEqual(client.health(), {"status": "ok"})
            pcm = b"\x01\x00" * 320
            result = client.transcribe(SpeechClip(1, "final", pcm, 0, .02, 0))
            self.assertEqual(result.text, "नमस्ते")
            path, fields = requests[0]
            self.assertEqual(path, "/inference")
            self.assertEqual(fields["language"], b"hi")
            self.assertEqual(fields["translate"], b"false")
            with wave.open(BytesIO(fields["file"]), "rb") as wav:
                self.assertEqual(wav.readframes(320), pcm)
        finally:
            client.close()
            server.shutdown()
            server.server_close()
            thread.join(2)


class OverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from ui.overlay import SubtitleOverlay
        self.overlay = SubtitleOverlay(self.app.primaryScreen())

    def tearDown(self):
        self.overlay.close()

    def event(self, **values):
        options = dict(utterance_id=1, stage="final", original="नमस्ते, आप कैसे हैं?",
                       translated="Hello, how are you?", source_language="hi", target_language="en",
                       start_s=0, end_s=2)
        options.update(values)
        return SubtitleEvent(**options)

    def test_bilingual_and_translation_failure_source_fallback(self):
        self.overlay.on_subtitle(self.event())
        self.assertEqual(self.overlay.original_label.text(), "नमस्ते, आप कैसे हैं?")
        self.assertEqual(self.overlay.translation_label.text(), "Hello, how are you?")
        self.assertFalse(self.overlay.original_label.isHidden())
        self.overlay.on_subtitle(self.event(utterance_id=2, translated=None, error="missing model"))
        self.assertIn("TRANSLATION UNAVAILABLE", self.overlay.status_label.text())
        self.assertEqual(self.overlay.translation_label.text(), "नमस्ते, आप कैसे हैं?")
        self.assertFalse(self.overlay.panel.isHidden())

    def test_stale_preview_cannot_replace_final(self):
        self.overlay.on_subtitle(self.event())
        self.overlay.on_subtitle(self.event(stage="preview", original="stale", translated="wrong"))
        self.assertEqual(self.overlay.translation_label.text(), "Hello, how are you?")
        self.overlay.on_subtitle(self.event(utterance_id=0, translated="older"))
        self.assertEqual(self.overlay.translation_label.text(), "Hello, how are you?")

    def test_source_only_preview_is_visible(self):
        self.overlay.on_subtitle(self.event(stage="preview", translated=None))
        self.assertIn("SOURCE ONLY", self.overlay.status_label.text())
        self.assertFalse(self.overlay.panel.isHidden())

    def test_long_phrase_is_not_silently_truncated(self):
        text = "A long translated sentence. " * 10
        self.overlay.on_subtitle(self.event(translated=text))
        self.assertEqual(self.overlay.translation_label.text(), text.strip())
