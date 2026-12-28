"""Run: python -m unittest tests.test_app   (fake backend, no keys, no API calls)"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
os.environ.update(STORAGE_DIR=tempfile.mkdtemp(), APP_USERNAME="u", APP_PASSWORD="p")

from streamlit.testing.v1 import AppTest

import ingest
import voice_rag

CHUNKS = [{"source": "a.pdf", "page": 2, "text": "x"}]


def speak(text, path, play, language):
    Path(path).write_bytes(b"RIFF")


class Pipeline(unittest.TestCase):
    def ask(self, asked=0, **fakes):
        """Run one typed question through the real app.py; returns (app, mocks)."""
        mocks = {"retrieve": mock.Mock(return_value=CHUNKS), "answer": mock.Mock(return_value="Yes."),
                 "speak": mock.Mock(side_effect=speak)} | fakes
        for name, fake in mocks.items():
            p = mock.patch.object(ingest if name == "retrieve" else voice_rag, name, fake)
            p.start()
            self.addCleanup(p.stop)
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
        at.session_state["signed_in"] = True
        at.session_state["history"] = [{"id": f"old{i}", "question": "q", "language": "English", "answer": "a", "source": "s",
                                        "audio": None} for i in range(asked)]
        at.session_state["job"] = {"id": "1", "language": "English", "voice": True, "question": "q", "audio": None,
                                   "mime": "", "step": "search"}
        return at.run(), mocks

    def test_question_is_answered_once_with_voice(self):
        at, mocks = self.ask()
        self.assertFalse(at.exception)
        self.assertEqual([(t["answer"], t["audio"]) for t in at.session_state["history"]], [("Yes.", b"RIFF")])
        self.assertEqual(at.session_state["reply"]["result"]["voice"], "audio")
        self.assertIsNone(at.session_state["job"])
        for m in mocks.values():
            m.assert_called_once()

    def test_empty_answer_shows_an_error_and_the_page_survives(self):
        at, _ = self.ask(answer=mock.Mock(return_value=None))
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state["reply"]["error"]["retry"])
        self.assertEqual(at.session_state["history"], [])

    def test_failed_voice_falls_back_to_the_browser(self):
        at, _ = self.ask(speak=mock.Mock(side_effect=RuntimeError("429")))
        self.assertEqual(at.session_state["reply"]["result"]["voice"], "browser")
        self.assertIn("quota", at.session_state["reply"]["result"]["note"])

    def test_fifth_question_is_answered(self):
        at, _ = self.ask(asked=4)
        self.assertEqual(len(at.session_state["history"]), 5)
        self.assertIn("0 of 5 questions left", [c.value for c in at.caption])

    def test_sixth_question_is_refused_without_calling_any_service(self):
        at, mocks = self.ask(asked=5)
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["reply"]["error"]["title"], "You've used all 5 questions")
        self.assertEqual(len(at.session_state["history"]), 5)
        for m in mocks.values():
            m.assert_not_called()

    def test_busy_service_shows_a_plain_error_and_uses_up_no_question(self):
        at, _ = self.ask(asked=2, answer=mock.Mock(side_effect=RuntimeError("503 UNAVAILABLE. {'error': {'code': 503}}")))
        self.assertIn("too busy", at.session_state["reply"]["error"]["detail"])
        self.assertEqual(len(at.session_state["history"]), 2)

    def test_no_documents(self):
        at, _ = self.ask(retrieve=mock.Mock(return_value=[]))
        self.assertEqual(at.session_state["reply"]["error"]["title"], "There are no documents yet")


if __name__ == "__main__":
    unittest.main()
