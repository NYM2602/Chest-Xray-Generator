"""Streamlit assistant checks with fake credentials and no network or checkpoints."""
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class AssistantUITests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", OPENAI_API_KEY="mock", GEMINI_API_KEY="mock"))
        self.enterContext(patch("dotenv.load_dotenv"))
        self.enterContext(patch("utils.model_loader.locate", return_value=None))
        self.post = self.enterContext(patch("chatbot.planner.post"))
        self.post.return_value = {"choices": [{"message": {"content": "Mock OpenAI reply"}}]}

    def open_assistant(self):
        path = Path(__file__).resolve().parents[1] / "app.py"
        self.app = AppTest.from_file(str(path), default_timeout=30).run()
        self.app.sidebar.radio[0].set_value("Assistant").run()
        self.assertEqual(self.mode().value, "OpenAI")

    def mode(self):
        return next(box for box in self.app.selectbox if box.label == "Assistant mode")

    def ask(self, text):
        self.app.chat_input[0].set_value(text).run()
        self.assertFalse(self.app.exception or self.app.error)
        return self.app.session_state.conversation[-1]

    @patch.dict("os.environ", OPENAI_API_KEY=" ")
    def test_missing_key_falls_back_to_offline(self):
        self.open_assistant()
        self.assertTrue(any("OPENAI_API_KEY" in w.value and "Offline" in w.value for w in self.app.warning))
        self.assertIn("CVAE", self.ask("Explain CVAE")["content"])
        self.post.assert_not_called()

    def test_mode_survives_navigation(self):
        self.open_assistant()
        for provider in ("Gemini", "Offline"):
            self.mode().select(provider).run()
            self.app.sidebar.radio[0].set_value("Overview").run()
            self.app.sidebar.radio[0].set_value("Assistant").run()
            self.assertEqual(self.mode().value, provider)

    def test_openai_shows_answer_and_excludes_private_history(self):
        self.open_assistant()
        self.mode().select("Offline").run()
        self.ask("Explain CVAE offline_marker")
        self.mode().select("OpenAI").run()
        self.ask("Diagnose my X-ray blocked_marker")
        self.post.assert_not_called()
        self.ask("Explain cGAN")
        self.post.assert_called_once()
        url, payload, _ = self.post.call_args.args
        self.assertTrue(url.startswith("https://api.openai.com/"))
        self.assertNotIn("offline_marker", str(payload))
        self.assertNotIn("blocked_marker", str(payload))
        self.assertTrue(any(m.value == "Mock OpenAI reply" for m in self.app.markdown))
