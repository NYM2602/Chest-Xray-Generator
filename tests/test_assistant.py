"""Offline assistant tests. No trained files or network connection needed."""
import io
import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from chatbot.chatbot import get_response
from chatbot import tools


class AssistantTests(unittest.TestCase):
    def ask(self, prompt, history=None, **kwargs):
        return get_response(prompt, history or [], dict(structured=True, **kwargs))

    def test_recommendation(self):
        result = self.ask("Which model has the lowest KID?")
        self.assertEqual(result["models"], ["ACGAN"])
        self.assertNotIn("Diffusion", result["table"].Model.tolist())
        self.assertEqual(self.ask("Highest diversity?")["models"], ["FVSBN"])

    def test_compare_and_follow_up(self):
        result = self.ask("Compare CVAE and cGAN")
        self.assertEqual(result["table"].Model.tolist(), ["CVAE", "cGAN"])
        history = [dict(role="assistant", **self.ask("Explain CVAE"))]
        self.assertEqual(self.ask("What is its FID?", history)["table"].Model.tolist(), ["CVAE"])
        self.assertIn("104.888", get_response("ACGAN scores", []))

    def test_methods(self):
        for name in tools.MODELS:
            self.assertIn(tools.METHODS[name], self.ask(f"Explain {name}")["content"])

    def test_constraints(self):
        self.assertIn("Normal", self.ask("Generate COVID with Diffusion", session={})["content"])
        self.assertIn("cannot diagnose", self.ask("Diagnose my X-ray")["content"])
        self.assertIn("1–8", self.ask("Generate 100 images")["content"])
        with patch("utils.model_loader.locate", return_value=None):
            self.assertIn("weights/", self.ask("Generate with CVAE", session={})["content"])

    @patch("chatbot.tools.generate_image", return_value=([], [], .1))
    def test_chain(self, generate):
        result = self.ask("Generate 2 COVID images using the lowest FID", session={})
        self.assertEqual(result["tools"], ["get_model_metrics", "recommend_model", "generate_image"])
        generate.assert_called_once_with("ACGAN", "COVID", 2, 42, {})

    @patch.dict("os.environ", {"OPENAI_API_KEY": "mock"})
    @patch("chatbot.planner.urlopen")
    def test_online_router_and_fallback(self, request):
        function = dict(name="get_model_metrics", arguments=json.dumps(dict(models=["BiGAN"])))
        payload = dict(choices=[dict(message=dict(tool_calls=[dict(function=function)]))])
        request.return_value = io.BytesIO(json.dumps(payload).encode())
        result = self.ask("Show me that score", online=True, session=SimpleNamespace())
        self.assertEqual(result["table"].Model.tolist(), ["BiGAN"])
        request.side_effect = TimeoutError()
        self.assertIn("fallback", self.ask("Compare CVAE and CNADE", online=True)["mode"])


if __name__ == "__main__":
    unittest.main()
