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

    @patch("chatbot.planner.choose")
    def test_opposite_questions_in_one_chat(self, choose):
        for provider in ("Offline", "OpenAI", "Gemini"):
            history = []
            for word, model in [("best", "ACGAN"), ("worst", "FVSBN"), ("best", "ACGAN")]:
                question = f"Which model performed {word}?"
                reply = self.ask(question, history, provider=provider, model="CVAE")
                self.assertEqual(reply["models"], [model])
                self.assertEqual(reply["table"].Model.iloc[0], model)
                self.assertIn("FID", reply["content"])
                history.extend([dict(role="user", content=question), dict(role="assistant", **reply)])
        choose.assert_not_called()

    def test_metric_direction(self):
        for prompt, model in [("Highest FID", "FVSBN"), ("Lowest FID", "ACGAN"),
                              ("Worst KID mean", "CNADE"), ("Highest KID Std", "FVSBN"),
                              ("Least diverse", "CVAE"), ("Best diversity", "FVSBN")]:
            self.assertEqual(self.ask(prompt)["models"], [model])
        reply = self.ask("Which has the highest diversity, CVAE or cGAN?")
        self.assertEqual(reply["models"], ["cGAN"])
        history = [dict(role="assistant", **reply)]
        self.assertEqual(self.ask("And the lowest?", history)["models"], ["CVAE"])

    @patch("chatbot.tools.generate_image", return_value=([], [], .1))
    def test_generate_worst(self, generate):
        self.ask("Generate 2 COVID images with the worst FID", session={})
        generate.assert_called_once_with("FVSBN", "COVID", 2, 42, {})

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

    @patch("chatbot.planner.urlopen")
    def test_offline_never_calls_api(self, request):
        result = self.ask("Compare CVAE and CNADE", provider="Offline")
        request.assert_not_called()
        self.assertEqual(result["mode"], "Local")

    @patch.dict("os.environ", {"GEMINI_API_KEY": "mock-key", "GEMINI_MODEL": "test-flash"})
    @patch("chatbot.planner.urlopen")
    def test_gemini_router(self, request):
        call = {"name": "get_model_metrics", "args": {"models": ["CVAE"]}}
        parts = [{"text": "Planning"}, {"functionCall": call}]
        reply = {"candidates": [{"content": {"parts": parts}}]}
        request.return_value = io.BytesIO(json.dumps(reply).encode())
        history = [{"role": "assistant", "content": "CVAE", "pictures": [object()]}]
        result = self.ask("Show me its scores", history, provider="Gemini")
        self.assertEqual(result["mode"], "Gemini tool selection")
        self.assertEqual(result["table"].Model.tolist(), ["CVAE"])
        sent = request.call_args.args[0]
        self.assertTrue(sent.full_url.endswith("/test-flash:generateContent"))
        self.assertEqual(sent.get_header("X-goog-api-key"), "mock-key")
        self.assertNotIn("Authorization", sent.headers)
        payload = json.loads(sent.data)
        self.assertEqual(payload["contents"][0]["role"], "model")
        self.assertNotIn("pictures", str(payload))
        request.side_effect = TimeoutError()
        self.assertIn("fallback", self.ask("Compare CVAE and CNADE", provider="Gemini")["mode"])

    @patch("chatbot.tools.generate_image")
    @patch("chatbot.planner.choose", return_value=("generate_image", {"models": ["CVAE"]}))
    def test_rejected_action_is_discarded(self, choose, generate):
        result = self.ask("Compare CVAE and CNADE", provider="Gemini", session={})
        self.assertIn("fallback", result["mode"])
        self.assertEqual(result["tools"], ["get_model_metrics", "compare_models"])
        generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
