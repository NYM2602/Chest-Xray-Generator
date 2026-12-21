"""Assistant tests. No trained files or network connection needed."""
import io
import json
import unittest
from http.client import IncompleteRead
from urllib.error import HTTPError
from unittest.mock import patch
from types import SimpleNamespace

import torch

from chatbot.chatbot import get_response
from chatbot import tools


class AssistantTests(unittest.TestCase):
    def setUp(self):
        # Never use developer credentials when running the suite.
        self.enterContext(patch.dict("os.environ", OPENAI_API_KEY="", GEMINI_API_KEY=""))

    def ask(self, prompt, history=None, **kwargs):
        return get_response(prompt, history or [], dict(structured=True, **kwargs))

    @patch.dict("os.environ", OPENAI_API_KEY="mock")
    @patch("chatbot.planner.post")
    def test_openai_default_and_history_isolation(self, post):
        post.return_value = {"choices": [{"message": {"content": "OpenAI answer"}}]}
        history = [dict(role="user", provider=name, content=body) for name, body in
                   [("Gemini", "private"), (None, "blocked"), ("OpenAI", "same chat")]]
        reply = self.ask("Which model performed best?", history)
        self.assertEqual(reply["mode"], "OpenAI")
        messages = post.call_args.args[1]["messages"]
        self.assertEqual([m["content"] for m in messages[1:]], ["same chat", "Which model performed best?"])
        self.ask("Explain CVAE", online=False)
        post.assert_called_once()

    @patch.dict("os.environ", OPENAI_API_KEY="mock")
    @patch("chatbot.planner.urlopen", side_effect=IncompleteRead(b"private"))
    def test_interrupted_request(self, request):
        reply = self.ask("Which model performed worst?")
        self.assertIn("Incomplete API response", reply["mode"])
        self.assertNotIn("private", reply["mode"])
        self.assertEqual(reply["models"], ["FVSBN"])

    @patch("chatbot.tools.generate_image")
    @patch("chatbot.tools.run_xai")
    def test_non_actions_leave_batch_alone(self, xai, generate):
        for message in ["Explain the CVAE", "How do I run XAI?", "Do not run XAI",
                        "Does FVSBN use XAI?", "Do you use XAI?", "How can I use XAI?",
                        "Explain how to use XAI", "Don’t use XAI", "Which models use XAI?",
                        "Show sample 2", "Don't generate images", "What does a sample mean?"]:
            self.ask(message, model="CVAE", session={}, provider="Offline")
        xai.assert_not_called()
        generate.assert_not_called()

    @patch.dict("os.environ", OPENAI_API_KEY="mock")
    @patch("chatbot.planner.choose", return_value=("generate_image", {"models": [], "label": "Normal"}))
    @patch("chatbot.tools.generate_image", return_value=([], [], .2))
    def test_explicit_settings_override_provider_defaults(self, generate, choose):
        self.ask("Generate 2 COVID images using CVAE with seed 0", session={}, model="ACGAN")
        generate.assert_called_once_with("CVAE", "COVID", 2, 0, {})

    @patch.dict("os.environ", OPENAI_API_KEY="mock")
    @patch("chatbot.planner.choose", return_value=("generate_image", {}))
    @patch("chatbot.tools.generate_image")
    @patch("chatbot.tools.run_xai")
    def test_wrong_action_does_not_replace_batch(self, xai, generate, choose):
        reply = self.ask("Run XAI on sample 2", session={}, model="CVAE")
        self.assertIn("specify", reply["content"])
        xai.assert_not_called()
        generate.assert_not_called()

    @patch.dict("os.environ", OPENAI_API_KEY="mock", GEMINI_API_KEY="mock")
    @patch("chatbot.planner.post")
    @patch("chatbot.tools.load")
    def test_use_xai_on_fvsbn(self, load, post):
        class Session(dict):
            pass

        # Different active pixels give different contributions for the same target.
        images = torch.zeros(3, 1, 64, 64)
        for i in range(3):
            images[i, 0, i, i] = 1
        session = Session()
        session.batch = (("FVSBN", 0, 3, 17, "cpu"), images, 0.1)
        session["batch"] = session.batch
        weights = {2080: torch.linspace(-1, 1, 4096)}
        load.return_value = SimpleNamespace(weight=weights, image_size=64, threshold=0.5)
        args = dict(models=["FVSBN"], label="Normal", sample=1)
        function = dict(name="run_xai", arguments=json.dumps(args))
        call = dict(name="run_xai", args=args)
        for mode in ("Offline", "OpenAI", "Gemini"):
            with self.subTest(mode=mode):
                if mode == "OpenAI":
                    post.return_value = dict(choices=[dict(message=dict(tool_calls=[dict(function=function)]))])
                elif mode == "Gemini":
                    post.return_value = dict(candidates=[dict(content=dict(parts=[dict(functionCall=call)]))])
                ctx = dict(provider=mode, session=session, model="ACGAN", label="Normal")
                first = self.ask("Now use xai", **ctx)
                self.assertEqual(first["mode"], "Local" if mode == "Offline" else mode)
                self.assertEqual(first["tools"][-1], "run_xai")
                self.assertEqual(first["captions"], ["Binary input", "Weights", "Contributions"])
                batch = self.ask("Use XAI on them", **ctx)
                self.assertEqual(batch["columns"], 3)
                self.assertEqual(batch["pictures"][::3], [tools.gray(x) for x in images])
                self.assertEqual(len(batch["pictures"]), 9)
                self.assertNotEqual(batch["pictures"][2], batch["pictures"][5])
                third = self.ask("Can you use XAI on sample 3?", **ctx)
                self.assertEqual(third["pictures"], batch["pictures"][6:])
                self.assertIn("1 to 3", self.ask("Use XAI on image 4", **ctx)["content"])

    @patch("chatbot.tools.run_xai", return_value=([], [], "Sample 2"))
    def test_method_and_ordinal(self, xai):
        self.ask("Can you run integrated gradients on the second sample?", provider="Offline", session={})
        xai.assert_called_once_with("CNADE", "Normal", 42, {}, 2)
        self.ask("Show XAI on the generated image", model="CVAE", provider="Offline", session={})
        self.assertEqual(xai.call_count, 2)

    @patch("chatbot.tools.generate_image")
    def test_invalid_numbers(self, generate):
        for msg in ["Generate -2 images", "Generate 10000000 images", "Generate with seed -1",
                    "Generate with seed 123456789123"]:
            self.assertIn("1–8", self.ask(msg, session={}, model="CVAE")["content"])
        generate.assert_not_called()

    def test_named_subject_is_not_its_own_comparison_group(self):
        reply = self.ask("Does ACGAN have the highest FID?")
        self.assertEqual(reply["models"], ["FVSBN"])
        self.assertIn("104.888962", reply["content"])
        self.assertEqual(self.ask("Worst KID standard deviation")["models"], ["FVSBN"])

    def test_recommendation(self):
        result = self.ask("Which model has the lowest KID?")
        self.assertEqual(result["models"], ["ACGAN"])
        self.assertNotIn("Diffusion", result["table"].Model.tolist())
        self.assertEqual(self.ask("Highest diversity?")["models"], ["FVSBN"])

    def test_opposite_questions_in_one_chat(self):
        history = []
        for word, model in [("best", "ACGAN"), ("worst", "FVSBN"), ("best", "ACGAN")]:
            question = f"Which model performed {word}?"
            reply = self.ask(question, history, model="CVAE")
            self.assertEqual(reply["models"], [model])
            self.assertEqual(reply["table"].Model.iloc[0], model)
            self.assertIn("FID", reply["content"])
            history.extend([dict(role="user", content=question), dict(role="assistant", **reply)])

    @patch("chatbot.tools.recommend_model")
    @patch("chatbot.planner.post")
    @patch.dict("os.environ", {"OPENAI_API_KEY": "mock", "GEMINI_API_KEY": "mock"})
    def test_provider_interprets_unranked_scores(self, post, rank):
        for provider in ("OpenAI", "Gemini"):
            history = []
            for word, body in [("best", "ACGAN by FID, FVSBN by diversity."),
                               ("worst", "FVSBN by FID, CVAE by diversity.")]:
                if provider == "OpenAI":
                    post.return_value = {"choices": [{"message": {"content": body}}]}
                else:
                    post.return_value = {"candidates": [{"content": {"parts": [{"text": body}]}}]}
                question = f"Which model performed {word}?"
                reply = self.ask(question, history, provider=provider)
                self.assertEqual(reply["content"], body)
                self.assertEqual(reply["mode"], provider)
                payload = post.call_args.args[1]
                if provider == "OpenAI":
                    system = payload["messages"][0]["content"]
                    self.assertEqual(payload["tool_choice"], "auto")
                else:
                    system = payload["systemInstruction"]["parts"][0]["text"]
                    self.assertEqual(payload["toolConfig"]["functionCallingConfig"]["mode"], "AUTO")
                facts = json.loads(system.splitlines()[-1])["project"]
                self.assertEqual(facts["scores"], tools.get_model_metrics([]).to_dict("records"))
                self.assertNotIn("recommend_model", json.dumps(payload))
                history.extend([dict(role="user", provider=provider, content=question),
                                dict(role="assistant", provider=provider, **reply)])
        rank.assert_not_called()

    @patch.dict("os.environ", GEMINI_API_KEY="mock")
    @patch("chatbot.tools.generate_image", return_value=([], [], .2))
    @patch("chatbot.planner.choose", return_value=("generate_image", {"models": ["CNADE"]}))
    def test_online_experiment_uses_provider_choice(self, choose, generate):
        self.ask("Generate 2 COVID images with the best model", provider="Gemini", session={})
        generate.assert_called_once_with("CNADE", "COVID", 2, 42, {})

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

    @patch.dict("os.environ", {"OPENAI_API_KEY": "mock"})
    @patch("chatbot.planner.post")
    @patch("chatbot.tools.run_xai", return_value=([], [], "Sample 2"))
    def test_openai_xai_uses_batch_and_sample(self, run, post):
        class Session(dict):
            batch = (("CVAE", 0, 2, 17, "cpu"), [], 0.1)

        session = Session(batch=Session.batch)
        args = dict(models=["ACGAN"], label="Normal", sample=2)
        function = dict(name="run_xai", arguments=json.dumps(args))
        post.return_value = dict(choices=[dict(message=dict(tool_calls=[dict(function=function)]))])
        reply = self.ask("Run XAI on the second image", provider="OpenAI", session=session,
                         model="ACGAN", label="Normal")
        self.assertEqual(reply["mode"], "OpenAI")
        run.assert_called_once_with("CVAE", "COVID", 17, session, 2)
        schemas = {t["function"]["name"]: t["function"]["parameters"]["properties"]
                   for t in post.call_args.args[1]["tools"]}
        self.assertIn("sample", schemas["run_xai"])
        self.assertNotIn("count", schemas["run_xai"])
        self.assertNotIn("sample", schemas["generate_image"])

    @patch.dict("os.environ", OPENAI_API_KEY="mock")
    @patch("chatbot.planner.choose")
    def test_xai_fallback_preserves_safe_error(self, choose):
        choose.side_effect = HTTPError("private-url", 429, "secret", {}, None)
        reply = self.ask("Run XAI with CVAE", provider="OpenAI", session={})
        self.assertIn("HTTP 429", reply["mode"])
        self.assertNotIn("secret", str(reply))
        self.assertIn("Generate a batch first", reply["content"])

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
        payload = dict(choices=[dict(message=dict(content="BiGAN scored 180.181168 on FID."))])
        request.return_value = io.BytesIO(json.dumps(payload).encode())
        result = self.ask("Show me that score", online=True, session=SimpleNamespace())
        self.assertEqual(result["models"], ["BiGAN"])
        self.assertEqual(result["mode"], "OpenAI")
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
        parts = [{"thought": True, "text": "hidden"}, {"text": "CVAE scored 250.991730 on FID."}]
        reply = {"candidates": [{"content": {"parts": parts}}]}
        request.return_value = io.BytesIO(json.dumps(reply).encode())
        history = [{"role": "assistant", "provider": "Gemini", "content": "CVAE", "pictures": [object()]}]
        result = self.ask("Show me its scores", history, provider="Gemini")
        self.assertEqual(result["mode"], "Gemini")
        self.assertEqual(result["content"], parts[1]["text"])
        self.assertEqual(result["models"], ["CVAE"])
        sent = request.call_args.args[0]
        self.assertTrue(sent.full_url.endswith("/test-flash:generateContent"))
        self.assertEqual(sent.get_header("X-goog-api-key"), "mock-key")
        self.assertNotIn("Authorization", sent.headers)
        payload = json.loads(sent.data)
        self.assertEqual(payload["contents"][0]["role"], "model")
        self.assertNotIn("pictures", str(payload))
        request.side_effect = TimeoutError()
        self.assertIn("fallback", self.ask("Compare CVAE and CNADE", provider="Gemini")["mode"])

    @patch.dict("os.environ", GEMINI_API_KEY="mock")
    @patch("chatbot.tools.generate_image")
    @patch("chatbot.planner.choose", return_value=("generate_image", {"models": ["CVAE"]}))
    def test_rejected_action_is_discarded(self, choose, generate):
        result = self.ask("Compare CVAE and CNADE", provider="Gemini", session={})
        self.assertIn("fallback", result["mode"])
        self.assertEqual(result["tools"], ["get_model_metrics", "compare_models"])
        generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
