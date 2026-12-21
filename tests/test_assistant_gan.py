"""Check GAN explanations against the exact generated images without real weights."""
import unittest
from unittest.mock import patch

import torch
from chatbot.chatbot import get_response
from utils.visualization import overlay


class Session(dict):
    __setattr__ = dict.__setitem__

    def __getattr__(self, key):
        if key in self:
            return self[key]
        raise AttributeError(key)


class TinyGenerator(torch.nn.Module):
    latent_dim = 8

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.5), requires_grad=False)

    def forward(self, noise, labels):
        pixels = torch.sigmoid(noise * self.scale + labels[:, None] * 0.1)
        return pixels.repeat(1, 512).reshape(-1, 1, 64, 64)


class GanExplanationTests(unittest.TestCase):
    def setUp(self):
        self.session = Session(device="cpu", trusted=False)
        self.history = []
        model = TinyGenerator().eval()
        self.enterContext(patch("chatbot.tools.load", return_value=model))
        self.enterContext(patch("views.explainability.load", return_value=model))

    def ask(self, text, provider="Offline"):
        context = dict(session=self.session, structured=True, provider=provider, model="CVAE", label="Normal")
        reply = get_response(text, self.history, context)
        self.history.extend([dict(role="user", content=text), dict(role="assistant", **reply)])
        return reply

    def check_pairs(self, reply, originals):
        pictures = reply.get("pictures", [])
        self.assertEqual(len(pictures), 2 * len(originals), reply["content"])
        self.assertEqual(len(reply["captions"]), len(pictures))
        self.assertEqual(pictures[::2], originals)
        self.assertTrue(all(overlay.mode == "RGB" for overlay in pictures[1::2]))

    def test_batch_and_numbered_sample(self):
        for name in ("ACGAN", "cGAN"):
            with self.subTest(name=name):
                originals = self.ask(f"Generate 4 COVID images with {name} using seed 17")["pictures"]
                self.assertEqual(len(originals), 4)
                self.check_pairs(self.ask("Perform XAI on them"), originals)
                self.check_pairs(self.ask("Run XAI on sample 3"), [originals[2]])
                self.assertFalse(self.ask("Run XAI on sample 5").get("pictures"))

    def test_map_uses_recorded_latent_and_class(self):
        self.ask("Generate 3 Normal images with ACGAN using seed 37")
        batch = self.session.batch
        model = TinyGenerator().eval()
        labels = torch.full((3,), 2)
        with torch.inference_mode():
            self.assertTrue(torch.equal(model(batch.latents, labels), batch.images))
            steps = [model(batch.latents * t, labels) for t in (.75, .5, .25, 0)]
            changes = (torch.stack(steps) - batch.images).abs().mean(0)
        with patch("torch.randn", side_effect=AssertionError("Unexpected random sample")):
            result = self.ask("Run XAI on sample 2")
        self.assertEqual(result["pictures"][1], overlay(batch.images[1], changes[1]))
        self.assertIs(self.session.batch, batch)

    def test_changed_weights_require_new_batch(self):
        self.session.active_key = ("acgan.pth", 1, "cpu", False)
        self.ask("Generate 2 images with ACGAN")
        self.session.active_key = ("acgan.pth", 2, "cpu", False)
        self.assertIn("checkpoint changed", self.ask("Perform XAI on them")["content"])

    def test_missing_or_different_batch(self):
        self.assertFalse(self.ask("Perform ACGAN XAI on sample 1").get("pictures"))
        self.ask("Generate 2 images with cGAN")
        self.assertFalse(self.ask("Perform ACGAN XAI on sample 1").get("pictures"))

    def test_latest_batch_replaces_previous_images(self):
        self.ask("Generate 4 images with ACGAN using seed 22")
        originals = self.ask("Generate 1 image with ACGAN using seed 23")["pictures"]
        self.check_pairs(self.ask("Perform XAI on them"), originals)
        self.assertFalse(self.ask("Run XAI on sample 2").get("pictures"))

    @patch("chatbot.planner.has_key", return_value=True)
    @patch("chatbot.planner.choose", return_value=("run_xai", {"sample": 1}))
    def test_plural_request_overrides_provider_default(self, choose, has_key):
        originals = self.ask("Generate 4 images using ACGAN")["pictures"]
        for provider in ("OpenAI", "Gemini"):
            with self.subTest(provider=provider):
                reply = self.ask("Perform XAI on them", provider)
                self.assertEqual(reply["mode"], provider)
                self.check_pairs(reply, originals)
