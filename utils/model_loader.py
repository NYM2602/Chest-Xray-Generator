"""Local checkpoint discovery and a one-model cache per Streamlit session."""
import io
import pickle
from pathlib import Path
from time import perf_counter
from typing import NamedTuple
from importlib import import_module

import torch
from architectures.cgan import Generator
from architectures.acgan import ACGAN_Generator
from architectures.bigan import BiGANGenerator, BiGANEncoder
from architectures.cvae import ConditionalVAE
from architectures.fvsbn import ConditionalFVSBN
from architectures.cnade import ConditionalNADE
from architectures.diffusion import UNet

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
FILES = {
    "cGAN": ["cgan.pth"],
    "ACGAN": ["acgan.pth"],
    "BiGAN": ["bigan.pth", "bigan_covid_model.pth", "bigan_covid_model.pkl"],
    "CVAE": ["cvae.pth", "best_cvae.pth"],
    "FVSBN": ["fvsbn.pth", "best_fvsbn.pth"],
    "CNADE": ["cnade.pth", "nade_model.pth", "nade_model.pkl"],
    "Diffusion": ["diffusion.pth", "diffusion_model.pth", "diffusion_model.pkl"]
}
GAN = {"cGAN": Generator, "ACGAN": ACGAN_Generator, "BiGAN": BiGANGenerator}


def locate(name):
    names = FILES[name] + [name.lower() + "_checkpoint.pth", name.lower() + ".pkl"]
    return next((ROOT / "weights" / f for f in names if (ROOT / "weights" / f).is_file()), None)


class CPUUnpickler(pickle.Unpickler):
    # Remap embedded CUDA storages in trusted plain pickle files, including BiGAN.
    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)
        return super().find_class(module, name)


def read_checkpoint(path, trusted=False):
    if path.suffix == ".pkl":
        if not trusted:
            raise ValueError("Enable trusted Pickle files in the sidebar to load this checkpoint.")
        with path.open("rb") as f:
            return CPUUnpickler(f).load()
    return torch.load(path, map_location="cpu", weights_only=True)


def build(name, ck):
    if not isinstance(ck, dict):
        raise ValueError("Expected a state dictionary or a checkpoint dictionary.")
    for key, expected in [("image_size", 64), ("channels", 1), ("image_channels", 1)]:
        if ck.get(key, expected) != expected:
            raise ValueError(f"This project expects {key} = {expected}.")
    if name != "Diffusion":
        if ck.get("num_classes", 4) != 4 or list(ck.get("classes", CLASSES)) != CLASSES:
            raise ValueError("Class order differs from the training notebook. Check the checkpoint metadata.")
    dim = int(ck.get("latent_dim", 100))
    if name in GAN:
        model = GAN[name](dim, 4, 1)
        model.latent_dim = dim
    elif name == "CVAE":
        model = ConditionalVAE(dim, 4)
    elif name == "CNADE":
        model = ConditionalNADE(64, int(ck.get("hidden_dim", 128)), 4)
    elif name == "FVSBN":
        model = ConditionalFVSBN(64, 4)
        model.threshold = float(ck.get("threshold", 0.5))
    else:
        model = UNet(1, int(ck.get("base_channels", 64)))
        model.steps = int(ck.get("num_timesteps", 1000))
        if model.steps < 2:
            raise ValueError("Invalid diffusion timestep count.")
    keys = ("generator_state_dict", "model_state_dict", "model_state", "state_dict", "model")
    state = next((ck[k] for k in keys if k in ck), ck)
    model.load_state_dict(state, strict=True)
    if name == "BiGAN" and "encoder_state_dict" in ck:
        model.encoder = BiGANEncoder(dim, 4, 1)
        model.encoder.load_state_dict(ck["encoder_state_dict"], strict=True)
    if any(not torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("Checkpoint contains non-finite weights.")
    return model.eval().requires_grad_(False)


def load(name, session):
    path = locate(name)
    if path is None:
        raise FileNotFoundError(f"Place {FILES[name][0]} in weights/ and refresh.")
    key = (path, path.stat().st_mtime_ns, session.device, session.trusted)
    if session.get("active_key") != key:
        session.pop("active_model", None)
        session.pop("active_key", None)
        model = build(name, read_checkpoint(path, session.trusted))
        session.active_model = model.to(session.device)
        session.active_key = key
    return session.active_model


class GeneratedBatch(NamedTuple):
    key: tuple
    images: torch.Tensor
    seconds: float
    latents: torch.Tensor | None
    checkpoint: tuple


@torch.inference_mode()
def generate(name, model, label, count, seed, progress=None, *, session=None):
    """Only Generate and Assistant pass a session. Compare leaves the latest batch intact."""
    group = "gan" if name in GAN else name.lower()
    sample = import_module(f"generation.{group}_generation").sample
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    labels = torch.full((count,), label, device=device, dtype=torch.long)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    latents = None
    if session is not None and name in ("cGAN", "ACGAN"):
        images, latents = sample(model, labels, rng, progress, return_latents=True)
        latents = latents.cpu()
    else:
        images = sample(model, labels, rng, progress)
    images = images.cpu()
    elapsed = perf_counter() - start
    if images.shape != (count, 1, 64, 64) or not torch.isfinite(images).all():
        raise ValueError("Unexpected output shape or non-finite image values.")
    images = images.clamp(0, 1)
    if session is not None:
        key = (name, label, count, seed, session.device)
        checkpoint = session.get("active_key", ())[:2]
        session.batch = GeneratedBatch(key, images, elapsed, latents, checkpoint)
        session.pop("explanation", None)
    return images, elapsed
