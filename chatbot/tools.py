import json
from pathlib import Path
import pandas as pd
from utils.model_loader import ROOT, CLASSES, generate, load
from utils.visualization import METHODS, gray
from views.explainability import BATCH_GUIDE, GUIDE, explain, explain_gan_batch

MODELS = json.loads(Path(__file__).with_name("knowledge_base.json").read_text(encoding="utf-8"))
METRICS = {
    "FID": "Fréchet Inception Distance compares the means and covariances of real and generated image features. Lower values indicate a closer match.",
    "KID Mean": "Kernel Inception Distance compares feature distributions using a kernel. Lower mean values indicate a closer match.",
    "KID Std": "KID standard deviation measures how much KID varied across sampled subsets. A small spread alone does not imply high quality.",
    "Diversity": "Average absolute pixel differences between randomly paired samples within each class. Higher values show variation, which can also come from noise or binary pixels."
}
NOTE = "Diffusion used 202 Normal images from its training pool. Its scores are exploratory and excluded from rankings against the six models evaluated on 808 balanced images."


def get_model_metrics(names):
    df = pd.read_csv(ROOT / "data/metrics.csv").set_index("Model")
    return df.loc[names or list(MODELS), list(METRICS)].reset_index()


def project_facts():
    """Unranked records for online chat, independent of the user's question."""
    return {
        "dataset": "COVID-19 Radiography Database, 21,165 grayscale images at 64x64",
        "classes": CLASSES,
        "models": MODELS,
        "xai": METHODS,
        "cGAN_and_ACGAN_batch_xai": BATCH_GUIDE,
        "metric_definitions": METRICS,
        "evaluation": {"Diffusion": "202 Normal images from its training pool",
                       "other models": "808 class-balanced images"},
        "scores": get_model_metrics([]).to_dict("records"),
    }


def compare_models(names):
    return "\n\n".join(f"**{n}** — {MODELS[n]}" for n in names)


def recommend_model(scores, metric, direction="best"):
    candidates = scores[scores.Model != "Diffusion"].dropna(subset=[metric])
    if candidates.empty:
        raise ValueError("No comparable conditional model scores are available.")
    if direction in ("best", "worst"):
        highest = (metric == "Diversity") == (direction == "best")
    else:
        highest = direction == "highest"
    ranked = candidates.sort_values(metric, ascending=not highest, ignore_index=True)
    first = ranked.iloc[0]
    extreme = "highest" if highest else "lowest"
    reason = f"**{first.Model}** has the {extreme} {metric} ({first[metric]:.6f}) among the compared models."
    return first.Model, reason, ranked


def explain_model(name):
    guide = BATCH_GUIDE if name in ("cGAN", "ACGAN") else GUIDE[name]
    return f"**{name}** — {MODELS[name]}\n\n**{METHODS[name]}** — {guide}"


def generate_image(name, label, count, seed, session):
    if name == "Diffusion" and label != "Normal":
        raise ValueError("Diffusion only supports Normal. Choose a conditional model for that label.")
    index = CLASSES.index(label)
    images, seconds = generate(name, load(name, session), index, count, seed, session=session)
    return [gray(x) for x in images], [f"{name} · {label} · Sample {i+1}" for i in range(count)], seconds


def run_xai(name, label, seed, session, sample):
    if name in ("cGAN", "ACGAN"):
        if "batch" in session and session.batch[0][0] == name and CLASSES[session.batch[0][1]] != label:
            raise ValueError(f"The saved {name} batch has a different class. Generate a {label} batch first.")
        pictures, captions = explain_gan_batch(name, session, sample)
        _, _, count, original_seed, _ = session.batch[0]
        which = f"All {count} samples" if sample is None and count > 1 else f"Sample {sample or 1}"
        detail = f"**{name} · Latent interpolation** · {label} · {which} · Seed {original_seed}\n\n{BATCH_GUIDE}"
        return pictures, captions, detail

    if "batch" not in session:
        raise ValueError("Generate a batch first, or use the Explainability page to upload a chest X-ray.")
    (source, index, count, _, _), images, _ = session.batch[:3]
    if sample is not None and not 1 <= sample <= count:
        raise ValueError(f"Choose a sample from 1 to {count}.")
    if CLASSES[index] != label or (name == "Diffusion" and label != "Normal"):
        raise ValueError("The chosen label differs from the batch or training subset. Use Explainability to review the input.")
    selected = range(1, count + 1) if sample is None else [sample]
    which = f"All {count} samples" if len(selected) > 1 else f"Sample {selected[0]}"
    detail = f"Input from {source} · {label} · {which}."
    model = load(name, session)
    step = min(250, getattr(model, "steps", 1000) - 1)
    if name in ("FVSBN", "CNADE"):
        detail += " Target pixel (32, 32)."
    if name == "Diffusion":
        detail += f" Noise step {step}."
    pictures, captions = [], []
    for i in selected:
        panels, titles = explain(name, model, images[i - 1], index, seed, 2080, step)
        pictures.extend(panels)
        captions.extend([f"Sample {i} · {title}" for title in titles] if len(selected) > 1 else titles)
    return pictures, captions, detail
