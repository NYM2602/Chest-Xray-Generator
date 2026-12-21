from importlib import import_module
import streamlit as st
import torch
from utils.model_loader import load, CLASSES
from utils.preprocessing import preprocess
from utils.visualization import controls, gallery, gray, overlay, METHODS

GUIDE = {
    "cGAN": "Follow the transition between two noise vectors with a fixed class. The percentage shows progress toward the second vector.",
    "BiGAN": "Orange marks larger absolute differences between the input and its reconstruction.",
    "CVAE": "Orange marks patches where masking changes the encoder distribution most, measured by KL divergence.",
    "FVSBN": "The green ring marks the target. Red raises the logit for a white pixel and blue lowers it. Contributions multiply each earlier pixel by its weight.",
    "CNADE": "The green ring marks the target. Red supports the observed binary pixel and blue opposes it, relative to an all-zero prefix.",
    "Diffusion": "Orange marks patches where masking the noisy input changes predicted noise most at the selected timestep."
}
GUIDE["ACGAN"] = GUIDE["cGAN"]


def explain(name, model, x, label, seed, target, step):
    module = import_module(f"xai.{name.lower()}_xai")
    if name in ("cGAN", "ACGAN"):
        frames = module.interpolate(model, label, seed, 8)
        return [gray(v) for v in frames], [f"{i/7:.0%}" for i in range(8)]
    if name == "BiGAN":
        rec, err = module.reconstruct(model, x, label)
        return [gray(x), gray(rec), overlay(x, err)], ["Input", "Reconstruction", "Absolute error"]
    if name == "CVAE":
        heat = module.cvae_occlusion_sensitivity(model, x, label)
        with torch.no_grad():
            y = torch.tensor([label], device=next(model.parameters()).device)
            mu, _ = model.encode(x[None].to(y.device), y)
            rec = model.decode(mu, y)
        return [gray(x), gray(rec), overlay(x, heat)], ["Input", "Mean reconstruction", "Posterior change"]
    if name == "Diffusion":
        heat = module.diffusion_occlusion_sensitivity(model, x*2-1, step, seed=seed)
        return [gray(x), overlay(x, heat)], ["Input", f"Noise sensitivity · step {step}"]
    binary = (x >= getattr(model, "threshold", .5)).float()
    if name == "CNADE":
        h = module.nade_integrated_gradients(model, x, label, target)
        return [gray(x), gray(binary), overlay(x, h, True, target)], ["Input", "Binary input", "Integrated gradients"]
    w, h = module.dependencies(model, x, target)
    return [gray(binary), overlay(binary, w, True, target), overlay(binary, h, True, target)], ["Binary input", "Weights", "Contributions"]


def show():
    st.title("Explainability")
    name, label, seed, ready = controls("xai")
    st.subheader(METHODS[name])
    st.write(GUIDE[name])
    s = st.session_state
    x, target, step = None, 0, 0
    if name not in ("cGAN", "ACGAN"):
        upload = st.file_uploader("De-identified image · PNG or JPEG", type=["png", "jpg", "jpeg"])
        if upload:
            x = preprocess(upload)
        elif "batch" in s:
            (source, source_label, *_), batch, _ = s.batch
            st.caption(f"Using the first generated {source} image · {CLASSES[source_label]}. Upload a file to replace it.")
            x = batch[0]
        else:
            st.caption("You can also generate an image first and use it here.")
            ready = False
    if name in ("FVSBN", "CNADE"):
        a, b = st.columns(2)
        target = a.slider("Target row", 0, 63, 32)*64 + b.slider("Target column", 0, 63, 32)
        if target == 0:
            st.info("The first pixel has no earlier pixels. Select a different target.")
            ready = False
    if name == "Diffusion" and ready:
        step = st.slider("Noise timestep", 0, load(name, s).steps - 1, min(250, s.active_model.steps-1))
    key = (name, label, seed, target, step, x.numpy().tobytes() if x is not None else None, s.device)
    if st.button("Run explanation", type="primary", disabled=not ready):
        with st.spinner("Computing explanation…"):
            s.explanation = key, explain(name, load(name, s), x, label, seed, target, step)
    if ready and "explanation" in s and s.explanation[0] == key:
        gallery(*s.explanation[1], "explain_"+name)
        st.caption("Overlay intensity is scaled separately for each map. These visualizations describe model behavior only.")
