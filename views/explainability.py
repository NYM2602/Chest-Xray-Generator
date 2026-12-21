from importlib import import_module
import streamlit as st
import torch
from utils.model_loader import load, CLASSES
from utils.preprocessing import preprocess
from utils.visualization import controls, gallery, gray, overlay, METHODS

GUIDE = {
    "cGAN": "We keep the class fixed and blend two random noise vectors. The eight images show how the generator changes from the first vector (0%) to the second (100%).",
    "ACGAN": "We keep the class fixed and move between two noise vectors. Look for features that stay consistent across the eight images. The percentages show the blend, not classifier confidence.",
    "BiGAN": "The encoder compresses the image and the generator rebuilds it. Orange highlights pixels where the reconstruction differs most from the input.",
    "CVAE": "We hide one patch at a time and measure how much the encoder’s latent distribution changes using KL divergence. Orange marks the most influential patches.",
    "FVSBN": "The model predicts the green-ringed pixel from earlier pixels in reading order. Weights show potential influence. Contributions show what each binary pixel adds. Red favors white and blue favors black.",
    "CNADE": "Integrated gradients measures how earlier pixels affect the probability of the observed target value as the input changes from black to the binary image. The green ring marks the target. Red supports its value and blue opposes it.",
    "Diffusion": "We add noise at the selected timestep, then hide one patch at a time. Orange highlights where hiding a patch changes the model’s noise prediction most."
}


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
    if name in ("cGAN", "ACGAN"):
        st.caption("This method generates its own images from the class and seed. No input image is needed.")
    else:
        st.subheader("Input image")
        st.caption("Use a de-identified chest X-ray. The app converts uploads to 64 × 64 grayscale and cannot verify what the image shows.")
        upload = st.file_uploader("Upload a chest X-ray (PNG or JPEG)", type=["png", "jpg", "jpeg"])
        if upload is not None:
            try:
                x = preprocess(upload)
            except (OSError, ValueError) as exc:
                st.error(f"Could not open image. {exc}")
                return
            caption = upload.name
            st.caption("This upload overrides the generated batch. Remove it to use a generated sample.")
            if name != "Diffusion":
                st.caption("Choose the class that matches the image. The app does not predict the class.")
        elif "batch" in s:
            (source, source_label, _, source_seed, _), batch, _ = s.batch
            source_class = CLASSES[source_label].replace("_", " ")
            st.write(f"Latest batch from Generate · {source} · {source_class} · Seed {source_seed}")
            sample = st.selectbox("Generated image", range(1, len(batch)+1), format_func=lambda i: f"Sample {i}", key=f"sample_{source}_{source_label}_{source_seed}_{len(batch)}")
            x = batch[sample-1]
            caption = f"{source} · Sample {sample} of {len(batch)}"
            if name != "Diffusion" and source_label != label:
                st.warning(f"The sample was generated for {source_class}. Select that class above unless you intend to test a different condition.")
            if name == "Diffusion" and CLASSES[source_label] != "Normal":
                st.warning("Diffusion was trained only on Normal images. This sample is outside that training subset.")
        else:
            st.info("Upload an image here or create a batch on Generate in this session.")
            ready = False
        if x is not None:
            st.image(gray(x).resize((192, 192)), caption=f"Input for {name} · {caption}", width=192)
        if name in ("FVSBN", "CNADE"):
            st.caption("This model converts the grayscale input to black and white before attribution.")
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
