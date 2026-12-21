import streamlit as st
from utils.model_loader import load, generate, CLASSES
from utils.visualization import controls, gallery, gray


def show():
    st.title("Generate X-rays")
    st.caption("Choose a model and a seed to reproduce a batch on the same device.")
    with st.container(border=True):
        name, label, seed, ready = controls("gen")
        count = st.slider("Images", 1, 8, 1 if name == "Diffusion" else 4, key="count"+name)
        run = st.button("Generate images", type="primary", disabled=not ready)
    s = st.session_state
    key = (name, label, count, seed, s.device)
    if run:
        with st.spinner("Generating images…"):
            model = load(name, s)
            bar = st.progress(0.0) if name == "Diffusion" else None
            images, elapsed = generate(name, model, label, count, seed, bar.progress if bar else None)
            if bar:
                bar.empty()
            s.batch = key, images, elapsed
    if ready and "batch" in s and s.batch[0] == key:
        _, images, elapsed = s.batch
        st.subheader(f"{name} · {CLASSES[label].replace('_', ' ')}")
        st.caption(f"{elapsed:.3f} s per batch · {s.device.upper()} · Seed {seed} · Synthetic")
        gallery([gray(x) for x in images], [f"Sample {i+1}" for i in range(count)], f"{name}_{label}_{seed}")
