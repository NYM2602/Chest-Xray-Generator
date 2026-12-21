import streamlit as st
from utils.model_loader import ROOT, locate
from utils.visualization import METHODS


def show():
    st.markdown("""<section class="hero"><div class="eyebrow">AI442 &nbsp; / &nbsp; GENERATIVE MODELS</div>
    <h1>Synthetic chest X-rays</h1><p>Explore how seven models generate images, trace what changes their output, and compare the results.</p></section>""", unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric("Dataset images", "21,165")
    b.metric("Classes", "4")
    c.metric("Grayscale resolution", "64 × 64")
    st.caption("COVID-19 Radiography Database  ·  COVID, Lung Opacity, Normal and Viral Pneumonia")
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.subheader("Notebook gallery")
        choice = st.radio("Archived samples", ["ACGAN", "cGAN", "CVAE"], horizontal=True, label_visibility="collapsed")
        st.image(str(ROOT / "assets/images" / (choice.lower()+".png")), width="stretch")
        st.caption("Saved outputs from the team's earlier run. These samples are independent of local weights.")
    with right:
        st.subheader("Model guide")
        notes = ["Generates images from noise and a class label.", "Uses an auxiliary classifier during training.",
                 "Encodes images back into latent vectors.", "Decodes samples from a learned latent distribution.",
                 "Predicts binary pixels using previous pixels.", "Models pixel dependencies with a hidden layer.",
                 "Removes noise iteratively. Trained on Normal images only."]
        with st.container(border=True):
            for name, note in zip(METHODS, notes):
                st.markdown(f"**{name}** · {METHODS[name]}")
                st.caption(note)
    with st.expander("Project team · Faculty of Computers and Artificial Intelligence"):
        st.write("Shahd Mostafa Farouk · Bassant Salem Tohami · Malak Mohamed Rafaat · Noura Yasser Mohamed")
