import altair as alt
import pandas as pd
import streamlit as st
from utils.model_loader import ROOT, CLASSES, FILES, locate, load, generate
from utils.visualization import gray


def show():
    st.title("Model comparison")
    scores, live = st.tabs(["Notebook metrics", "Side by side"])
    with scores:
        path = ROOT / "data/metrics.csv"
        df = pd.read_csv(path)
        st.caption("Earlier notebook run · Blank values mean no recorded score. Local checkpoints may differ.")
        measure = st.radio("Metric", list(df.columns[1:]), horizontal=True)
        data = df.dropna(subset=[measure])
        chart = alt.Chart(data).mark_bar(color="#0b8076", cornerRadiusEnd=5, size=28).encode(
            y=alt.Y("Model:N", title=None, sort=None), x=alt.X(measure+":Q", title=measure),
            tooltip=["Model", alt.Tooltip(measure+":Q", format=".6f")])
        st.altair_chart(chart.properties(height=max(150, len(data)*48)), width="stretch")
        st.caption("Lower FID and KID mean indicate closer feature distributions. KID Std measures spread. Greater diversity indicates more variation within a class.")
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("Save results CSV", path.read_bytes(), "metrics.csv", "text/csv")
    with live:
        options = [n for n in FILES if locate(n)]
        if len(options) < 2:
            st.info("Add at least two checkpoints to weights/ to compare generated images.")
            return
        names = st.multiselect("Models", options, default=options[:2])
        diff = "Diffusion" in names
        choice = st.selectbox("Class for conditional models", ["Normal"] if diff else CLASSES, disabled=diff)
        if diff:
            st.caption("Diffusion is unconditional and trained on Normal only. Conditional models will use Normal.")
        seed = st.number_input("Comparison seed", 0, 2147483647, 42)
        s = st.session_state
        key = (tuple(names), choice, seed, s.device)
        if st.button("Compare samples", type="primary", disabled=len(names)<2):
            rows = []
            for name in names:
                with st.spinner("Sampling "+name):
                    images, seconds = generate(name, load(name, s), CLASSES.index(choice), 1, seed)
                    rows.append((name, gray(images[0]), seconds))
            s.compared = key, rows
        if "compared" in s and s.compared[0] == key:
            for i, (name, pic, seconds) in enumerate(s.compared[1]):
                if i % 3 == 0:
                    columns = st.columns(min(len(names), 3))
                columns[i%3].image(pic.resize((320, 320)), caption=f"{name} · {seconds:.3f} s", width="stretch")
            st.caption("One image per model. Times include sampling and transfer to CPU, excluding weight loading. First-run overhead can affect results.")
