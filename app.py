import streamlit as st
import torch
from dotenv import load_dotenv
from utils.model_loader import FILES, ROOT, locate
from views import home, generate, explainability, comparison, assistant

load_dotenv(ROOT / ".env", override=False)

st.set_page_config(page_title="X-ray Studio", page_icon="🩻", layout="wide")
st.markdown("<style>" + (ROOT / "assets/style.css").read_text() + "</style>", unsafe_allow_html=True)
pages = {"Overview": home, "Generate": generate, "Explainability": explainability, "Compare": comparison, "Assistant": assistant}
session = st.session_state
with st.sidebar:
    st.markdown('<div class="brand">X-ray <span>Studio</span></div>', unsafe_allow_html=True)
    page = st.radio("Workspace", list(pages), label_visibility="collapsed")
    st.divider()
    gpu = torch.cuda.is_available()
    device = st.selectbox("Compute device", ["cuda", "cpu"] if gpu else ["cpu"],
                          format_func=lambda d: torch.cuda.get_device_name(0) if d == "cuda" else "CPU")
    if session.get("device") != device:
        session.pop("active_model", None)
        session.pop("active_key", None)
    session.device = device
    found = {n: locate(n) for n in FILES}
    st.caption(f"{sum(bool(p) for p in found.values())} of 7 checkpoint files found")
    with st.expander("Checkpoint files"):
        for name, path in found.items():
            st.write(f"**{name}** · {path.name if path else 'Missing'}")
        st.caption("Weights are validated when loaded.")
        st.button("Refresh files")
    session.trusted = st.checkbox("Allow trusted .pkl files", help="Pickle can run code. Enable only for files you trust.")
    st.caption("Academic project · Synthetic images only. Do not use for diagnosis.")
try:
    pages[page].show()
except torch.cuda.OutOfMemoryError:
    session.pop("active_model", None)
    session.pop("active_key", None)
    st.error("GPU memory is full. Select CPU or reduce the batch size.")
except Exception as exc:
    st.error(f"{type(exc).__name__} · {exc}")
    st.caption("Check the weight filename, architecture and configuration in README.md.")
