import io
import zipfile
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from .model_loader import CLASSES, FILES, locate

METHODS = {
    "cGAN": "Latent interpolation", "ACGAN": "Latent interpolation",
    "BiGAN": "Reconstruction error", "CVAE": "Latent occlusion sensitivity",
    "FVSBN": "Pixel dependencies", "CNADE": "Integrated gradients",
    "Diffusion": "Denoising occlusion sensitivity"
}


def controls(key):
    available = [n for n in FILES if locate(n)]
    a, b, c = st.columns([1.2, 1.2, 1])
    name = a.selectbox("Model", list(FILES), index=list(FILES).index(available[0]) if available else 0, key=key+"model")
    diff = name == "Diffusion"
    label = b.selectbox("Training subset" if diff else "Class", ["Normal"] if diff else CLASSES,
                        format_func=lambda v: v.replace("_", " "), disabled=diff, key=key+str(diff))
    seed = c.number_input("Seed", 0, 2147483647, 42, key=key+"seed", disabled=key=="xai" and name not in ("cGAN", "ACGAN", "Diffusion"))
    if diff:
        st.caption("Unconditional sampling • Trained only on Normal images. Full generation may be slow on CPU.")
    path = locate(name)
    ready = bool(path and (path.suffix != ".pkl" or st.session_state.trusted))
    if not path:
        st.info("Add one of these files to weights/ and refresh  ·  " + "  /  ".join(FILES[name]))
    elif not ready:
        st.warning("Enable trusted Pickle files in the sidebar if you trust the checkpoint source.")
    return name, CLASSES.index(label), seed, ready


def gray(tensor):
    return Image.fromarray((tensor.detach().squeeze().cpu().numpy().clip(0, 1) * 255).round().astype('uint8'))


def overlay(image, heat, signed=False, target=None):
    base = np.array(gray(image).convert("RGB"), dtype=float)
    h = heat.detach().cpu().numpy().squeeze()
    h = h / max(abs(h).max(), 1e-10)
    color = np.where((h >= 0)[..., None], [255, 91, 48], [32, 148, 255]) if signed else [255, 104, 24]
    alpha = np.abs(h[..., None]) ** 0.65 * .95
    pic = Image.fromarray((base * (1-alpha) + alpha * color).astype('uint8')).resize((320, 320), Image.Resampling.NEAREST)
    if target is not None:
        y, x = divmod(target, 64)
        ImageDraw.Draw(pic).ellipse((x*5-4, y*5-4, x*5+8, y*5+8), outline="#41ff99", width=2)
    return pic


def gallery(pictures, captions, prefix, columns=4):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        for i, (pic, caption) in enumerate(zip(pictures, captions)):
            if i % columns == 0:
                cols = st.columns(min(columns, len(pictures)))
            raw = io.BytesIO()
            pic.save(raw, format="PNG")
            filename = f"{prefix}_{i+1}.png"
            bundle.writestr(filename, raw.getvalue())
            with cols[i % columns]:
                st.image(pic.resize((320, 320)), caption=caption, width="stretch")
                st.download_button("Save PNG", raw.getvalue(), filename, "image/png", key=filename)
    if len(pictures) > 1:
        st.download_button("Download all as ZIP", archive.getvalue(), prefix+".zip", "application/zip")
