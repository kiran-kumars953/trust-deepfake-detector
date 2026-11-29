"""TRUST demo: upload a video, get a FAKE/REAL verdict with per-frame scores.

    streamlit run app/streamlit_app.py -- --model checkpoints/best.pt
"""
import argparse
import sys
import tempfile
from pathlib import Path

import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trust.faces import use_detector  # noqa: E402
from trust.inference import predict_video  # noqa: E402
from trust.model import load_checkpoint  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/best.pt")
    return ap.parse_args(sys.argv[1:])


@st.cache_resource
def get_model(path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, extra = load_checkpoint(path, device)
    use_detector((extra or {}).get("detector", "haar"))
    return model, extra, device


args = parse_args()
st.set_page_config(page_title="TRUST deepfake detector", page_icon="🛡️", layout="centered")
st.title("TRUST")
st.caption("Deepfake video detection with a LayerNorm-tuned CLIP ViT-B/16")

if not Path(args.model).exists():
    st.error(f"Checkpoint not found: {args.model}. Train one with `python -m trust.train` first.")
    st.stop()

model, extra, device = get_model(args.model)
default_thr = float(extra.get("threshold", 0.5)) if isinstance(extra, dict) else 0.5

with st.sidebar:
    frames = st.slider("Frames sampled", 8, 64, 32, step=8)
    threshold = st.slider("Decision threshold", 0.05, 0.95, default_thr, step=0.01)
    aggregation = st.selectbox("Frame aggregation", ["mean", "median", "top25"])

upload = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv", "webm"])
if upload:
    st.video(upload)
    with tempfile.NamedTemporaryFile(suffix=Path(upload.name).suffix, delete=False) as tmp:
        tmp.write(upload.getbuffer())
    with st.spinner("Detecting faces and scoring frames..."):
        result = predict_video(model, tmp.name, frames=frames, threshold=threshold,
                               aggregation=aggregation, device=device)
    Path(tmp.name).unlink(missing_ok=True)

    if result.label == "NO_FACE":
        st.warning("No face was found in the sampled frames.")
    else:
        colour = "red" if result.label == "FAKE" else "green"
        st.markdown(f"## :{colour}[{result.label}]")
        c1, c2 = st.columns(2)
        c1.metric("Fake probability", f"{result.score:.1%}")
        c2.metric("Frames with a face", result.frames_used)
        st.line_chart({"P(fake) per frame": result.frame_scores})
