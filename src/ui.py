from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from config import DB, MODELS
from models.fetch import fetch
from src.database import save
from src.detector import Detector


def controls():
    with st.sidebar:
        paths = sorted(p for p in MODELS.glob("*.pt") if p.name not in {"reference.pt", "yolov8n.pt"})
        model = st.selectbox("Plate detector", ["Reference YOLOv8n", *[p.name for p in paths]])
        device = st.selectbox("Compute device", ["cpu", "cuda"])
        det = st.slider("Minimum detection confidence", .05, .95, .25, .05)
        ocr = st.slider("Minimum OCR confidence", .0, 1., .45, .05)
        persist = st.toggle("Save authorized results to history", value=False)
        st.caption("Use media you have permission to process.")
    return model, device, det, ocr, persist


def engine(model, device):
    key = model, device
    if st.session_state.get("engine_key") != key:
        weights = fetch() if model == "Reference YOLOv8n" else MODELS / model
        with st.spinner("Loading detectors and OCR…"):
            instance = Detector(weights, device)
        st.session_state.engine = instance
        st.session_state.engine_key = key
    return st.session_state.engine


def report(rows):
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.download_button("Download detection report", df.to_csv(index=False).encode("utf-8-sig"),
                           "detections.csv", "text/csv")
    else:
        st.info("No detections met the reporting criteria.")


def persist_rows(enabled, rows, source):
    if enabled and rows:
        save(DB, rows, source)


def decode(data):
    if not data:
        raise ValueError("The image is empty.")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("OpenCV could not read this image. Choose a JPEG or PNG file.")
    return frame

