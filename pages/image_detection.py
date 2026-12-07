from hashlib import sha256
import streamlit as st
from config import ROOT
from src.ui import controls, decode, engine, persist_rows, report


def show():
    st.title("Image detection")
    model, device, det, ocr, store = controls()
    upload = st.file_uploader("Upload a vehicle image", type=["jpg","jpeg","png"])
    if upload:
        data = upload.getvalue()
    else:
        samples = sorted((ROOT/"samples").glob("*.png"), key=lambda p: (p.stem != "clear", p.name))
        sample = st.selectbox("Or try a sample image", samples,
                              format_func=lambda p: p.stem.replace("_"," ").title())
        if sample is None:
            return
        data = sample.read_bytes()
    frame = decode(data)
    key = sha256(data).hexdigest(), model, device, det, ocr
    if st.button("Detect plates", type="primary"):
        with st.spinner("Detecting and reading plates…"):
            result = engine(model, device).process(frame, det, ocr)
            persist_rows(store, result[1], "image")
            st.session_state.image_result = key, result
    left, right = st.columns(2)
    left.image(frame, channels="BGR", caption="Original image")
    cached = st.session_state.get("image_result")
    if cached and cached[0] == key:
        annotated, rows, crops, ms = cached[1]
        right.image(annotated, channels="BGR", caption="Detected vehicles and plates")
        st.caption(f"{len(rows)} plate regions · {ms:.0f} ms processing time")
        for crop, row in zip(crops, rows):
            st.image(crop, channels="BGR", width=220, caption=row["number"] or "Unreadable")
        report(rows)

