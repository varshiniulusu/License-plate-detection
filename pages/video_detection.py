from hashlib import sha256
from pathlib import Path
import streamlit as st
from src.media import preview_frame, process_video
from src.ui import controls, engine, persist_rows, report


def show():
    st.title("Video detection")
    model, device, det, ocr, store = controls()
    upload = st.file_uploader("Upload a recorded clip", type=["mp4","avi","mov"])
    if not upload:
        return
    data = upload.getvalue()
    if upload.name.lower().endswith(".mp4"):
        st.video(data)
    else:
        st.image(preview_frame(data, Path(upload.name).suffix), channels="BGR", caption="First frame")
    key = sha256(data).hexdigest(), model, device, det, ocr
    if st.button("Process video", type="primary"):
        progress = st.progress(0)
        def update(n, total):
            progress.progress(min(n/max(total,1), 1.), text=f"Processing frame {n}")
        video, rows = process_video(data, Path(upload.name).suffix, engine(model,device), det, ocr, update)
        persist_rows(store, rows, "video")
        st.session_state.video_result = key, video, rows
        progress.empty()
    result = st.session_state.get("video_result")
    if result and result[0] == key:
        st.video(result[1])
        st.download_button("Download annotated MP4", result[1], "annotated.mp4", "video/mp4")
        report(result[2])

