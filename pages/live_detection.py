import cv2
import streamlit as st
from src.ui import controls, engine, persist_rows, report
from src.tracker import Tracker


def stop():
    camera = st.session_state.pop("camera", None)
    if camera is not None:
        camera.release()


def show():
    st.title("Live detection")
    st.caption("Uses the webcam connected to the computer running Streamlit.")
    model, device, det, ocr, store = controls()
    index = st.number_input("Camera index", 0, 12, 0)
    active = "camera" in st.session_state
    start, end = st.columns(2)
    if start.button("Start camera", type="primary", disabled=active):
        engine(model, device)
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            raise ValueError("Cannot open this camera. Check the index and Windows camera permissions.")
        st.session_state.update(camera=cap, tracks=Tracker(), live_rows=[])
        st.rerun()
    if end.button("Stop camera", disabled=not active):
        stop()
        st.rerun()
    if active:
        @st.fragment(run_every=.1)
        def tick():
            cap = st.session_state.get("camera")
            if cap is None:
                return
            try:
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("Camera disconnected.")
                annotated, rows, _, ms = engine(model, device).process(frame, det, ocr, st.session_state.tracks)
                persist_rows(store, rows, "camera")
                st.session_state.live_rows.extend(rows)
                st.image(annotated, channels="BGR")
                st.caption(f"{1000/max(ms,.001):.1f} inference FPS · {len(st.session_state.live_rows)} unique reads")
                st.dataframe(st.session_state.live_rows[-10:], hide_index=True)
            except Exception as exc:
                stop()
                st.error(str(exc))
        tick()
    elif "live_rows" in st.session_state:
        report(st.session_state.live_rows)

