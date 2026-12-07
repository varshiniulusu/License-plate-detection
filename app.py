import streamlit as st
from pages import analytics, history, image_detection, live_detection, video_detection

st.set_page_config(page_title="Plate Studio · ANPR", page_icon="🚘", layout="wide")
st.sidebar.title("Plate Studio")
views = {"Overview": None, "Image detection": image_detection.show, "Video detection": video_detection.show,
         "Live detection": live_detection.show, "Analytics": analytics.show, "History": history.show}
page = st.sidebar.radio("Workspace", views.keys())
if page != "Live detection":
    live_detection.stop()
if page == "Overview":
    st.title("License plate detection")
    st.write("Detect vehicles, locate their plates and read Indian registration numbers from images, clips or a local camera.")
    for col, title, detail in zip(st.columns(3), ["Image", "Video", "Live camera"],
            ["Inspect boxes, cropped plates and OCR confidence.",
             "Follow vehicles through a clip and export an annotated MP4.",
             "Read plates from a connected webcam and monitor inference speed."]):
        with col.container(border=True):
            st.subheader(title)
            st.write(detail)
    st.subheader("How recognition works")
    st.graphviz_chart("""digraph { rankdir=LR; node [shape=box style=rounded];
        Frame -> Vehicles; Frame -> Plates; Vehicles -> Association; Plates -> Association;
        Association -> Crop -> OCR -> Validation -> Results; Results -> SQLite [label="opt-in"]; }""")
    st.caption("Start with Image detection in the sidebar to try a sample or upload a photograph.")
else:
    try:
        views[page]()
    except Exception as exc:
        st.error(f"Could not complete this operation. {exc}")

