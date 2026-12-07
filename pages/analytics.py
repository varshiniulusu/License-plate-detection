import pandas as pd
import plotly.express as px
import streamlit as st
from config import DB
from src.database import history


def show():
    st.title("Detection analytics")
    data = pd.DataFrame(history(DB))
    if data.empty:
        st.info("Saved detections will appear here. Turn on storage during a detection session to collect results.")
        return
    cards = st.columns(3)
    cards[0].metric("Saved detections",len(data))
    cards[1].metric("Unique registrations",data.number.replace("",pd.NA).nunique())
    cards[2].metric("Mean frame time",f"{data.frame_ms.mean():.0f} ms")
    a,b = st.columns(2)
    a.metric("Mean detector confidence",f"{data.detection.mean():.1%}")
    b.metric("Mean OCR confidence",f"{data.ocr.mean():.1%}")
    dates = data.timestamp.str[:10].value_counts().sort_index().rename_axis("Date").reset_index(name="Detections")
    st.plotly_chart(px.bar(dates,x="Date",y="Detections",title="Detections by date"))
    st.plotly_chart(px.histogram(data,x="detection",nbins=20,range_x=[0,1],title="Detection confidence"))

