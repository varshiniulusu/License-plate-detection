import pandas as pd
import streamlit as st
from config import DB
from src.database import delete, history


def show():
    st.title("Detection history")
    data = pd.DataFrame(history(DB))
    if data.empty:
        st.info("No saved records.")
        return
    query = st.text_input("Search registration or raw OCR text")
    conf = st.slider("Minimum detection confidence",0.,1.,0.)
    dates = pd.to_datetime(data.timestamp.str[:10]).dt.date
    period = st.date_input("Date range", (dates.min(),dates.max()))
    mask = data.number.str.contains(query,case=False,regex=False) | data.raw.str.contains(query,case=False,regex=False)
    if len(period)==2:
        mask &= dates.between(*period)
    selected = data[mask & (data.detection>=conf)]
    st.dataframe(selected,hide_index=True)
    st.download_button("Export filtered CSV",selected.to_csv(index=False).encode("utf-8-sig"),"history.csv","text/csv")
    record = st.selectbox("Record ID",selected.id.tolist())
    if st.button("Delete selected record",disabled=record is None):
        delete(DB,int(record))
        st.rerun()
    confirm = st.checkbox("Confirm deletion of all saved records")
    if st.button("Clear history",disabled=not confirm):
        delete(DB)
        st.rerun()

