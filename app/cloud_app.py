"""Streamlit app that runs the models itself. The live site points to this file."""

import streamlit as st
from inference import MAX_CHARS, load_detector
from ui import show_page

st.set_page_config(page_title="Read Between the Lines", layout="wide")


@st.cache_resource(show_spinner="Loading the models...")
def get_detector():
    return load_detector()


detector = get_detector()
show_page(detector.predict_all, detector.explain, MAX_CHARS)
