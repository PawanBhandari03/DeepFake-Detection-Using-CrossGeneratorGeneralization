"""Standalone launcher for the Video tab (works without PyTorch, in demo mode):

    streamlit run prototype/video_app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
st.set_page_config(page_title="Video check", page_icon="🎬", layout="wide")

from video_ui import page_video  # noqa: E402

page_video()
