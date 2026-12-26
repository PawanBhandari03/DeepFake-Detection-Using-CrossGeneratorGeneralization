"""Video tab for the Streamlit app (Phase 2).

app.py adds it with:   from video_ui import page_video     (see the guarded import there)
Standalone (no PyTorch needed, demo mode):   streamlit run prototype/video_app.py

Two modes:
  Real  : video_detector.analyze_video  (face crops -> CLIP -> head -> Trust Score)
  Demo  : video_detector.demo_result    (real frame sampling + face detection, RANDOM scores) - clearly labelled.
Demo mode is the default when PyTorch / the model cannot be loaded, so the tab always works.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from video_detector import SUSPICIOUS, VideoResult, analyze_video, demo_result, suspicious_spans  # noqa: E402
from video_models import BASELINE_KEY, choices, list_video_models, latest_key  # noqa: E402

HERE = Path(__file__).parent
SAMPLES = HERE / "test_videos" / "demo"
TYPES = ["mp4", "mov", "avi", "mkv", "webm"]
MAX_MB = 200


@st.cache_resource(show_spinner=False)
def model_available() -> tuple[bool, str]:
    """Can the real model run here? (PyTorch + CLIP). Never raises."""
    try:
        import torch  # noqa: F401
        import open_clip  # noqa: F401
        return True, ""
    except Exception as e:  # ImportError, or OSError when a policy blocks torch's DLLs
        return False, f"{type(e).__name__}: {str(e)[:120]}"


def score_card(r: VideoResult) -> None:
    st.markdown(
        f"""<div style="border-left:8px solid {r.verdict_colour};background:#F7F8FC;padding:14px 20px;border-radius:6px">
<div style="font-size:14px;color:#555">Video Trust Score</div>
<div style="font-size:48px;font-weight:700;color:{r.verdict_colour};line-height:1.1">{r.video_score}<span style="font-size:20px;color:#777"> / 100</span></div>
<div style="font-size:20px;font-weight:600;color:{r.verdict_colour}">{r.verdict}</div></div>""",
        unsafe_allow_html=True)


def timeline_figure(r: VideoResult):
    t, p = np.array(r.times), np.array(r.frame_p_fake)
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for a, b in suspicious_spans(list(t), list(p)):
        ax.axvspan(a - 0.25, b + 0.25, color="#D84343", alpha=0.15, lw=0)
    ax.plot(t, p, color="#3949AB", lw=2, marker="o", ms=3)
    ax.axhline(SUSPICIOUS, color="#999", ls="--", lw=1)
    ax.set_ylim(0, 1); ax.set_xlim(t.min() - 0.5, t.max() + 0.5)
    ax.set_xlabel("time in video (seconds)"); ax.set_ylabel("fake probability")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def show_result(r: VideoResult, demo: bool) -> None:
    if demo:
        st.warning("**Demo mode** – frame sampling and face detection are real, but the scores are random "
                   "numbers. This is not a detection result.")
    c1, c2 = st.columns([1, 2])
    with c1:
        score_card(r)
        st.metric("Frames analysed", f"{r.n_scored} of {r.n_sampled}")
        st.caption(f"Analysed: {'faces' if r.mode == 'faces' else 'whole frames (no face found)'} · head: {r.head}")
    with c2:
        st.subheader("Timeline")
        st.pyplot(timeline_figure(r), clear_figure=True)
        st.caption("Blue line = fake probability of each analysed moment; red bands = suspicious stretches.")

    st.subheader("Most suspicious moments")
    cols = st.columns(max(len(r.top_frames), 1))
    for col, (t, face, heat) in zip(cols, r.top_frames):
        with col:
            st.image(heat, caption=f"{t:.1f}s – heatmap (red = looks fake)", width="stretch")
            st.image(face, caption="face crop", width=110)

    st.subheader("Why this score")
    for line in r.notes:
        st.markdown(f"- {line}")
    with st.expander("Frame scores"):
        st.dataframe({"time (s)": [round(t, 2) for t in r.times], "fake probability": r.frame_p_fake},
                     hide_index=True, width="stretch")


def model_picker(demo: bool) -> str:
    """Sidebar choice of video model. Every trained version stays selectable; newest is the default."""
    opts = choices()
    keys = list(opts)
    key = st.sidebar.selectbox("Video model", keys, index=keys.index(latest_key()), format_func=opts.get,
                               disabled=demo, help="Each training run adds a new version; older ones stay available.")
    info = {m.key: m for m in list_video_models()}.get(key)
    if info:
        st.sidebar.caption(f"Trained on: {info.trained_on}")
        if info.meta.get("parent"):
            st.sidebar.caption(f"Update of: {info.meta['parent']}")
        if info.description:
            st.sidebar.caption(info.description)
    elif key == BASELINE_KEY:
        st.sidebar.caption("The image model from Phase 1 applied to face crops; never trained on video.")
    if demo:
        st.sidebar.caption("Model choice is ignored in demo mode.")
    return key


def page_video() -> None:
    st.title("🎬 Check a video")
    st.write("Upload a video of a person. We find the face in a few moments per second, score each one, "
             "and combine them into one Trust Score with a timeline.")
    ok, why = model_available()
    demo = st.sidebar.toggle("Demo mode (random scores, no AI model)", value=not ok,
                             help="Use when PyTorch/CLIP is not available. Scores are NOT real.")
    if not ok:
        st.sidebar.caption(f"AI model not available here ({why}); demo mode is on.")
    elif demo:
        st.sidebar.caption("Demo mode is ON: results are random.")

    head_key = model_picker(demo)
    up = st.file_uploader("Video file", type=TYPES, help=f"Up to {MAX_MB} MB. 10–60 seconds works best.")
    samples = sorted(SAMPLES.glob("*.mp4")) if SAMPLES.exists() else []
    pick = None
    if samples:
        with st.expander("…or try a sample clip"):
            name = st.selectbox("Sample", [p.name for p in samples])
            if st.button("Analyse this sample"):
                pick = SAMPLES / name
    if up is not None and up.size > MAX_MB * 1024 * 1024:
        st.error(f"File is larger than {MAX_MB} MB.")
        up = None

    run = up is not None and st.button("Analyse video", type="primary")
    path = None
    if run:
        suffix = Path(up.name).suffix or ".mp4"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(up.getbuffer()); tmp.close()
        path = tmp.name
    elif pick is not None:
        path = str(pick)

    if path:
        bar = st.progress(0.0, text="Starting...")
        try:
            fn = demo_result if demo else analyze_video
            kw = {} if demo else {"head_key": head_key}
            res = fn(path, progress=lambda f, t: bar.progress(min(f, 1.0), text=t), **kw)
            st.session_state["video_result"] = (res, demo)
        except Exception as e:
            st.session_state.pop("video_result", None)
            st.error(f"Could not analyse this video: {e}")
        finally:
            bar.empty()
            if run:
                Path(path).unlink(missing_ok=True)

    if "video_result" in st.session_state:
        show_result(*st.session_state["video_result"])
