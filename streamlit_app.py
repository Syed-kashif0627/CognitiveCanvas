"""Streamlit UI for CognitiveCanvas.

This dashboard presents the generated EEG-to-image results across:
- Retrieval baseline
- Hybrid generation
- Diffusion-only generation
- Evaluation metrics (FID + CLIP similarity)

Run with:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs"
GEN_ROOT = OUTPUT_ROOT / "generated_images_improved"
RETROUT = GEN_ROOT / "retrieval"
HYBROOT = GEN_ROOT / "hybrid"
EVAL_PATH = OUTPUT_ROOT / "evaluation" / "generation_metrics.json"
RET_METRICS_PATH = RETROUT / "retrieval_metrics.json"
RET_SUMMARY_PATH = RETROUT / "presentation_pack_summary.json"
HYB_SUMMARY_PATH = HYBROOT / "presentation_pack_summary.json"
DIFF_SUMMARY_PATH = GEN_ROOT / "presentation_pack_summary.json"

SAMPLE_RE = re.compile(r"sample_(\d+)")


st.set_page_config(
    page_title="CognitiveCanvas",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(14,116,144,0.14), transparent 28%),
                radial-gradient(circle at top right, rgba(249,115,22,0.10), transparent 24%),
                linear-gradient(180deg, #fbfdff 0%, #f4f8fb 100%);
        }
        .hero {
            padding: 1.4rem 1.6rem;
            border-radius: 24px;
            background: linear-gradient(135deg, rgba(4,120,87,0.96), rgba(15,118,110,0.92) 55%, rgba(14,165,233,0.90));
            color: white;
            box-shadow: 0 14px 40px rgba(15, 23, 42, 0.20);
            border: 1px solid rgba(255,255,255,0.10);
        }
        .hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 2.15rem;
            line-height: 1.05;
        }
        .hero p {
            margin: 0;
            font-size: 1rem;
            opacity: 0.92;
        }
        .section-card {
            background: rgba(255,255,255,0.92);
            border: 1px solid rgba(148,163,184,0.20);
            border-radius: 20px;
            padding: 1rem 1.1rem;
            box-shadow: 0 8px 22px rgba(15,23,42,0.06);
        }
        .small-label {
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.72rem;
            font-weight: 700;
            color: #0f766e;
            margin-bottom: 0.25rem;
        }
        .muted {
            color: #475569;
        }
        .metric-note {
            font-size: 0.90rem;
            color: #475569;
            margin-top: 0.35rem;
        }
        .sidebar-block {
            padding: 0.85rem 0.9rem;
            border-radius: 16px;
            background: linear-gradient(180deg, rgba(255,255,255,0.85), rgba(240,249,255,0.85));
            border: 1px solid rgba(148,163,184,0.18);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_json(path: str | Path) -> Dict:
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def list_sample_ids(folder: str | Path, suffix: str) -> List[int]:
    folder = Path(folder)
    ids: List[int] = []
    for path in folder.glob(f"sample_*_{suffix}.png"):
        match = SAMPLE_RE.search(path.name)
        if match:
            ids.append(int(match.group(1)))
    return sorted(set(ids))


@st.cache_data(show_spinner=False)
def has_file(path: str | Path) -> bool:
    return Path(path).exists()


@st.cache_data(show_spinner=False)
def image_path(path: str | Path) -> Optional[str]:
    path = Path(path)
    return str(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def load_eval_df() -> pd.DataFrame:
    data = load_json(EVAL_PATH)
    rows = []
    metrics = data.get("metrics", {})
    for folder, item in metrics.items():
        label = Path(folder).name.replace("_", " ").title()
        rows.append(
            {
                "Method": label,
                "Folder": folder,
                "Pairs": item.get("num_pairs"),
                "FID": item.get("fid"),
                "CLIP Similarity": item.get("clip_similarity"),
                "Note": item.get("note", ""),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Method")
    return df


@st.cache_data(show_spinner=False)
def get_retrieval_metrics() -> Dict:
    return load_json(RET_METRICS_PATH)


@st.cache_data(show_spinner=False)
def get_summary(path: str | Path) -> Dict:
    return load_json(path)


@st.cache_data(show_spinner=False)
def get_method_files(mode: str) -> Dict[str, Path]:
    if mode == "retrieval":
        return {
            "presentation": RETROUT / "presentation_pack.png",
            "grid": RETROUT / "retrieval_grid.png",
            "summary": RET_SUMMARY_PATH,
            "metrics": RET_METRICS_PATH,
        }
    if mode == "hybrid":
        return {
            "presentation": HYBROOT / "presentation_pack.png",
            "grid": HYBROOT / "hybrid_grid.png",
            "summary": HYB_SUMMARY_PATH,
            "folder": HYBROOT,
        }
    return {
        "presentation": GEN_ROOT / "presentation_pack.png",
        "grid": GEN_ROOT / "comparison_improved.png",
        "summary": DIFF_SUMMARY_PATH,
        "folder": GEN_ROOT,
    }


def show_metric_cards(items: List[Tuple[str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        with col:
            st.markdown(
                f"""
                <div class="section-card">
                    <div class="small-label">{label}</div>
                    <div style="font-size:1.65rem;font-weight:800;color:#0f172a;">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_image(path: Optional[Path], caption: str, use_container_width: bool = True) -> None:
    if path is None or not path.exists():
        st.warning(f"Missing file: {caption}")
        return
    st.image(str(path), caption=caption, use_container_width=use_container_width)


def render_dual_images(left: Tuple[str, Path], right: Tuple[str, Path]) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.image(str(left[1]), caption=left[0], use_container_width=True)
    with c2:
        st.image(str(right[1]), caption=right[0], use_container_width=True)


def render_triplet(paths: List[Tuple[str, Path]]) -> None:
    cols = st.columns(len(paths))
    for col, (caption, path) in zip(cols, paths):
        with col:
            st.image(str(path), caption=caption, use_container_width=True)


def pick_sample_id(mode: str) -> Optional[int]:
    if mode == "hybrid":
        ids = list_sample_ids(HYBROOT, "original")
    else:
        ids = list_sample_ids(GEN_ROOT, "original")
    if not ids:
        return None
    return st.sidebar.selectbox("Sample index", ids, index=0)


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🧠 CognitiveCanvas</h1>
        <p>
            EEG-to-image reconstruction dashboard for the MindBigData 2022 ImageNet task.
            Explore retrieval, hybrid generation, diffusion-only outputs, and evaluation metrics in one place.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div class='sidebar-block'>", unsafe_allow_html=True)
    st.title("CognitiveCanvas")
    st.caption("Streamlit demo for generated EEG-to-image results")
    page = st.radio(
        "View",
        ["Overview", "Retrieval Baseline", "Hybrid Results", "Diffusion Results", "Evaluation"],
    )
    st.markdown("---")
    st.subheader("Quick Links")
    st.markdown(
        "- [Retrieval pack](#retrieval-baseline)\n"
        "- [Hybrid results](#hybrid-results)\n"
        "- [Diffusion results](#diffusion-results)\n"
        "- [Evaluation](#evaluation)",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Overview
# -----------------------------------------------------------------------------
if page == "Overview":
    eval_json = load_json(EVAL_PATH)
    metrics = eval_json.get("metrics", {})

    st.subheader("Project Summary")
    st.write(
        "The UI highlights the generated images from the project pipeline and the evaluation outputs "
        "used in the final report. Retrieval is the strongest baseline, hybrid is the best-looking generated result, "
        "and diffusion-only remains limited by EEG quality."
    )

    show_metric_cards(
        [
            ("Retrieval FID", f"{metrics.get(str(RETROUT), {}).get('fid', 0):.2f}" if metrics else "N/A"),
            ("Hybrid FID", f"{metrics.get(str(HYBROOT), {}).get('fid', 0):.2f}" if metrics else "N/A"),
            ("Diffusion FID", f"{metrics.get(str(GEN_ROOT), {}).get('fid', 0):.2f}" if metrics else "N/A"),
            ("Best Retrieval CLIP", f"{metrics.get(str(RETROUT), {}).get('clip_similarity', 0):.3f}" if metrics else "N/A"),
        ]
    )

    st.markdown("### Pipeline")
    st.code(
        "EEG (5 × 384) → EEG Encoder → CLIP-aligned embedding → Retrieval / Hybrid / Diffusion → Output image",
        language="text",
    )

    left, right = st.columns(2)
    with left:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("**Current artifact folders**")
        st.write(
            f"- Retrieval: `{RETROUT}`\n"
            f"- Hybrid: `{HYBROOT}`\n"
            f"- Diffusion: `{GEN_ROOT}`\n"
            f"- Evaluation: `{OUTPUT_ROOT / 'evaluation'}`"
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("**Recommended PPT order**")
        st.write(
            "1. Retrieval baseline\n"
            "2. Hybrid output\n"
            "3. Diffusion-only failure case\n"
            "4. Evaluation metrics"
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Preview")
    render_dual_images(
        ("Retrieval presentation pack", RETROUT / "presentation_pack.png"),
        ("Hybrid presentation pack", HYBROOT / "presentation_pack.png"),
    )


# -----------------------------------------------------------------------------
# Retrieval
# -----------------------------------------------------------------------------
elif page == "Retrieval Baseline":
    st.subheader("Retrieval Baseline")
    st.write(
        "This view shows the cleanest correlated outputs. It is the strongest qualitative baseline for the project."
    )

    metrics = get_retrieval_metrics()
    summary = get_summary(RET_SUMMARY_PATH)

    show_metric_cards(
        [
            ("Top-1", f"{metrics.get('top1', 0) * 100:.2f}%" if metrics else "N/A"),
            ("Top-5", f"{metrics.get('top5', 0) * 100:.2f}%" if metrics else "N/A"),
            ("Top-10", f"{metrics.get('top10', 0) * 100:.2f}%" if metrics else "N/A"),
            ("Retrieval FID", f"{load_json(EVAL_PATH).get('metrics', {}).get(str(RETROUT), {}).get('fid', 0):.2f}"),
        ]
    )

    st.markdown("### Composite Figures")
    render_dual_images(
        ("Retrieval presentation pack", RETROUT / "presentation_pack.png"),
        ("Retrieval grid", RETROUT / "retrieval_grid.png"),
    )

    st.markdown("### Summary")
    if summary:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Best correlated sample", summary.get("best_correlated", {}).get("sample_idx", "N/A"))
        with c2:
            st.metric("Best visual sample", summary.get("best_visual", {}).get("sample_idx", "N/A"))
        with c3:
            st.metric("Worst case sample", summary.get("worst_case", {}).get("sample_idx", "N/A"))

        st.caption(
            f"Best correlated score: {summary.get('best_correlated', {}).get('corr_score', float('nan')):.4f} | "
            f"Best visual score: {summary.get('best_visual', {}).get('visual_score', float('nan')):.1f}"
        )


# -----------------------------------------------------------------------------
# Hybrid
# -----------------------------------------------------------------------------
elif page == "Hybrid Results":
    st.subheader("Hybrid Results")
    st.write(
        "Hybrid blends retrieval structure with diffusion texture. It is visually more polished than diffusion-only, "
        "but retrieval still scores better on FID and CLIP similarity."
    )

    summary = get_summary(HYB_SUMMARY_PATH)
    eval_metrics = load_json(EVAL_PATH).get("metrics", {}).get(str(HYBROOT), {})

    show_metric_cards(
        [
            ("FID", f"{eval_metrics.get('fid', 0):.2f}" if eval_metrics else "N/A"),
            ("CLIP Similarity", f"{eval_metrics.get('clip_similarity', 0):.3f}" if eval_metrics else "N/A"),
            ("Pairs", f"{eval_metrics.get('num_pairs', 0)}" if eval_metrics else "N/A"),
            ("Best visual", str(summary.get('best_visual', {}).get('sample_idx', 'N/A')) if summary else "N/A"),
        ]
    )

    st.markdown("### Composite Figures")
    render_dual_images(
        ("Hybrid grid", HYBROOT / "hybrid_grid.png"),
        ("Hybrid presentation pack", HYBROOT / "presentation_pack.png"),
    )

    st.markdown("### Sample Explorer")
    sample_id = pick_sample_id("hybrid")
    if sample_id is not None:
        paths = [
            ("Original", HYBROOT / f"sample_{sample_id}_original.png"),
            ("Retrieved", HYBROOT / f"sample_{sample_id}_retrieved.png"),
            ("Diffused", HYBROOT / f"sample_{sample_id}_diffused.png"),
            ("Hybrid", HYBROOT / f"sample_{sample_id}_hybrid.png"),
        ]
        existing = [(name, path) for name, path in paths if path.exists()]
        if existing:
            render_triplet(existing)
    else:
        st.info("No hybrid sample images found.")


# -----------------------------------------------------------------------------
# Diffusion
# -----------------------------------------------------------------------------
elif page == "Diffusion Results":
    st.subheader("Diffusion-only Results")
    st.write(
        "These are the EEG-only generated results. They are included to show the limitation of direct conditioning."
    )

    eval_metrics = load_json(EVAL_PATH).get("metrics", {}).get(str(GEN_ROOT), {})
    summary = get_summary(DIFF_SUMMARY_PATH)

    show_metric_cards(
        [
            ("FID", f"{eval_metrics.get('fid', 0):.2f}" if eval_metrics else "N/A"),
            ("CLIP Similarity", f"{eval_metrics.get('clip_similarity', 0):.3f}" if eval_metrics else "N/A"),
            ("Pairs", f"{eval_metrics.get('num_pairs', 0)}" if eval_metrics else "N/A"),
            ("Worst case", str(summary.get('worst_case', {}).get('sample_idx', 'N/A')) if summary else "N/A"),
        ]
    )

    st.markdown("### Composite Figures")
    render_dual_images(
        ("Improved comparison", GEN_ROOT / "comparison_improved.png"),
        ("Diffusion presentation pack", GEN_ROOT / "presentation_pack.png"),
    )

    st.markdown("### Sample Explorer")
    sample_id = pick_sample_id("diffusion")
    if sample_id is not None:
        paths = [
            ("Original", GEN_ROOT / f"sample_{sample_id}_original.png"),
            ("From EEG", GEN_ROOT / f"sample_{sample_id}_from_eeg.png"),
            ("From CLIP", GEN_ROOT / f"sample_{sample_id}_from_clip.png"),
        ]
        existing = [(name, path) for name, path in paths if path.exists()]
        if existing:
            render_triplet(existing)
    else:
        st.info("No diffusion sample images found.")


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------
elif page == "Evaluation":
    st.subheader("Evaluation")
    st.write(
        "FID captures distribution-level similarity, while CLIP image-image similarity captures semantic closeness to the target."
    )

    df = load_eval_df()
    if df.empty:
        st.warning("No evaluation metrics found. Run scripts/eval_generation.py first.")
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)
        fid_fig = px.bar(
            df,
            x="Method",
            y="FID",
            color="Method",
            title="FID Comparison (lower is better)",
            color_discrete_sequence=["#0f766e", "#0f766e", "#0f766e"],
        )
        fid_fig.update_layout(showlegend=False, height=420)

        clip_fig = px.bar(
            df,
            x="Method",
            y="CLIP Similarity",
            color="Method",
            title="CLIP Similarity Comparison (higher is better)",
            color_discrete_sequence=["#f97316", "#f97316", "#f97316"],
        )
        clip_fig.update_layout(showlegend=False, height=420)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(fid_fig, use_container_width=True)
        with c2:
            st.plotly_chart(clip_fig, use_container_width=True)

    eval_metrics = load_json(EVAL_PATH).get("metrics", {})
    if eval_metrics:
        st.markdown("### Metrics Snapshot")
        left, right = st.columns(2)
        with left:
            st.markdown("<div class='section-card'>", unsafe_allow_html=True)
            st.markdown("**Retrieval**")
            retrieval = eval_metrics.get(str(RETROUT), {})
            st.write(
                f"FID: {retrieval.get('fid', float('nan')):.2f}\n"
                f"CLIP similarity: {retrieval.get('clip_similarity', float('nan')):.3f}\n"
                f"Pairs: {retrieval.get('num_pairs', 0)}"
            )
            st.markdown("</div>", unsafe_allow_html=True)
        with right:
            st.markdown("<div class='section-card'>", unsafe_allow_html=True)
            st.markdown("**Hybrid**")
            hybrid = eval_metrics.get(str(HYBROOT), {})
            st.write(
                f"FID: {hybrid.get('fid', float('nan')):.2f}\n"
                f"CLIP similarity: {hybrid.get('clip_similarity', float('nan')):.3f}\n"
                f"Pairs: {hybrid.get('num_pairs', 0)}"
            )
            st.markdown("</div>", unsafe_allow_html=True)

    st.info(
        "Use retrieval as the headline baseline, hybrid as the improved visual attempt, and diffusion-only as the limitation case."
    )


# Footer
st.write("")
st.caption(
    "CognitiveCanvas • Streamlit demo for EEG-to-image reconstruction • Generated artifacts loaded from the outputs/ directory"
)
