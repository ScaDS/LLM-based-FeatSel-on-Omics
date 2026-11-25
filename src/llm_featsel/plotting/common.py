"""Shared figure helpers: loading the phase outputs and saving figures."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.legend import Legend
import numpy as np
import pandas as pd

from llm_featsel.config import evaluation_dir, k_grid, load_config

FS_ROW, EXPERT_ROW = "forward_selection", "expert"
METHOD_ROWS = ("llm", "rag")          # method types whose rows are single models
RAG_HATCH = "xxx"                     # RAG runs: same fill colour as the model, cross-hatched (bars)
MARKER_HATCH, MARKER_HATCH_LW = "xxxxxx", 0.45   # finer cross-hatch for scatter markers

# Baseline rows taken from another classifier's run (evaluation.forward_selection_from):
# row -> classifier. Filled by load_summary; their labels get BORROWED_MARK and saved
# figures that show such a label get a footnote.
BORROWED: dict = {}
BORROWED_MARK = "†"          # "*" is taken by the expert-row note of Fig 4a
CLASSIFIER_NAMES = {"LogisticRegression": "logistic regression", "TabPFN": "TabPFN"}


def borrowed_note() -> str:
    """Footnote text for borrowed rows ("" if there are none)."""
    return "; ".join(f"{BORROWED_MARK} Forward selection: genes selected and evaluated with "
                     f"{CLASSIFIER_NAMES.get(c, c)} (z vs. that run's random sets)"
                     for r, c in BORROWED.items() if r == FS_ROW)


def is_rag_label(text: str) -> bool:
    return str(text).endswith("(RAG)")


def emphasize_rag(ticklabels) -> None:
    """Italic tick labels for RAG runs ("<model> (RAG)")."""
    for t in ticklabels:
        if is_rag_label(t.get_text()):
            t.set_fontstyle("italic")


def method_label(method: str) -> str:
    """Display name of a summary 'method' (model token, or baseline name as is)."""
    from llm_featsel import models as M
    return M.label(method) if M.info(method) else method + (BORROWED_MARK if method in BORROWED else "")


def save(fig: plt.Figure, out_dir: Path, name: str, formats=("png", "pdf"), dpi: int = 300) -> None:
    """Save as out_dir/name.{png,pdf}. Figures are regenerable, so names are stable (no timestamp)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # every legend, also those re-added with ax.add_artist, must lie inside the saved area
    # (bbox_extra_artists replaces matplotlib's default list, so keep figure-level texts too)
    note = borrowed_note()
    if note and any(BORROWED_MARK in t.get_text() for t in fig.findobj(plt.Text)) \
            and not any(t.get_text() == note for t in fig.texts):
        # below everything drawn so far (some figures already place notes under the axes)
        bb = fig.get_tightbbox(fig.canvas.get_renderer())          # inches
        fig.text(bb.x0 / fig.get_figwidth(), (bb.y0 - 0.08) / fig.get_figheight(), note,
                 fontsize=7.5, fontstyle="italic", color="#333333", ha="left", va="top")
    legends = [a for ax in fig.axes for a in ax.get_children() if isinstance(a, Legend)]
    extra = fig.get_default_bbox_extra_artists() + legends
    for ext in formats:
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", dpi=dpi,
                    bbox_extra_artists=extra)
    from ..config import display_path  # repo-relative: no machine-specific paths in notebooks
    print(f"saved {display_path(out_dir / name)}.{{{','.join(formats)}}}")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_response_analysis(cfg: dict, name: str):
    p = cfg["paths"]["response_analysis_dir"] / name
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def load_summary(cfg: dict) -> pd.DataFrame:
    """
    Phase 2b summary (one row per method x target x cancer x k). With
    evaluation.forward_selection_from, the forward-selection rows of that classifier's
    run are appended (statistics as computed there) and registered in BORROWED.
    """
    summary = pd.read_csv(evaluation_dir(cfg) / "summary.csv")
    BORROWED.clear()
    src = cfg["evaluation"].get("forward_selection_from")
    if src:
        other = pd.read_csv(cfg["paths"]["evaluation_dir"] / src / "summary.csv")
        fs = other[other["method_type"] == FS_ROW]
        if fs.empty:
            raise ValueError(f"no forward_selection rows in the {src} summary")
        summary = pd.concat([summary, fs], ignore_index=True)
        BORROWED[FS_ROW] = src
    return summary


def z_cells(summary: pd.DataFrame, ks: Optional[list] = None,
            types=("llm", "rag", FS_ROW, EXPERT_ROW)) -> pd.DataFrame:
    """
    Usable z-scores (random sd > 0) of the given method types, restricted to the
    gene counts ks (default: every k). Column "row" = model token for LLMs and RAG
    runs, "forward_selection" / "expert" for the baselines (all expert lists form one row).
    """
    z = summary[summary["method_type"].isin(types) & summary["z"].notna()
                & (summary["random_sd_auc"] > 0)].copy()
    if ks is not None:
        z = z[z["k"].isin(ks)]
    z["row"] = z["method"].where(z["method_type"].isin(METHOD_ROWS), z["method_type"])
    return z
