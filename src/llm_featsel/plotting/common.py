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
    return M.label(method) if M.info(method) else method


def save(fig: plt.Figure, out_dir: Path, name: str, formats=("png", "pdf"), dpi: int = 300) -> None:
    """Save as out_dir/name.{png,pdf}. Figures are regenerable, so names are stable (no timestamp)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # every legend, also those re-added with ax.add_artist, must lie inside the saved area
    # (bbox_extra_artists replaces matplotlib's default list, so keep figure-level texts too)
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
    """Phase 2b summary (one row per method x target x cancer x k)."""
    return pd.read_csv(evaluation_dir(cfg) / "summary.csv")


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
