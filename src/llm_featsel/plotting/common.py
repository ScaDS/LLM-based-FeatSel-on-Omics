"""Shared figure helpers: loading the phase outputs and saving figures."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from llm_featsel.config import evaluation_dir, k_grid, load_config

FS_ROW, EXPERT_ROW = "forward_selection", "expert"


def save(fig: plt.Figure, out_dir: Path, name: str, formats=("png", "pdf"), dpi: int = 300) -> None:
    """Save as out_dir/name.{png,pdf}. Figures are regenerable, so names are stable (no timestamp)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", dpi=dpi)
    shown = out_dir / name
    try:  # repo-relative, so executed notebooks contain no machine-specific paths
        from ..config import repo_root
        shown = shown.resolve().relative_to(repo_root())
    except (ValueError, FileNotFoundError):
        pass
    print(f"saved {shown}.{{{','.join(formats)}}}")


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
            types=("llm", FS_ROW, EXPERT_ROW)) -> pd.DataFrame:
    """
    Usable z-scores (random sd > 0) of the given method types, restricted to the
    gene counts ks (default: every k). Column "row" = model token for LLMs,
    "forward_selection" / "expert" for the baselines.
    """
    z = summary[summary["method_type"].isin(types) & summary["z"].notna()
                & (summary["random_sd_auc"] > 0)].copy()
    if ks is not None:
        z = z[z["k"].isin(ks)]
    z["row"] = z["method"]
    return z
