"""
Figure 3 (consistency and similarity of the LLM selections).

  jaccard_matrix / plot_jaccard   model x model mean Jaccard of the top-k gene sets
                                  (diagonal = within-model consistency across repeats)
  consensus_table / plot_consensus  top genes x models, selection frequency
"""

from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from llm_featsel import models as M
from llm_featsel.plotting.common import emphasize_rag


# ---------------------------------------------------------------------------
# Jaccard
# ---------------------------------------------------------------------------

def jaccard_matrix(jac: pd.DataFrame, target: Optional[str] = None) -> pd.DataFrame:
    """
    Symmetric model x model matrix. Per target: mean over k (equal weight per k).
    target=None: equal-weight mean of the per-target matrices, so no target
    dominates through more gene counts or cancer types.
    """
    sub = jac if target is None else jac[jac["target"] == target]
    per_target = sub.groupby(["target", "model_a", "model_b"], as_index=False)["mean_jaccard"].mean()
    pairs = per_target.groupby(["model_a", "model_b"])["mean_jaccard"].mean()
    models = M.sort_models(set(jac["model_a"]) | set(jac["model_b"]))
    mat = pd.DataFrame(np.nan, index=models, columns=models)
    for (a, b), v in pairs.items():
        mat.loc[a, b] = mat.loc[b, a] = v
    return mat


def plot_jaccard(mat: pd.DataFrame, title: str) -> plt.Figure:
    """Lower triangle (diagonal included), colour scale spanning the shown values."""
    n = len(mat)
    vals = mat.to_numpy(float)
    vmin, vmax = np.nanmin(vals), np.nanmax(vals)
    if vmin == vmax:
        vmin, vmax = 0.0, 1.0
    masked = np.ma.masked_where(np.triu(np.ones((n, n), bool), k=1) | np.isnan(vals), vals)
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad("white")

    fig, ax = plt.subplots(figsize=(max(4.5, n * 0.6 + 2.5), max(4.0, n * 0.6 + 1.5)))
    im = ax.imshow(masked, cmap=cmap, aspect="equal", vmin=vmin, vmax=vmax)
    labels = [M.label(m) for m in mat.index]
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=11)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=11)
    emphasize_rag(ax.get_xticklabels())
    emphasize_rag(ax.get_yticklabels())
    n_plain = sum(not M.is_rag(m) for m in mat.index)
    if 0 < n_plain < n:   # frame the RAG block (rows) and the RAG-vs-parametric block
        ax.axhline(n_plain - 0.5, xmin=0, xmax=1, color="black", linewidth=1.2)
        ax.axvline(n_plain - 0.5, ymin=0, ymax=(n - n_plain) / n, color="black", linewidth=1.2)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    thr = vmin + (vmax - vmin) * 0.65
    for i in range(n):
        for j in range(i + 1):
            v = vals[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if v > thr else "black")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Mean Jaccard")
    cb.ax.tick_params(labelsize=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Consensus
# ---------------------------------------------------------------------------

def consensus_table(freq: pd.DataFrame, top_k: int = 20, target: Optional[str] = None) -> pd.DataFrame:
    """
    genes x (models + "Avg") selection frequencies (0-1).

    target given: frequency within that target; genes ranked by the summed
    frequency over models. target=None: per model, answers pooled over all
    targets; genes ranked by the unweighted mean over models (absent = 0).
    "Avg" and the ranking use the parametric models only, so the gene list does
    not depend on which models also have a RAG run; RAG columns sit before "Avg".
    """
    models = M.sort_models(freq["model"].unique())
    plain = [m for m in models if not M.is_rag(m)] or models
    if target is not None:
        sub = freq[freq["target"] == target]
        piv = sub.pivot_table(index="gene", columns="model", values="norm_freq", aggfunc="sum")
    else:
        g = freq.groupby(["model", "gene"])[["raw_count", "total_answers"]].sum()
        piv = (g["raw_count"] / g["total_answers"]).unstack("model")
    piv = piv.reindex(columns=models).fillna(0.0)
    piv["Avg"] = piv[plain].mean(axis=1)
    order = piv[plain].sum(axis=1) if target is not None else piv["Avg"]
    return piv.loc[order.sort_values(ascending=False, kind="stable").index[:top_k]]


def plot_consensus(tab: pd.DataFrame, title: str) -> plt.Figure:
    models = [c for c in tab.columns if c != "Avg"]
    n_genes, n_cols = len(tab), len(tab.columns)
    mat = tab.to_numpy(float)
    vmax = mat.max()

    fig, ax = plt.subplots(figsize=(max(6, n_cols * 0.8 + 2.5), max(5, 1.6 + n_genes * 0.4)))
    im = ax.imshow(mat * 100, cmap="YlGnBu", aspect="auto", vmin=0, vmax=vmax * 100)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([M.label(m) for m in models] + ["Avg"], rotation=35, ha="right", fontsize=12)
    emphasize_rag(ax.get_xticklabels())
    ax.set_yticks(range(n_genes))
    ax.set_yticklabels(tab.index, fontsize=max(10, 13 - max(0, n_genes - 20) // 5))
    fs = max(8, 10 - n_genes // 12)
    for i in range(n_genes):
        for j in range(n_cols):
            v = mat[i, j]
            if v > 0:
                ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=fs,
                        color="white" if v > vmax * 0.6 else "black",
                        fontweight="bold" if j == len(models) else "normal")
    ax.axvline(len(models) - 0.5, color="black", linewidth=2.0)
    n_plain = sum(not M.is_rag(m) for m in models)
    if 0 < n_plain < len(models):
        ax.axvline(n_plain - 0.5, color="black", linewidth=1.2)
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Selection frequency (%)")
    cb.ax.tick_params(labelsize=10)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig
