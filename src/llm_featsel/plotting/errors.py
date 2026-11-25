"""
Figure 2 (error analysis): which returned gene strings are not usable as written.

Input: gene_status.parquet from phase 2a. Every non-exact gene string is in one of
four HGNC categories (hallucinated / malformatted / synonym-deprecated / valid
symbol absent from TCGA). By default only strings that stay missing after HGNC
resolution are counted (include_rescued=False); with include_rescued=True every
non-exact string counts, i.e. also the synonyms and malformatted strings that
phase 2b maps onto a dataset column.
"""

from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from llm_featsel import models as M
from llm_featsel.plotting.common import RAG_HATCH, emphasize_rag, is_rag_label
from llm_featsel.hgnc import (CAT_HALLUCINATED, CAT_LABELS, CAT_MALFORMATTED,
                              CAT_VALID_HUGO, CAT_WRONG_ALIAS)

PALETTE = {
    CAT_HALLUCINATED: "#d62728",   # red         made up
    CAT_MALFORMATTED: "#ea9393",   # light red   real gene, malformed string
    CAT_VALID_HUGO:   "#5a7044",   # dark green  real gene, absent from TCGA
    CAT_WRONG_ALIAS:  "#b5e188",   # light green synonym / deprecated symbol
}
CATS = [CAT_HALLUCINATED, CAT_MALFORMATTED, CAT_VALID_HUGO, CAT_WRONG_ALIAS]


def error_rows(gene_status: pd.DataFrame, include_rescued: bool = False) -> pd.DataFrame:
    keep = ["missing", "rescued"] if include_rescued else ["missing"]
    return gene_status[gene_status["status"].isin(keep)]


def category_table(gene_status: pd.DataFrame, by: str, include_rescued: bool = False,
                   split_rag: bool = False) -> pd.DataFrame:
    """
    Occurrences per group (by = "model" or "target") and category, plus
    total_returned (all returned strings, buffer included) and error_rate_pct.
    Models are in the registry order with each RAG run directly after its model;
    targets alphabetical. split_rag (by="target"): a row "<target> (RAG)" for the RAG
    answers directly after each target.
    """
    gene_status = gene_status[gene_status["status"] != "no_dataset"]
    if split_rag and by != "model":
        gene_status = gene_status.assign(**{by: np.where(
            gene_status["model"].map(M.is_rag), gene_status[by] + " (RAG)", gene_status[by])})
    err = error_rows(gene_status, include_rescued)
    tab = (err.groupby([by, "category"]).size().unstack("category")
              .reindex(columns=CATS).fillna(0).astype(int))
    tab["total_errors"] = tab[CATS].sum(axis=1)
    tab["total_returned"] = gene_status.groupby(by).size()
    tab["error_rate_pct"] = 100 * tab["total_errors"] / tab["total_returned"]
    order = (M.sort_models_paired(tab.index) if by == "model"
             else sorted(tab.index, key=lambda i: (str(i).removesuffix(" (RAG)"), is_rag_label(i))))
    tab = tab.reindex(order)
    tab.index = [M.label(i) for i in tab.index] if by == "model" else tab.index
    return tab


def plot_stacked_bars(tab: pd.DataFrame, title: str, absolute: bool = True) -> plt.Figure:
    """Horizontal stacked bars per group; edge label n=errors (rate % of returned)."""
    n = len(tab)
    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.65 * n + 1.5)))
    axis_max = float(tab["total_errors"].max()) if absolute else 100.0
    for i, (_, row) in enumerate(tab.iterrows()):
        total, left = int(row["total_errors"]), 0.0
        for cat in CATS:
            occ = int(row[cat])
            pct = 100 * occ / total if total else 0
            width = occ if absolute else pct
            ax.barh(i, width, left=left, height=0.55, color=PALETTE[cat],
                    edgecolor="white", linewidth=0.8)
            if width / axis_max * 100 > 4:
                ax.text(left + width / 2, i, f"{pct:.1f}%" if absolute else f"{occ:,}",
                        ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
            left += width
        ax.text(left + axis_max * 0.01, i, f"n={total:,} ({row['error_rate_pct']:.1f}%)",
                va="center", fontsize=8, color="#555555")
    ax.set_yticks(range(n))
    ax.set_yticklabels(tab.index, fontsize=9)
    emphasize_rag(ax.get_yticklabels())
    bounds = {b for i, lab in enumerate(tab.index) if is_rag_label(lab) for b in (i, i + 1)}
    for b in sorted(bounds):                      # thin lines around each RAG row
        if 0 < b < n:
            ax.axhline(b - 0.5, color="#999999", linewidth=0.8, linestyle=":")
    ax.set_xlim(0, axis_max * 1.15)
    if absolute:
        ax.set_xlabel("Number of occurrences", fontsize=10)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    else:
        ax.set_xlabel("Percentage of occurrences (%)", fontsize=10)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g%%"))
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.invert_yaxis()
    fig.legend(handles=[Patch(facecolor=PALETTE[c], label=CAT_LABELS[c]) for c in CATS],
               loc="lower center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.04 - 0.4 / max(n, 1)))
    fig.tight_layout()
    return fig


def plot_top_genes(gene_status: pd.DataFrame, title: str, top_n: int = 5,
                   include_rescued: bool = False) -> plt.Figure:
    """
    2x2 grid: the top_n most frequent gene strings of each error category. When the
    answers include RAG runs, each bar is stacked: parametric answers (solid) and
    RAG answers (cross-hatched), ranked by the total.
    """
    err = error_rows(gene_status, include_rescued)
    err = err.assign(_rag=err["model"].map(M.is_rag))
    has_rag = bool(err["_rag"].any()) and not bool(err["_rag"].all())
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle(title, fontsize=13, fontweight="bold")
    for ax, cat in zip(axes.flat, CATS):
        sub = err[err["category"] == cat]
        cnt = sub.groupby(["symbol", "_rag"]).size().unstack("_rag", fill_value=0)
        cnt = cnt.reindex(columns=[False, True], fill_value=0)
        tot = cnt.sum(axis=1)
        top = tot.nlargest(top_n)
        cnt = cnt.loc[top.index]
        ys = np.arange(len(top))
        ax.barh(ys, cnt[False].to_numpy(), color=PALETTE[cat], edgecolor="white")
        if has_rag:
            ax.barh(ys, cnt[True].to_numpy(), left=cnt[False].to_numpy(), color=PALETTE[cat],
                    edgecolor="white", hatch=RAG_HATCH, alpha=0.55)
        for y, v in zip(ys, top.values):
            ax.text(v, y, f" {v:,}", va="center", fontsize=8, color="#555555")
        ax.set_yticks(ys)
        ax.set_yticklabels(top.index)
        ax.set_title(CAT_LABELS[cat], fontsize=10, fontweight="bold", color=PALETTE[cat])
        ax.set_xlabel("Occurrences", fontsize=9)
        ax.set_xlim(0, (top.max() if len(top) else 1) * 1.18)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.tick_params(axis="y", labelsize=8)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
        if top.empty:
            ax.text(0.5, 0.5, "no examples", transform=ax.transAxes, ha="center",
                    va="center", fontsize=9, color="#888888")
    if has_rag:
        fig.legend(handles=[Patch(facecolor="#bbbbbb", edgecolor="white", label="Parametric answers"),
                            Patch(facecolor="#bbbbbb", edgecolor="#666666", hatch=RAG_HATCH,
                                  alpha=0.55, label="RAG answers")],
                   loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    return fig
