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


# ---------------------------------------------------------------------------
# Expert genes vs LLM selections (supplement to the consensus figure)
# ---------------------------------------------------------------------------

def expert_gene_summary(experts: dict, responses: pd.DataFrame, selections: pd.DataFrame,
                        top_k: int = 20) -> pd.DataFrame:
    """
    Aggregated view of the expert survey: genes x (Expert1..n, "LLM", "LLM (RAG)").

    experts: {(target, cancer_key): [{"expert", "genes"}]} as loaded by
    phase2b_ml_evaluation.load_expert_selections.
    Expert column = share of that expert's lists (one per problem answered) that
    contain the gene. LLM columns = share of the answers to the same expert problems
    (pooled over problems and k) whose top-k contains the gene, averaged over the
    parametric models ("LLM") or the RAG runs ("LLM (RAG)"); same definition as the
    consensus figure, restricted to the expert problems. Symbols are matched as written.
    Rows: the top_k expert genes, ranked by number of experts choosing them, then by
    number of lists, then by mean rank. Columns n_experts / n_lists keep the ranking keys.
    """
    from llm_featsel.data import cancer_key

    names = sorted({e["expert"] for lists in experts.values() for e in lists}, key=lambda e: (len(e), e))
    n_lists = {e: sum(any(x["expert"] == e for x in lists) for lists in experts.values()) for e in names}
    hits, ranks = {}, {}
    for lists in experts.values():
        for e in lists:
            for r, g in enumerate(e["genes"], 1):
                hits.setdefault(g, {}).setdefault(e["expert"], 0)
                hits[g][e["expert"]] += 1
                ranks.setdefault(g, []).append(r)
    order = sorted(hits, key=lambda g: (-len(hits[g]), -sum(hits[g].values()), np.mean(ranks[g]), g))

    probs = set(experts)
    resp = responses[[(t, cancer_key(c)) in probs for t, c in zip(responses["target"], responses["cancer_type"])]]
    ranked = selections[selections["response_id"].isin(resp["response_id"])]
    ranked = ranked.sort_values(["response_id", "rank", "position"], kind="stable")
    ranked = ranked.merge(resp[["response_id", "k"]].rename(columns={"k": "k_req"}), on="response_id")
    ranked["slot"] = ranked.groupby("response_id").cumcount()
    top = ranked[ranked["slot"] < ranked["k_req"]].drop_duplicates(["response_id", "symbol"])
    freq = (top.groupby(["symbol", "model"]).size().unstack("model")
               .div(resp.groupby("model").size()).fillna(0.0))
    plain = [m for m in freq.columns if not M.is_rag(m)]
    rag = [m for m in freq.columns if M.is_rag(m)]

    rows = []
    for g in order[:top_k]:
        row = dict(gene=g, n_experts=len(hits[g]), n_lists=sum(hits[g].values()))
        row.update({e: hits[g].get(e, 0) / n_lists[e] for e in names})
        f = freq.loc[g] if g in freq.index else pd.Series(0.0, index=freq.columns)
        row["LLM"] = f[plain].mean() if plain else np.nan
        row["LLM (RAG)"] = f[rag].mean() if rag else np.nan
        rows.append(row)
    out = pd.DataFrame(rows).set_index("gene")
    out.attrs["n_lists"] = n_lists
    return out


def plot_expert_gene_summary(tab: pd.DataFrame, title: str) -> plt.Figure:
    """
    Left block: one column per expert (purple; text = lists with the gene / lists of
    the expert). Right block: mean LLM selection frequency without and with RAG
    (colour scale of the consensus figure).
    """
    experts = [c for c in tab.columns if c.startswith("Expert")]
    llm_cols = [c for c in ("LLM", "LLM (RAG)") if c in tab.columns]
    n_lists = tab.attrs.get("n_lists", {})
    n = len(tab)
    fig, (ax_e, ax_l) = plt.subplots(
        1, 2, figsize=(0.95 * (len(experts) + len(llm_cols)) + 3.6, 0.36 * n + 2.0),
        gridspec_kw=dict(width_ratios=[len(experts), len(llm_cols)], wspace=0.04))
    em = tab[experts].to_numpy(float)
    ax_e.imshow(np.ma.masked_equal(em, 0), cmap="Purples", aspect="auto", vmin=-0.15, vmax=1.15)
    lm = tab[llm_cols].to_numpy(float)
    vmax = max(np.nanmax(lm), 1e-9)
    im = ax_l.imshow(lm * 100, cmap="YlGnBu", aspect="auto", vmin=0, vmax=vmax * 100)
    for i, g in enumerate(tab.index):
        for j, e in enumerate(experts):
            if em[i, j] > 0:
                nl = n_lists.get(e)
                txt = f"{round(em[i, j] * nl)}/{nl}" if nl else f"{em[i, j]:.0%}"
                ax_e.text(j, i, txt, ha="center", va="center", fontsize=9,
                          color="white" if em[i, j] > 0.6 else "black")
        for j in range(len(llm_cols)):
            v = lm[i, j]
            if not np.isnan(v):
                ax_l.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=9,
                          color="white" if v > vmax * 0.6 else "black")
    ax_e.set_yticks(range(n))
    ax_e.set_yticklabels(tab.index, fontsize=11)
    ax_e.set_xticks(range(len(experts)))
    ax_e.set_xticklabels(experts, rotation=35, ha="right", fontsize=11)
    ax_l.set_yticks([])
    ax_l.set_xticks(range(len(llm_cols)))
    ax_l.set_xticklabels(llm_cols, rotation=35, ha="right", fontsize=11)
    emphasize_rag(ax_l.get_xticklabels())
    for ax in (ax_e, ax_l):
        ax.set_xticks(np.arange(-0.5, ax.get_xlim()[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax_l, fraction=0.12, pad=0.06)
    cb.set_label("LLM selection frequency (%)", fontsize=10)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    return fig
