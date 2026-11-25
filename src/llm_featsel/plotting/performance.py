"""
Figures 4 and 5 (performance against the random null), built from the phase 2b
summary table.

  overview_by_target_k   methods x (target, k): mean z over cancer types
  overview_by_cancer     methods x cancer types: mean z over targets and k
  size_scaling           open-weight models: z vs log10(parameters)
  pubmed_scatter         cancer types: mean LLM z vs PubMed publication count
  pubmed_rag_scatter     the same for the models with a RAG run: parametric -> RAG arrow
  expert_lines           AUC vs k: one column per expert (its problems as rows), LLMs bundled

z = (mean AUC - mean random AUC) / sd random AUC at the same (target, cancer, k).
All overview heatmaps share one fixed colour scale (-vmax .. +vmax). RAG runs
("<model> (RAG)", method_type "rag") follow their model directly, framed by thin grey
lines (Fig 2a / 4a / 5a; the similarity figures keep a separate RAG block); in the
scatter plots they share the colour of their model and are cross-hatched.
"""

import colorsys
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from llm_featsel import models as M
from llm_featsel.data import cancer_key
from llm_featsel.plotting.common import EXPERT_ROW, FS_ROW, MARKER_HATCH, MARKER_HATCH_LW, emphasize_rag

ROW_LABELS = {FS_ROW: "Forward selection", EXPERT_ROW: "Expert"}
TARGET_LABELS = {
    "PFS_STATUS": "PFS status", "TMB_NONSYNONYMOUS": "TMB (non-synonymous)",
    "PATH_N_STAGE": "Pathological N-stage", "PATH_M_STAGE": "Pathological M-stage",
}
TARGET_MARKERS = {"PATH_M_STAGE": "s", "PATH_N_STAGE": "^", "PFS_STATUS": "D",
                  "TMB_NONSYNONYMOUS": "v"}
K_MARKERS = ["s", "^", "D", "v", "P", "X"]


def row_order(cells: pd.DataFrame) -> List[str]:
    """LLMs (each RAG run directly after its model), forward selection, expert."""
    rows = M.sort_models_paired(cells.loc[cells["method_type"].isin(["llm", "rag"]), "row"].unique())
    return rows + [r for r in (FS_ROW, EXPERT_ROW) if r in set(cells["row"])]


def group_breaks(rows: List[str]) -> List[int]:
    """Indices where a new block starts: LLMs (incl. RAG) | forward selection | expert."""
    kind = [r if r in ROW_LABELS else "llm" for r in rows]
    return [i for i in range(1, len(rows)) if kind[i] != kind[i - 1]]


def row_label(r: str) -> str:
    return ROW_LABELS.get(r, M.label(r))


# ---------------------------------------------------------------------------
# Overview heatmaps
# ---------------------------------------------------------------------------

def _heatmap(ax, mat: np.ndarray, norm: Normalize, separators: List[int], vertical: bool,
             rag_lines: List[int] = ()):
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#e6e6e6")
    im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=norm, aspect="auto",
                   interpolation="nearest")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(v) > 0.75 * norm.vmax else "black")
    line = ax.axvline if vertical else ax.axhline
    for s in rag_lines:              # thin grey lines around each RAG run
        if s not in separators and 0 < s < (mat.shape[1] if vertical else mat.shape[0]):
            line(s - 0.5, color="#888888", linewidth=1.0)
    for s in separators:
        line(s - 0.5, color="black", linewidth=1.8)
    ax.set_xticks(np.arange(-0.5, mat.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, mat.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def overview_by_target_k(cells: pd.DataFrame, vmax: float = 2.5,
                         expert_note: bool = True) -> Tuple[plt.Figure, pd.DataFrame]:
    """
    Rows = methods, columns = target x k (LLM k grid); cell = mean z over cancer types.
    expert_note: label the expert row "Expert*" and explain below the heatmap that it
    averages over the few problems with an expert list only.
    """
    rows = row_order(cells)
    piv = cells.groupby(["row", "target", "k"])["z"].mean().unstack(["target", "k"]).reindex(rows)
    llm = cells[cells["method_type"] == "llm"]
    targets, ks = sorted(llm["target"].unique()), sorted(llm["k"].unique())
    cols = pd.MultiIndex.from_tuples([(t, k) for t in targets for k in ks], names=["target", "k"])
    piv = piv.reindex(columns=cols)

    fig, ax = plt.subplots(figsize=(0.36 * len(cols) + 2.4, 0.38 * len(rows) + 2.6))
    norm = Normalize(-vmax, vmax)
    im = _heatmap(ax, piv.to_numpy(float), norm, group_breaks(rows), vertical=False,
                  rag_lines=M.rag_bounds(rows))
    note = expert_note and EXPERT_ROW in rows
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row_label(r) + ("*" if note and r == EXPERT_ROW else "") for r in rows],
                       fontsize=9)
    emphasize_rag(ax.get_yticklabels())
    if note:
        n_ex = cells.loc[cells["row"] == EXPERT_ROW, ["target", "cancer_type"]].drop_duplicates()
        n_all = llm[["target", "cancer_type"]].drop_duplicates()
        from matplotlib.transforms import ScaledTranslation
        ax.text(0, 0, f"* Expert lists exist for only {len(n_ex)} of {len(n_all)} target × cancer type "
                "combinations; the Expert row averages over these.",
                transform=ax.transAxes + ScaledTranslation(0, -78 / 72, fig.dpi_scale_trans),
                ha="left", va="top", fontsize=8.5, fontstyle="italic", color="#333333", clip_on=False)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([str(k) for _, k in cols], fontsize=8)
    ax.set_xlabel("Number of genes k", fontsize=10, labelpad=34)
    for ti, t in enumerate(targets):
        start = ti * len(ks)
        ax.text(start + (len(ks) - 1) / 2, len(rows) - 0.5 + 0.9, t, ha="center", va="top",
                fontsize=8.5, fontweight="bold", clip_on=False)
        if ti:
            ax.axvline(start - 0.5, color="black", linewidth=1.8)
    ax.set_title("Performance over random baseline per clinical target and gene count k\n"
                 "(mean z over cancer types)", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, extend="both").set_label(
        "z-score over random baseline", fontsize=9)
    return fig, piv


def overview_by_cancer(cells: pd.DataFrame, vmax: float = 2.5,
                       cancers: Optional[List[str]] = None) -> Tuple[plt.Figure, pd.DataFrame]:
    """
    Rows = methods, columns = cancer types (best forward selection first); mean z over
    target x k. cancers: show only these cancer types (matched with cancer_key); the
    title and axis label then say that it is a selection. The returned table has
    cancer types as rows and methods as columns.
    """
    n_all = cells["cancer_type"].map(cancer_key).nunique()
    if cancers is not None:
        keep = {cancer_key(c) for c in cancers}
        cells = cells[cells["cancer_type"].map(cancer_key).isin(keep)]
        missing = keep - set(cells["cancer_type"].map(cancer_key))
        if missing:
            raise ValueError(f"cancer types without results: {sorted(missing)}")
    rows = row_order(cells)
    piv = cells.groupby(["row", "cancer_type"])["z"].mean().unstack("cancer_type").reindex(rows)
    llm_rows = [r for r in rows if r not in ROW_LABELS and not M.is_rag(r)]
    key, key_name = ((piv.loc[FS_ROW], "forward selection") if FS_ROW in rows
                     else (piv.loc[llm_rows].mean(), "mean LLM"))
    mat = piv[key.sort_values(ascending=False, na_position="last").index].T

    # plotted like Fig 4a: methods as rows, cancer types as columns
    n_c = mat.shape[0]
    fig, ax = plt.subplots(figsize=(0.42 * n_c + 3.0, 0.38 * len(rows) + 2.6))
    im = _heatmap(ax, mat.T.to_numpy(float), Normalize(-vmax, vmax), group_breaks(rows), vertical=False,
                  rag_lines=M.rag_bounds(rows))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row_label(r) for r in rows], fontsize=9)
    emphasize_rag(ax.get_yticklabels())
    ax.set_xticks(range(n_c))
    ax.set_xticklabels(mat.index, rotation=55, ha="right", fontsize=9)
    subset = n_c < n_all
    ax.set_xlabel(f"{'Selected c' if subset else 'C'}ancer types (sorted by {key_name} z-score)",
                  fontsize=10)
    scope = f"\nselection of {n_c} of {n_all} cancer types" if subset else ""
    ax.set_title("Performance over random baseline per cancer type\n"
                 f"(mean z over targets and gene counts k){scope}", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, extend="both").set_label(
        "z-score over random baseline", fontsize=9)
    return fig, mat


# ---------------------------------------------------------------------------
# Label placement (no extra dependencies)
# ---------------------------------------------------------------------------

def _overlap(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def place_labels(ax, targets: List[tuple], obstacles: List[tuple], fontsize: float = 9) -> None:
    """
    Greedy placement: for each label try offsets around its dot and keep the one
    with least overlap with placed labels, markers and the axes border. Labels
    moved away from their dot get a leader line. targets: (x, y, text, colour);
    obstacles: (x, y, radius_pt). Call after the final layout is set.
    """
    fig = ax.figure
    fig.canvas.draw()
    ppt = fig.dpi / 72
    to_px = ax.transData.transform
    bb = ax.get_window_extent()
    ax_rect = (bb.x0, bb.y0, bb.x1, bb.y1)
    markers = [(*to_px((x, y)), r * ppt) for x, y, r in obstacles]
    marker_boxes = [(mx - r, my - r, mx + r, my + r) for mx, my, r in markers]

    sizes = []
    for _x, _y, text, _c in targets:
        t = ax.text(0, 0, text, fontsize=fontsize)
        e = t.get_window_extent()
        sizes.append((e.width, e.height))
        t.remove()

    def crowd(i):
        tx, ty = to_px(targets[i][:2])
        return -sum(np.hypot(mx - tx, my - ty) < 60 * ppt for mx, my, _ in markers)

    def side(d):
        return 1 if d > 0.3 * abs(d) + 1e-9 else (-1 if d < -0.3 * abs(d) - 1e-9 else 0)

    placed = []
    for i in sorted(range(len(targets)), key=crowd):
        x, y, text, color = targets[i]
        px, py = to_px((x, y))
        w, h = sizes[i]
        best = None
        for rad in (9, 15, 22, 32, 45, 60):
            for ang in range(0, 360, 20):
                dx, dy = rad * ppt * np.cos(np.radians(ang)), rad * ppt * np.sin(np.radians(ang))
                cx, cy = px + dx, py + dy
                x0 = {1: cx, -1: cx - w, 0: cx - w / 2}[side(dx)]
                y0 = {1: cy, -1: cy - h, 0: cy - h / 2}[side(dy)]
                box = (x0, y0, x0 + w, y0 + h)
                cost = sum(_overlap(box, o) for o in placed + marker_boxes)
                cost += 5 * (w * h - _overlap(box, ax_rect)) + 0.4 * rad * ppt
                if best is None or cost < best[0]:
                    best = (cost, box, cx, cy, rad, dx, dy)
        _c, box, cx, cy, rad, dx, dy = best
        placed.append(box)
        tx, ty = ax.transData.inverted().transform((cx, cy))
        ax.annotate(text, (x, y), xytext=(tx, ty), textcoords="data", fontsize=fontsize,
                    color=tuple(0.55 * c for c in color[:3]),
                    ha={1: "left", -1: "right", 0: "center"}[side(dx)],
                    va={1: "bottom", -1: "top", 0: "center"}[side(dy)],
                    arrowprops=(dict(arrowstyle="-", color="#777777", linewidth=0.7,
                                     shrinkA=2, shrinkB=7) if rad > 9 else None),
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.7),
                    zorder=6)


# ---------------------------------------------------------------------------
# Model size vs performance
# ---------------------------------------------------------------------------

def model_colors(tokens: List[str]) -> Dict[str, tuple]:
    """One hue per family; darker = larger model within the family. A RAG run gets the
    colour of its model."""
    bases = M.sort_models({M.base_token(t) for t in tokens})
    colors = {}
    for fam, (_name, hue) in M.FAMILIES.items():
        members = [m for m in bases if M.family(m) == fam]
        light = np.linspace(0.72, 0.30, len(members)) if len(members) > 1 else [0.45]
        for m, l in zip(members, light):
            colors[m] = colorsys.hls_to_rgb(hue, l, 0.62)
    for t in tokens:
        colors[t] = colors.get(M.base_token(t), (0.5, 0.5, 0.5))
    return colors


def size_points(cells: pd.DataFrame, group: str = "target", target: Optional[str] = None) -> pd.DataFrame:
    """
    One row per open-weight LLM and RAG run: log10 params, mean z over all its
    (cancer, target, k) cells (restricted to target if given), and one z_<g> column
    per value of `group` ("target" or "k"). Column rag marks RAG runs.
    """
    llm = cells[cells["method_type"].isin(["llm", "rag"])]
    if target is not None:
        llm = llm[llm["target"] == target]
    rows = []
    for m, g in llm.groupby("row"):
        p = M.params_b(m)
        if p is None:
            continue
        row = dict(model=m, label=M.info(m).get("size_label", M.label(m)), rag=M.is_rag(m),
                   log_params=float(np.log10(p)), mean_z=g["z"].mean())
        row.update({f"z_{v}": gg["z"].mean() for v, gg in g.groupby(group)})
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("model", key=lambda c: c.map(M.sort_key)).reset_index(drop=True)
    return out


def _hatched(ax, x, y, s, marker, color, lw, zorder, alpha=1.0):
    """Marker with the model's fill colour and a fine dark cross-hatch (RAG runs)."""
    color = plt.matplotlib.colors.to_rgb(color)
    ax.scatter(x, y, s=s, marker=marker, color=color, edgecolors="black", linewidths=lw,
               zorder=zorder, alpha=alpha)
    h = ax.scatter(x, y, s=s, marker=marker, facecolors="none",
                   edgecolors=tuple(0.35 * c for c in color), hatch=MARKER_HATCH, linewidths=0,
                   zorder=zorder + 0.01)
    h.set_hatch_linewidth(MARKER_HATCH_LW)
    ax.scatter(x, y, s=s, marker=marker, facecolors="none", edgecolors="black",
               linewidths=lw, zorder=zorder + 0.02)


def size_scaling(points: pd.DataFrame, title: str, group: str = "target") -> plt.Figure:
    """
    Big dot = mean z; small markers = mean z per target (or per k); dashed trend +
    Spearman r^2 over the parametric models. RAG runs: same colour, cross-hatched,
    unlabelled (they sit at the parameter count of their model).
    """
    groups = [c[2:] for c in points.columns if c.startswith("z_")]
    if group == "target":
        markers = {g: TARGET_MARKERS.get(g, K_MARKERS[i % len(K_MARKERS)]) for i, g in enumerate(groups)}
        names = {g: g for g in groups}
    else:
        groups = sorted(groups, key=int)
        markers = {g: K_MARKERS[i % len(K_MARKERS)] for i, g in enumerate(groups)}
        names = {g: f"k = {g}" for g in groups}
    colors = model_colors(points["model"].tolist())
    big, small = 230, 62
    plain = points[~points["rag"]] if "rag" in points else points

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    for _, r in points.iterrows():
        for g in groups:
            if pd.notna(r.get(f"z_{g}")):
                if r.get("rag", False):
                    _hatched(ax, r["log_params"], r[f"z_{g}"], small, markers[g], colors[r["model"]],
                             0.4, 3, alpha=0.9)
                else:
                    ax.scatter(r["log_params"], r[f"z_{g}"], s=small, marker=markers[g],
                               color=colors[r["model"]], edgecolors="black", linewidths=0.4,
                               alpha=0.9, zorder=3)
    for _, r in points.iterrows():
        if r.get("rag", False):
            _hatched(ax, r["log_params"], r["mean_z"], big, "o", colors[r["model"]], 0.8, 4)
        else:
            ax.scatter(r["log_params"], r["mean_z"], s=big, color=colors[r["model"]],
                       edgecolors="black", linewidths=0.8, zorder=4.5)

    handles = [Line2D([], [], marker="o", linestyle="", markersize=13, color="#888888",
                      markeredgecolor="black",
                      label="Mean over all targets" if group == "target" else "Mean over all k")]
    handles += [Line2D([], [], marker=markers[g], linestyle="", markersize=8, color="#888888",
                       markeredgecolor="black", label=names[g]) for g in groups]
    trend_pts = []
    if len(plain) >= 3:
        coef = np.polyfit(plain["log_params"], plain["mean_z"], 1)
        rho, _p = spearmanr(plain["log_params"], plain["mean_z"])
        xl = np.linspace(points["log_params"].min() - 0.15, points["log_params"].max() + 0.15, 60)
        ax.plot(xl, np.polyval(coef, xl), color="#444444", linewidth=1.6, linestyle="--", zorder=2)
        trend_pts = [(x, y, 3.0) for x, y in zip(xl[::2], np.polyval(coef, xl[::2]))]
        handles.append(Line2D([], [], color="#444444", linewidth=1.6, linestyle="--",
                              label=f"Trend (Spearman r² = {rho ** 2:.2f})"))

    ax.axhline(0, color="black", linewidth=1, alpha=0.4)
    ax.set_xlabel("log₁₀(total parameters, B)", fontsize=11)
    ax.set_ylabel("Mean z-score", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.margins(x=0.08, y=0.12)
    leg = ax.legend(handles=handles, title="Marker", fontsize=9, title_fontsize=10,
                    loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    ax.add_artist(leg)
    present = [f for f in M.FAMILIES if any(M.family(m) == f for m in points["model"])]
    fam_handles = [Patch(facecolor=colorsys.hls_to_rgb(M.FAMILIES[f][1], 0.45, 0.62),
                         edgecolor="black", linewidth=0.5, label=M.FAMILIES[f][0]) for f in present]
    if "rag" in points and points["rag"].any():
        fam_handles.append(Patch(facecolor="#cccccc", edgecolor="#333333", linewidth=0.5,
                                 hatch=MARKER_HATCH, label="with RAG (hatched)"))
    ax.legend(handles=fam_handles, title="Family (darker = larger)", fontsize=9, title_fontsize=10,
              loc="lower left", bbox_to_anchor=(1.02, 0.0), frameon=False)
    fig.tight_layout()

    obstacles = [(r["log_params"], r["mean_z"], np.sqrt(big) / 2) for _, r in points.iterrows()]
    obstacles += [(r["log_params"], r[f"z_{g}"], np.sqrt(small) / 2)
                  for _, r in points.iterrows() for g in groups if pd.notna(r.get(f"z_{g}"))]
    obstacles += trend_pts
    place_labels(ax, [(r["log_params"], r["mean_z"], r["label"], colors[r["model"]])
                      for _, r in plain.iterrows()], obstacles)
    return fig


# ---------------------------------------------------------------------------
# Research volume
# ---------------------------------------------------------------------------

def pubmed_points(cells: pd.DataFrame, pubmed: pd.DataFrame, target: Optional[str] = None) -> pd.DataFrame:
    """
    One row per cancer type with a PubMed count: z = mean over (model, target) of
    the model's mean z over k, LLMs only (restricted to target if given).
    """
    llm = cells[cells["method_type"] == "llm"]
    if target is not None:
        llm = llm[llm["target"] == target]
    per = llm.groupby(["row", "target", "cancer_type"])["z"].mean()
    z = per.groupby("cancer_type").mean().rename("z").reset_index()
    counts = {cancer_key(c): n for c, n in zip(pubmed["cancer_type"], pubmed["pubmed_count"])}
    z["count"] = z["cancer_type"].map(lambda c: counts.get(cancer_key(c)))
    return z.dropna(subset=["count"])


def pubmed_rag_points(cells: pd.DataFrame, pubmed: pd.DataFrame, target: Optional[str] = None,
                      cancers: Optional[List[str]] = None) -> pd.DataFrame:
    """
    One row per cancer type for the models that have a RAG run: z_plain = mean over
    (model, target) of the parametric model's mean z over k, z_rag = the same for
    their RAG runs (like-for-like: same models, same cancer types). Restricted to
    target and to cancers (matched with cancer_key) if given.
    """
    sub = cells[cells["method_type"].isin(["llm", "rag"])]
    if target is not None:
        sub = sub[sub["target"] == target]
    rag_bases = {M.base_token(r) for r in sub.loc[sub["method_type"] == "rag", "row"]}
    sub = sub[sub["row"].map(M.base_token).isin(rag_bases)]
    per = sub.groupby(["row", "target", "cancer_type"])["z"].mean().reset_index()
    per["rag"] = per["row"].map(M.is_rag)
    z = per.groupby(["cancer_type", "rag"])["z"].mean().unstack("rag")
    z = z.rename(columns={False: "z_plain", True: "z_rag"}).dropna().reset_index()
    counts = {cancer_key(c): n for c, n in zip(pubmed["cancer_type"], pubmed["pubmed_count"])}
    z["count"] = z["cancer_type"].map(lambda c: counts.get(cancer_key(c)))
    if cancers is not None:
        keep = {cancer_key(c) for c in cancers}
        z = z[z["cancer_type"].map(cancer_key).isin(keep)]
    return z.dropna(subset=["count"]).sort_values("count").reset_index(drop=True)


CANCER_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
                 "#17becf"]
CANCER_MARKERS = ["o", "s", "D", "^"]


def cancer_styles(cancer_types: List[str]) -> Dict[str, Tuple[str, str]]:
    """
    (colour, marker) per cancer type, in the given order (e.g. by PubMed count):
    8 colours x 4 shapes, so neighbours in that order always differ in colour.
    """
    n = len(CANCER_COLORS)
    return {c: (CANCER_COLORS[i % n], CANCER_MARKERS[(i // n) % len(CANCER_MARKERS)])
            for i, c in enumerate(cancer_types)}


def pubmed_rag_scatter(pts: pd.DataFrame, title: str, ylabel: str,
                       styles: Optional[Dict[str, Tuple[str, str]]] = None) -> plt.Figure:
    """
    Per cancer type (colour x marker, compact legend): parametric mean z (solid) ->
    RAG mean z (cross-hatched), arrow in between; x = PubMed count (log). Two
    trends, without and with RAG, each with Spearman r^2.
    """
    pts = pts.sort_values("count", ascending=False).reset_index(drop=True)
    styles = styles or cancer_styles(pts["cancer_type"].tolist())
    x = np.log10(pts["count"].to_numpy(float))
    area = 95
    fig, ax = plt.subplots(figsize=(12.5, 6.6))
    ax.axhline(0, color="black", linewidth=1, alpha=0.4)
    handles = []
    for xi, (_, r) in zip(x, pts.iterrows()):
        c, mk = styles[r["cancer_type"]]
        ax.annotate("", (xi, r["z_rag"]), (xi, r["z_plain"]),
                    arrowprops=dict(arrowstyle="-|>", color=c, linewidth=1.2, shrinkA=4.5, shrinkB=5.5,
                                    mutation_scale=10, alpha=0.9), zorder=2)
        ax.scatter(xi, r["z_plain"], s=area, marker=mk, color=c, edgecolors="black", linewidths=0.6,
                   zorder=4)
        _hatched(ax, xi, r["z_rag"], area, mk, c, 0.6, 4)
        handles.append(Line2D([], [], marker=mk, linestyle="", markersize=6.5, color=c,
                              markeredgecolor="black", markeredgewidth=0.4, label=r["cancer_type"]))
    trend = []
    for col, ls, name in (("z_plain", "--", "without RAG"), ("z_rag", ":", "with RAG")):
        y = pts[col].to_numpy(float)
        if len(y) >= 3:
            rho, p = spearmanr(x, y)
            slope, icept = np.polyfit(x, y, 1)
            xl = np.linspace(x.min() - 0.1, x.max() + 0.1, 100)
            ax.plot(xl, slope * xl + icept, color="#444444", linewidth=1.8, linestyle=ls, zorder=1)
            trend.append(Line2D([], [], color="#444444", linewidth=1.8, linestyle=ls,
                                label=f"Trend {name} (r² = {rho ** 2:.2f}, p = {p:.2g})"))
    kind = [Line2D([], [], marker="o", linestyle="", markersize=9, color="#bbbbbb",
                   markeredgecolor="black", label="Parametric"),
            Patch(facecolor="#bbbbbb", edgecolor="#333333", hatch=MARKER_HATCH, label="with RAG")]
    leg = ax.legend(handles=kind + trend, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                    frameon=False)
    ax.add_artist(leg)
    ncol = 2 if len(handles) > 16 else 1
    ax.legend(handles=handles, title="Cancer type (by PubMed count)", fontsize=7.5, title_fontsize=9,
              loc="lower left", bbox_to_anchor=(1.01, 0.0), frameon=False, handletextpad=0.1,
              labelspacing=0.3, columnspacing=0.8, ncol=ncol, alignment="left")
    ticks = np.arange(np.floor(x.min()), np.ceil(x.max()) + 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{10 ** t:,.0f}" for t in ticks], fontsize=11)
    ax.set_xlabel("PubMed publications (log scale)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(True, alpha=0.3)
    ax.margins(x=0.04, y=0.08)
    fig.tight_layout()
    return fig


def pubmed_scatter(pts: pd.DataFrame, title: str, ylabel: str) -> plt.Figure:
    dot = (0.27, 0.51, 0.71)
    area = 70
    x = np.log10(pts["count"].to_numpy(float))
    y = pts["z"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.axhline(0, color="black", linewidth=1, alpha=0.4)
    ax.scatter(x, y, s=area, color=dot, edgecolors="black", linewidths=0.5, zorder=3)
    rho, p = spearmanr(x, y)
    slope, icept = np.polyfit(x, y, 1)
    xl = np.linspace(x.min() - 0.1, x.max() + 0.1, 100)
    ax.plot(xl, slope * xl + icept, color="coral", linewidth=2, linestyle="--", zorder=2,
            label=f"Trend (Spearman r² = {rho ** 2:.2f};  ρ = {rho:+.2f}, p = {p:.3f})")
    ax.legend(fontsize=13, loc="best")
    ticks = np.arange(np.floor(x.min()), np.ceil(x.max()) + 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{10 ** t:,.0f}" for t in ticks], fontsize=13)
    ax.set_xlabel("PubMed publications (log scale)", fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.tick_params(axis="y", labelsize=13)
    ax.grid(True, alpha=0.3)
    ax.margins(x=0.14, y=0.1)
    fig.tight_layout()
    radius = float(np.sqrt(area / np.pi)) + 1.0
    place_labels(ax, [(xi, yi, c, dot) for xi, yi, c in zip(x, y, pts["cancer_type"])],
                 [(xi, yi, radius) for xi, yi in zip(x, y)], fontsize=11)
    return fig


# ---------------------------------------------------------------------------
# Expert baseline
# ---------------------------------------------------------------------------

LLM_BUNDLES = (("llm", "LLMs without RAG", "#2E6FA7", "-", "o"),
               ("rag", "LLMs with RAG", "#2A9D8F", ":", "X"))
BASELINES = (("random", "Random baseline", "#888888", "--", "s"),
             ("forward_selection", "Forward selection", "#E07B3A", "-", "D"),
             ("expert", "Expert list", "#7B3FA0", "-", "*"))


def expert_lines(summary: pd.DataFrame) -> plt.Figure:
    """
    One column per expert; its rows are the (cancer type, target) problems that expert
    answered (no empty panels, except where an expert answered fewer problems than
    others). Each panel has its own y-range: mean AUC vs k for the expert list, forward
    selection and random (+-1 sd over folds/draws), and the LLMs bundled into two
    lines, without and with RAG (mean over models, band = +-1 sd across models).
    Arrows mark expert k's significantly better/worse than random (own BH family).
    """
    ex = summary[summary["method_type"] == "expert"]
    experts = sorted(ex["method"].unique(), key=lambda e: (len(e), e))
    per_expert = {e: list(ex.loc[ex["method"] == e, ["cancer_type", "target"]].drop_duplicates()
                            .sort_values(["cancer_type", "target"]).itertuples(index=False))
                  for e in experts}
    n_r, n_c = max(len(v) for v in per_expert.values()), len(experts)
    fw, fh = 3.3 * n_c + 0.6, 2.7 * n_r + 1.9
    fig, axes = plt.subplots(n_r, n_c, figsize=(fw, fh), squeeze=False)
    fig.subplots_adjust(left=0.75 / fw, right=1 - 0.15 / fw, top=1 - 1.45 / fh, bottom=1.0 / fh,
                        wspace=0.28, hspace=0.62)
    handles = {}

    for j, who in enumerate(experts):
        for i in range(n_r):
            ax = axes[i, j]
            if i >= len(per_expert[who]):
                ax.set_axis_off()
                continue
            cancer, target = per_expert[who][i]
            cell = summary[(summary["target"] == target) & (summary["cancer_type"] == cancer)]
            er = cell[(cell["method_type"] == "expert") & (cell["method"] == who)].sort_values("k")
            n_max = int(er["k"].max())
            xs = list(range(1, n_max + 1))
            for mtype, name, colour, style, marker in LLM_BUNDLES:
                d = cell[(cell["method_type"] == mtype) & (cell["k"] <= n_max)]
                if d.empty:
                    continue
                g = d.groupby("k")["mean_auc"].agg(["mean", "std", "size"]).reset_index()
                h, = ax.plot(g["k"], g["mean"], color=colour, linestyle=style, marker=marker,
                             markersize=4.5, linewidth=1.8, zorder=4)
                ax.fill_between(g["k"], g["mean"] - g["std"].fillna(0), g["mean"] + g["std"].fillna(0),
                                color=colour, alpha=0.15, linewidth=0)
                handles.setdefault(f"{name} (mean ± SD across {g['size'].max()} models)", h)
            for mtype, name, colour, style, marker in BASELINES:
                d = (er if mtype == "expert" else
                     cell[(cell["method_type"] == mtype) & (cell["k"].isin(xs))].sort_values("k"))
                if d.empty:
                    continue
                expert = mtype == "expert"
                h, = ax.plot(d["k"], d["mean_auc"], color=colour, linestyle=style, marker=marker,
                             markersize=8 if expert else 4, linewidth=2.2 if expert else 1.6,
                             zorder=5 if expert else 3)
                ax.fill_between(d["k"], d["mean_auc"] - d["sd_auc"], d["mean_auc"] + d["sd_auc"],
                                color=colour, alpha=0.12, linewidth=0)
                handles.setdefault(f"{name} (± SD)", h)
            for _, r in er.iterrows():
                if r["label"] in ("better", "worse"):
                    ax.annotate("↑" if r["label"] == "better" else "↓", (r["k"], r["mean_auc"]),
                                textcoords="offset points", xytext=(0, 7), ha="center",
                                fontsize=11, color="#7B3FA0", fontweight="bold")
            ax.set_xlim(0.5, n_max + 0.5)
            ax.set_xticks(xs)
            ax.tick_params(labelsize=7.5)
            ax.margins(y=0.15)
            ax.axhline(0.5, color="black", linewidth=0.6, alpha=0.4)
            ax.grid(True, alpha=0.3)
            ax.set_title(f"{cancer}\n{TARGET_LABELS.get(target, target)}", fontsize=8.5)
            ax.set_ylabel("Mean AUC", fontsize=7.5, labelpad=2)
            if i == len(per_expert[who]) - 1:
                ax.set_xlabel("Number of genes k", fontsize=8)

    for j, who in enumerate(experts):
        bb = axes[0, j].get_position()
        fig.text((bb.x0 + bb.x1) / 2, bb.y1 + 0.62 / fh, who, ha="center", va="bottom",
                 fontsize=12, fontweight="bold")
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=3, fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.5, 0.42 / fh), bbox_transform=fig.transFigure)
    fig.suptitle("Expert-curated genes vs LLMs, forward selection and random\n"
                 "(↑/↓: expert list significantly better/worse than random, separate BH family)",
                 fontsize=12, fontweight="bold", y=1 - 0.08 / fh)
    return fig
