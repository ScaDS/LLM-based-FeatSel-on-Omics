"""
Phase 2b: ML evaluation of gene selections.

For every (target, cancer type) dataset, the same cross-validation
(llm_featsel.ml.cross_validated_auc) is run on four kinds of gene sets:

  llm                one per (model, k, repeat): the first k genes of the LLM list
                     that are dataset columns, after optional HGNC symbol resolution
  rag                the same for the RAG answers (method "<model>__rag")
  random             nr_of_random_repeats random draws per k (the null)
  forward_selection  first k genes of the precomputed forward-selection list,
                     k = 1 .. list length (data-driven upper reference)
  expert             first k available genes of a hand-curated list,
                     k = 1 .. number of available genes (only a few problems).
                     A problem may have lists from several experts; each is
                     evaluated on its own (method = expert name, e.g. "Expert1")

Random draws cover every k any method uses, so all methods share one null.
Each method is compared against random at the same (target, cancer, k):
z = (mean AUC - mean random AUC) / sd random AUC, two-sided Mann-Whitney U on the
pooled fold AUCs, Benjamini-Hochberg within each method family (all LLMs
jointly; all RAG runs jointly; forward selection; expert).

Outputs (paths.evaluation_dir/<classifier>/):
    scores.parquet     one row per (method, target, cancer, k, repeat, fold)
    summary.csv        one row per (method, target, cancer, k) with mean/sd AUC,
                       random mean/sd, z, p, q, label (better / equal / worse)
    skipped_cells.csv  datasets skipped (missing file, minority class too small)
    run_info.json      settings, package versions, timing

Split runs (HPC, one job per part; see hpc/README.md):
    parts/part_<i>-of-<N>.{parquet,json}   fold scores and metadata of one part;
                       --merge checks that all parts are present and writes the
                       outputs above (statistics need all datasets together)

Usage:
    python -m llm_featsel.phase2b_ml_evaluation [--config ...] [--n-jobs N]
    python -m llm_featsel.phase2b_ml_evaluation --part I --total-parts N [--config ...]
    python -m llm_featsel.phase2b_ml_evaluation --merge [--config ...]
"""

import argparse
import json
import platform
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import false_discovery_control, mannwhitneyu

from llm_featsel.config import display_path, evaluation_dir, k_grid, load_config
from llm_featsel.data import all_datasets, cancer_key, load_dataset
from llm_featsel.hgnc import cached_hgnc, resolve_gene_list
from llm_featsel.ml import InsufficientSamplesError, cross_validated_auc, minority_count
from llm_featsel.models import is_rag
from llm_featsel.responses import load_responses
from llm_featsel.seeding import derive_seed

RANDOM, LLM, RAG, FS, EXPERT = "random", "llm", "rag", "forward_selection", "expert"


# ---------------------------------------------------------------------------
# Baseline inputs
# ---------------------------------------------------------------------------

def load_forward_selection(path: Optional[Path]) -> Dict[tuple, List[str]]:
    """{(target, cancer_key): ranked genes} from {target: {cancer: [genes]}}."""
    if not path or not Path(path).is_file():
        print(f"[2b] No forward-selection file at {display_path(path)}; skipping that baseline.")
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for target, cancers in raw.items():
        for cancer, genes in cancers.items():
            out[(target.upper(), cancer_key(cancer))] = [g.strip().upper() for g in genes]
    return out


def load_expert_selections(path: Optional[Path]) -> Dict[tuple, List[dict]]:
    """
    {(target, cancer_key): [{"expert", "genes" (ranked, upper-case)}, ...]} from
    {target: {cancer: entry or [entry, ...]}} with
    entry = {"expert": str, "genes": [{"rank", "symbol", "rationale"}]}.
    A cancer type holds a single entry or a list of entries (one per expert).
    Malformed entries raise: a configured file must not be skipped silently.
    """
    if not path or not Path(path).is_file():
        print(f"[2b] No expert file at {display_path(path)}; skipping that baseline.")
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for target, cancers in raw.items():
        for cancer, entries in cancers.items():
            entries = entries if isinstance(entries, list) else [entries]
            parsed = []
            for entry in entries:
                name = entry.get("expert")
                if not name or not entry.get("genes"):
                    raise ValueError(f"Expert list {target}/{cancer} needs 'expert' and 'genes'")
                genes = sorted(entry["genes"], key=lambda g: int(g["rank"]))
                symbols = [str(g["symbol"]).strip().upper() for g in genes]
                dupes = [s for s, c in Counter(symbols).items() if c > 1]
                if dupes:
                    raise ValueError(f"Expert list {target}/{cancer}/{name} has duplicate symbols {dupes}")
                parsed.append(dict(expert=name, genes=symbols))
            twice = [e for e, c in Counter(p["expert"] for p in parsed).items() if c > 1]
            if twice:
                raise ValueError(f"Expert(s) {twice} listed more than once for {target}/{cancer}")
            out[(target.upper().replace("-", "_"), cancer_key(cancer))] = parsed
    return out


# ---------------------------------------------------------------------------
# One dataset
# ---------------------------------------------------------------------------

def evaluate_cell(target: str, cancer: str, path: str, llm_lists: List[dict],
                  fs_genes: Optional[List[str]], experts: Optional[List[dict]],
                  ks: List[int], ev: dict, hgnc_path: Optional[str]) -> dict:
    """
    All evaluations for one (target, cancer) dataset. Runs in a worker process.

    Returns {"rows": [...], "skip": reason or None}.
    """
    df = load_dataset(Path(path))
    tgt = target.upper()
    if tgt not in df.columns:
        return dict(rows=[], skip=f"target column {tgt} missing")
    min_min = ev["min_minority_samples"]
    if minority_count(df[tgt]) < min_min:
        return dict(rows=[], skip=f"minority class < {min_min}")

    cols = [c for c in df.columns if c != tgt]
    colset = set(cols)
    hgnc = cached_hgnc(hgnc_path) if (hgnc_path and ev.get("resolve_gene_symbols", True)) else None
    seed, clf, device = ev["seed"], ev["classifier"], ev.get("tabpfn_device", "auto")
    ckey = cancer_key(cancer)
    rows = []
    # Folds and classifier seed depend only on the gene set (see cross_validated_auc),
    # so an identical set (e.g. the same k=1 gene from several answers) gets identical
    # scores; it is evaluated once per dataset. With TabPFN this saves ~20 % of fits.
    cache: Dict[tuple, Optional[np.ndarray]] = {}

    def run(method, mtype, k, repeat, genes, **extra):
        key = tuple(sorted({g.upper() for g in genes}))
        if key not in cache:
            try:
                cache[key] = cross_validated_auc(df, genes, tgt, clf, seed, min_min, device)
            except InsufficientSamplesError:
                cache[key] = None
        aucs = cache[key]
        if aucs is None:
            return
        for fold, auc in enumerate(aucs):
            rows.append(dict(method=method, method_type=mtype, target=target,
                             cancer_type=cancer, k=k, repeat=repeat, fold=fold,
                             auc=float(auc), n_genes_used=len(set(genes)), **extra))

    # LLM selections
    for item in llm_lists:
        genes, _pairs = resolve_gene_list(item["genes"], hgnc, colset)
        available = [g for g in genes if g in colset]
        n_missing = sum(1 for g in genes if g not in colset)
        if not available:
            continue
        run(item["model"], RAG if is_rag(item["model"]) else LLM, item["k"], item["repeat"],
            available[: item["k"]],
            n_missing=n_missing)

    # Forward selection (no symbol resolution: the genes come from the dataset itself)
    fs_ks = []
    if fs_genes:
        for k in range(1, len(fs_genes) + 1):
            sel = [g for g in fs_genes[:k] if g in colset]
            if sel:
                run(FS, FS, k, 0, sel)
                fs_ks.append(k)

    # Experts, one list each: drop symbols that are not columns (after resolution);
    # genes below move up. All experts of a problem share the random null below.
    ex_ks = []
    for expert in experts or []:
        genes, _pairs = resolve_gene_list(expert["genes"], hgnc, colset)
        available = [g for g in genes if g in colset]
        for k in range(1, len(available) + 1):
            run(expert["expert"], EXPERT, k, 0, available[:k],
                n_missing=len(expert["genes"]) - len(available))
            ex_ks.append(k)

    # Random null for every k used by any method
    gene_pool = sorted(cols)
    for k in sorted(set(ks) | set(fs_ks) | set(ex_ks)):
        for draw in range(ev["nr_of_random_repeats"]):
            rng = random.Random(derive_seed(seed, "random_genes", tgt, ckey, k, draw))
            run(RANDOM, RANDOM, k, draw, rng.sample(gene_pool, k))

    return dict(rows=rows, skip=None, n_evaluations=len(cache))


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def summarise(scores: pd.DataFrame, fdr: float) -> pd.DataFrame:
    keys = ["method", "method_type", "target", "cancer_type", "k"]
    g = scores.groupby(keys)["auc"]
    summary = pd.DataFrame({
        "mean_auc": g.mean(),
        "sd_auc":   g.apply(lambda s: float(np.std(s.to_numpy()))),
        "n_scores": g.size(),
        "n_repeats": scores.groupby(keys)["repeat"].nunique(),
    }).reset_index()
    if "n_missing" in scores:
        summary = summary.merge(
            scores.groupby(keys)["n_missing"].mean().rename("mean_n_missing").reset_index(),
            on=keys, how="left")

    rnd = summary[summary["method_type"] == RANDOM].set_index(["target", "cancer_type", "k"])
    rnd_scores = {key: s.dropna().to_numpy() for key, s in
                  scores[scores["method_type"] == RANDOM].groupby(["target", "cancer_type", "k"])["auc"]}
    all_scores = {key: s.dropna().to_numpy() for key, s in scores.groupby(keys)["auc"]}

    summary["random_mean_auc"] = np.nan
    summary["random_sd_auc"] = np.nan
    summary["z"] = np.nan
    summary["p"] = np.nan
    for i, r in summary.iterrows():
        if r["method_type"] == RANDOM:
            continue
        cell = (r["target"], r["cancer_type"], r["k"])
        if cell not in rnd.index:
            continue
        rm, rs = rnd.loc[cell, "mean_auc"], rnd.loc[cell, "sd_auc"]
        summary.at[i, "random_mean_auc"] = rm
        summary.at[i, "random_sd_auc"] = rs
        if rs and not np.isnan(rs):
            summary.at[i, "z"] = (r["mean_auc"] - rm) / rs
        a = all_scores[tuple(r[c] for c in keys)]
        b = rnd_scores.get(cell, np.array([]))
        if len(a) >= 3 and len(b) >= 3:
            summary.at[i, "p"] = mannwhitneyu(a, b, alternative="two-sided").pvalue

    summary["q"] = np.nan
    summary["label"] = None
    for mtype in (LLM, RAG, FS, EXPERT):
        idx = summary.index[(summary["method_type"] == mtype) & summary["p"].notna()]
        if len(idx) == 0:
            continue
        q = false_discovery_control(summary.loc[idx, "p"].to_numpy(), method="bh")
        summary.loc[idx, "q"] = q
        better = summary.loc[idx, "mean_auc"] > summary.loc[idx, "random_mean_auc"]
        summary.loc[idx, "label"] = np.where(q <= fdr, np.where(better, "better", "worse"), "equal")
        n = summary.loc[idx, "label"].value_counts().to_dict()
        print(f"[2b] {mtype:<18} BH family of {len(idx):>5} tests: {n}")
    return summary


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build_tasks(cfg: dict):
    """One task per dataset, sorted by (target, cancer type), plus the cells with
    LLM answers but no dataset file. Baselines not in evaluation.baselines are left out."""
    ev = cfg["evaluation"]
    baselines = set(ev.get("baselines", [FS, EXPERT]))
    _responses, selections = load_responses(cfg, max_repeats=ev.get("max_repeats"))
    sel = selections.sort_values(["response_id", "position"])
    lists = (sel.groupby(["response_id", "model", "target", "cancer_type", "k", "repeat"])["symbol"]
                .apply(list).reset_index())
    fs = load_forward_selection(cfg["paths"].get("forward_selection")) if FS in baselines else {}
    ex = load_expert_selections(cfg["paths"].get("expert_selections")) if EXPERT in baselines else {}
    ks = k_grid(cfg)

    tasks, skipped = [], []
    datasets = all_datasets(cfg)
    by_cell = {key: grp for key, grp in lists.groupby(["target", "cancer_type"])}
    for (target, cancer), path in sorted(datasets.items()):
        grp = by_cell.get((target, cancer))
        llm_lists = [] if grp is None else [
            dict(model=r.model, k=int(r.k), repeat=int(r.repeat), genes=r.symbol)
            for r in grp.itertuples(index=False)]
        tasks.append(dict(target=target, cancer=cancer, path=str(path), llm_lists=llm_lists,
                          fs_genes=fs.get((target, cancer_key(cancer))),
                          experts=ex.get((target, cancer_key(cancer))), ks=ks))
    for (target, cancer) in sorted(set(by_cell) - set(datasets)):
        skipped.append(dict(target=target, cancer_type=cancer, reason="no dataset file"))
    return tasks, skipped


def part_of(tasks: List[dict], part: int, total_parts: int) -> List[dict]:
    """Round-robin share of the (sorted) datasets for one job of a split run."""
    if not 0 <= part < total_parts:
        raise ValueError(f"--part must be in 0..{total_parts - 1}, got {part}")
    return tasks[part::total_parts]


def _versions() -> dict:
    import importlib.metadata as md
    out = dict(python=platform.python_version())
    for pkg in ("numpy", "pandas", "scikit-learn", "scipy", "torch", "tabpfn"):
        try:
            out[pkg.replace("-", "_")] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return out


def _evaluate(cfg: dict, tasks: List[dict], n_jobs: Optional[int]):
    """Run evaluate_cell over tasks. Returns (fold-score rows, skipped cells, n evaluations)."""
    ev = dict(cfg["evaluation"])
    if n_jobs is None:     # TabPFN: processes sharing one GPU; else CPU processes
        n_jobs = int(ev.get("tabpfn_workers", 1)) if ev["classifier"] == "TabPFN" else ev.get("n_jobs", -1)
    hgnc_path = str(cfg["paths"]["hgnc"]) if cfg["paths"].get("hgnc") else None
    print(f"[2b] {len(tasks)} datasets, classifier={ev['classifier']}, seed={ev['seed']}, "
          f"baselines={ev.get('baselines', [FS, EXPERT])}, n_jobs={n_jobs}", flush=True)
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(evaluate_cell)(**t, ev=ev, hgnc_path=hgnc_path) for t in tasks)
    rows, skipped, n_eval = [], [], 0
    for t, res in zip(tasks, results):
        rows += res["rows"]
        n_eval += res.get("n_evaluations", 0)
        if res["skip"]:
            skipped.append(dict(target=t["target"], cancer_type=t["cancer"], reason=res["skip"]))
    return rows, skipped, n_eval


def _finalize(cfg: dict, scores: pd.DataFrame, skipped: List[dict], extra_info: dict) -> None:
    """Write scores, skipped cells, summary (z, p, BH q) and run_info."""
    ev = dict(cfg["evaluation"])
    out = evaluation_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out / "scores.parquet", index=False)
    pd.DataFrame(skipped, columns=["target", "cancer_type", "reason"]).to_csv(
        out / "skipped_cells.csv", index=False)
    summary = summarise(scores, ev["fdr"])
    summary.to_csv(out / "summary.csv", index=False)
    (out / "run_info.json").write_text(json.dumps(dict(
        finished=datetime.now().isoformat(timespec="seconds"),
        config=display_path(cfg["config_path"]), evaluation=ev, **_versions(), **extra_info,
    ), indent=2, default=str))
    print(f"[2b] Done. Outputs in {display_path(out)}")


def run(cfg: dict, n_jobs: Optional[int] = None, part: Optional[int] = None,
        total_parts: Optional[int] = None) -> None:
    """
    Whole run (part=None): evaluate every dataset and write the outputs.
    Split run: evaluate only this part's datasets and write
    <evaluation_dir>/parts/part_<i>-of-<N>.{parquet,json}; `merge` combines the parts.
    """
    tasks, skipped = build_tasks(cfg)
    t0 = time.time()
    if part is None:
        rows, skip, n_eval = _evaluate(cfg, tasks, n_jobs)
        scores = pd.DataFrame(rows)
        print(f"[2b] {len(scores):,} fold scores ({n_eval:,} distinct evaluations) in "
              f"{time.time() - t0:.0f}s; {len(skipped) + len(skip)} cells skipped.")
        _finalize(cfg, scores, skipped + skip, dict(seconds=round(time.time() - t0)))
        return

    mine = part_of(tasks, part, total_parts)
    rows, skip, n_eval = _evaluate(cfg, mine, n_jobs)
    pdir = evaluation_dir(cfg) / "parts"
    pdir.mkdir(parents=True, exist_ok=True)
    stem = pdir / f"part_{part:03d}-of-{total_parts:03d}"
    pd.DataFrame(rows).to_parquet(stem.with_suffix(".parquet"), index=False)
    stem.with_suffix(".json").write_text(json.dumps(dict(
        part=part, total_parts=total_parts, finished=datetime.now().isoformat(timespec="seconds"),
        seconds=round(time.time() - t0), n_fold_scores=len(rows), n_evaluations=n_eval,
        datasets=[[t["target"], t["cancer"]] for t in mine], skipped=skip,
        config=display_path(cfg["config_path"]), **_versions(),
    ), indent=2))
    print(f"[2b] part {part}/{total_parts}: {len(rows):,} fold scores ({n_eval:,} distinct "
          f"evaluations) in {time.time() - t0:.0f}s -> {display_path(stem)}.parquet")


def merge(cfg: dict) -> None:
    """Combine the parts of a split run; fails if a part is missing or incomplete."""
    pdir = evaluation_dir(cfg) / "parts"
    infos = [json.loads(p.read_text()) for p in sorted(pdir.glob("part_*-of-*.json"))]
    if not infos:
        raise FileNotFoundError(f"no parts in {display_path(pdir)}")
    totals = {i["total_parts"] for i in infos}
    if len(totals) != 1:
        raise ValueError(f"parts of different splits in {display_path(pdir)}: total_parts {sorted(totals)}")
    total = totals.pop()
    missing = sorted(set(range(total)) - {i["part"] for i in infos})
    if missing:
        raise FileNotFoundError(f"missing parts {missing} of {total} in {display_path(pdir)}")
    tasks, skipped = build_tasks(cfg)
    expected = {(t["target"], t["cancer"]) for t in tasks}
    covered = [tuple(d) for i in infos for d in i["datasets"]]
    if sorted(covered) != sorted(expected):
        raise ValueError("parts do not cover the configured datasets exactly once "
                         f"(missing {sorted(expected - set(covered))[:5]}, "
                         f"extra/duplicate {len(covered) - len(set(covered) & expected)})")
    scores = pd.concat([pd.read_parquet(pdir / f"part_{i['part']:03d}-of-{total:03d}.parquet")
                        for i in sorted(infos, key=lambda i: i["part"])], ignore_index=True)
    skipped += [s for i in infos for s in i["skipped"]]
    print(f"[2b] merged {total} parts: {len(scores):,} fold scores, {len(skipped)} cells skipped.")
    _finalize(cfg, scores, skipped, dict(
        parts=total, seconds_per_part=[i["seconds"] for i in sorted(infos, key=lambda i: i["part"])],
        n_evaluations=sum(i["n_evaluations"] for i in infos),
        part_versions=sorted({json.dumps({k: i.get(k) for k in ("python", "torch", "tabpfn")})
                              for i in infos})))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default=None, help="Path to experiment YAML")
    p.add_argument("--n-jobs", type=int, default=None,
                   help="Override evaluation.n_jobs (TabPFN: evaluation.tabpfn_workers)")
    p.add_argument("--part", type=int, default=None, help="Evaluate only this part (0-based) of a split run")
    p.add_argument("--total-parts", type=int, default=None, help="Number of parts of a split run")
    p.add_argument("--merge", action="store_true", help="Combine the parts of a split run")
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.merge:
        merge(cfg)
    elif (args.part is None) != (args.total_parts is None):
        p.error("--part and --total-parts go together")
    else:
        run(cfg, args.n_jobs, args.part, args.total_parts)


if __name__ == "__main__":
    main()
