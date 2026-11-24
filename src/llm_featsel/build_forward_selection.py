"""
Build data/baselines/forward_selection.json: the data-driven reference gene lists.

For every (target, cancer type) dataset, sequential forward selection (mlxtend)
with a standardised, class-balanced logistic regression picks n_features genes by
cross-validated ROC-AUC (stratified k-fold, k = min(5, minority size), seed 42).
Genes are stored in the order they were added. Output layout:
    {target: {cancer type: [gene_1, ..., gene_n]}}
plus forward_selection_meta.json next to it: CV AUC after every step, run time per
dataset, package versions.

Slow: every step scans all ~16k genes (about 1.5 min per step on 12 cores, so
~30 min per dataset for 20 genes). It uses the full dataset, so the resulting AUCs
in phase 2b are an optimistic upper reference, not a fair competitor.
Requires the optional dependency: pip install -e .[fs]

Split runs (HPC, one job per part; see hpc/README.md): --part I --total-parts N
handles every N-th dataset (sorted by target, cancer type) and writes
<parts-dir>/part_<i>-of-<N>.json after every dataset, so a resubmitted job skips the
datasets it has finished. --merge combines the parts into the output file.

Usage:
    python -m llm_featsel.build_forward_selection [--n-features 20] [--targets PFS_STATUS ...]
    python -m llm_featsel.build_forward_selection --part 0 --total-parts 34
    python -m llm_featsel.build_forward_selection --merge [--force]
"""

import argparse
import importlib.metadata as md
import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from llm_featsel.config import display_path, load_config
from llm_featsel.data import all_datasets, load_dataset

SEED = 42


def forward_selection(X: pd.DataFrame, y: pd.Series, n: int = 20, n_jobs: int = -1):
    """(genes in selection order, CV AUC after each step); ([], []) if the minority
    class has < 2 samples."""
    from mlxtend.feature_selection import SequentialFeatureSelector as SFS

    min_class = int(y.value_counts().min())
    if min_class < 2:
        return [], []
    cv = StratifiedKFold(n_splits=min(5, min_class), shuffle=True, random_state=SEED)
    Xs = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=X.index)
    n_sel = min(n, X.shape[1])
    sfs = SFS(LogisticRegression(max_iter=10000, class_weight="balanced"),
              k_features=n_sel, forward=True, floating=False, scoring="roc_auc",
              cv=cv, n_jobs=n_jobs, verbose=0).fit(Xs, y)

    ordered, aucs = [], []
    for i in range(1, n_sel + 1):
        if i in sfs.subsets_:
            new = [g for g in sfs.subsets_[i]["feature_names"] if g not in ordered]
            if new:
                ordered.append(new[0])
                aucs.append(round(float(sfs.subsets_[i]["avg_score"]), 6))
    return ordered, aucs


def _versions() -> dict:
    out = dict(python=platform.python_version())
    for pkg in ("numpy", "pandas", "scikit-learn", "mlxtend"):
        try:
            out[pkg.replace("-", "_")] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return out


def _default_jobs() -> int:
    """All CPUs of the Slurm allocation if inside a job, else all cores."""
    return int(os.environ.get("SLURM_CPUS_PER_TASK", -1))


def _datasets(cfg: dict, targets) -> list:
    return [(t, c, p) for (t, c), p in sorted(all_datasets(cfg).items())
            if not targets or t in targets]


def build(cfg: dict, out_file: Path, datasets: list, n_features: int, n_jobs: int,
          part_info: dict = None) -> None:
    """Select genes for each dataset; persist after every dataset; skip finished ones."""
    state = json.loads(out_file.read_text()) if out_file.is_file() else {}
    genes_out = state.get("genes", {}) if part_info else state
    meta = state.get("meta", {}) if part_info else {}
    for target, cancer, path in datasets:
        done = genes_out.get(target, {}).get(cancer)
        if done is not None and len(done) >= n_features:
            print(f"--- {target} / {cancer}: done ({len(done)} genes), skipped", flush=True)
            continue
        t0 = time.time()
        df = load_dataset(path)
        genes, aucs = forward_selection(df.drop(columns=[target]), df[target], n_features, n_jobs)
        secs = round(time.time() - t0)
        print(f"--- {target} / {cancer}: n={len(df)}, {len(genes)} genes in {secs}s, "
              f"CV AUC {aucs[-1] if aucs else float('nan'):.3f}", flush=True)
        if not genes:
            continue
        genes_out.setdefault(target, {})[cancer] = genes
        meta.setdefault(target, {})[cancer] = dict(cv_auc=aucs, n_samples=len(df), seconds=secs)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        payload = (dict(**part_info, genes=genes_out, meta=meta, versions=_versions(),
                        updated=datetime.now().isoformat(timespec="seconds"))
                   if part_info else genes_out)
        tmp = out_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=4))
        tmp.replace(out_file)                      # atomic: a killed job never leaves half a file
    print(f"Saved {display_path(out_file)}")


def merge(cfg: dict, parts_dir: Path, out_file: Path, n_features: int, force: bool) -> None:
    """Combine part files into out_file (+ _meta.json); fails if anything is missing."""
    parts = [json.loads(p.read_text()) for p in sorted(parts_dir.glob("part_*-of-*.json"))]
    if not parts:
        raise FileNotFoundError(f"no parts in {display_path(parts_dir)}")
    totals = {p["total_parts"] for p in parts}
    if len(totals) != 1:
        raise ValueError(f"parts of different splits: total_parts {sorted(totals)}")
    total = totals.pop()
    missing = sorted(set(range(total)) - {p["part"] for p in parts})
    if missing:
        raise FileNotFoundError(f"missing parts {missing} of {total}")
    genes, meta = {}, {}
    for p in parts:
        for t, cs in p["genes"].items():
            genes.setdefault(t, {}).update(cs)
        for t, cs in p["meta"].items():
            meta.setdefault(t, {}).update(cs)
    expected = {(t, c) for t, c, _ in _datasets(cfg, None)}
    assigned = {tuple(d) for p in parts for d in p["datasets"]}
    have = {(t, c) for t, cs in genes.items() for c in cs}
    short = sorted((t, c) for t, cs in genes.items() for c, g in cs.items() if len(g) < n_features)
    if assigned != expected:
        raise ValueError(f"parts cover {len(assigned)} datasets, config has {len(expected)}")
    unfinished = sorted(assigned - have)
    print(f"[fs] {len(have)} datasets with genes; {len(unfinished)} without "
          f"(minority class < 2 or job not finished): {unfinished}")
    if short:
        print(f"[fs] {len(short)} lists shorter than {n_features}: {short}")
    if out_file.is_file() and not force:
        raise FileExistsError(f"{display_path(out_file)} exists; rerun with --force to replace it "
                              "(keep a copy if you want to compare with the old lists)")
    out_file.write_text(json.dumps(genes, indent=4))
    out_file.with_name(out_file.stem + "_meta.json").write_text(json.dumps(dict(
        merged=datetime.now().isoformat(timespec="seconds"), n_features=n_features, seed=SEED,
        parts=total, versions=sorted({json.dumps(p["versions"]) for p in parts}), cv_auc=meta),
        indent=2))
    print(f"Saved {display_path(out_file)} (+ _meta.json)")


def main() -> None:
    p = argparse.ArgumentParser(description="Forward-selection baseline gene lists.")
    p.add_argument("--config", default=None)
    p.add_argument("--n-features", type=int, default=20)
    p.add_argument("--targets", nargs="*", default=None, help="Subset of targets (default: all)")
    p.add_argument("--n-jobs", type=int, default=None,
                   help="Parallel processes (default: $SLURM_CPUS_PER_TASK, else all cores)")
    p.add_argument("--part", type=int, default=None, help="Run only this part (0-based)")
    p.add_argument("--total-parts", type=int, default=None)
    p.add_argument("--parts-dir", default="data/baselines/forward_selection_parts",
                   help="relative to $LLMFS_DATA_ROOT (else the repository root)")
    p.add_argument("--merge", action="store_true", help="Combine the part files")
    p.add_argument("--force", action="store_true", help="--merge: replace an existing output file")
    a = p.parse_args()
    cfg = load_config(a.config)
    out = Path(cfg["paths"]["forward_selection"])
    parts_dir = cfg["data_root"] / a.parts_dir
    n_jobs = a.n_jobs if a.n_jobs is not None else _default_jobs()

    if a.merge:
        merge(cfg, parts_dir, out, a.n_features, a.force)
    elif a.part is not None and a.total_parts is not None:
        if not 0 <= a.part < a.total_parts:
            p.error(f"--part must be in 0..{a.total_parts - 1}")
        mine = _datasets(cfg, a.targets)[a.part::a.total_parts]
        print(f"[fs] part {a.part}/{a.total_parts}: {len(mine)} datasets, n_features={a.n_features}, "
              f"n_jobs={n_jobs}", flush=True)
        build(cfg, parts_dir / f"part_{a.part:03d}-of-{a.total_parts:03d}.json", mine,
              a.n_features, n_jobs,
              part_info=dict(part=a.part, total_parts=a.total_parts, n_features=a.n_features,
                             datasets=[[t, c] for t, c, _ in mine]))
    elif (a.part is None) != (a.total_parts is None):
        p.error("--part and --total-parts go together")
    else:
        build(cfg, out, _datasets(cfg, a.targets), a.n_features, n_jobs)


if __name__ == "__main__":
    main()
