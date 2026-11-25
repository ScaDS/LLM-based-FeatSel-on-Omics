"""
Build data/baselines/forward_selection.json: the data-driven reference gene lists.

For every (target, cancer type) dataset, sequential forward selection (mlxtend)
with a standardised, class-balanced logistic regression picks n_features genes by
cross-validated ROC-AUC (stratified k-fold, k = min(5, minority size), seed 42).
Genes are stored in the order they were added. Output layout:
    {target: {cancer type: [gene_1, ..., gene_n]}}
plus forward_selection_meta.json next to it: CV AUC after every step per dataset.

Slow: every step scans all ~16k genes (about 30 min per dataset for 20 genes on
12 cores; the paper's lists were computed in parallel jobs, one dataset each). It
uses the full dataset, so the resulting AUCs in phase 2b are an optimistic upper
reference, not a fair competitor. Requires the optional dependency: pip install -e .[fs]

Usage:
    python -m llm_featsel.build_forward_selection [--config ...] [--n-features 20]
        [--targets PFS_STATUS ...] [--n-jobs -1]
"""

import argparse
import importlib.metadata as md
import json
import platform
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from llm_featsel.config import display_path, load_config
from llm_featsel.data import list_datasets, load_dataset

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
              cv=cv, n_jobs=n_jobs, verbose=1).fit(Xs, y)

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


def main() -> None:
    p = argparse.ArgumentParser(description="Forward-selection baseline gene lists.")
    p.add_argument("--config", default=None)
    p.add_argument("--n-features", type=int, default=20)
    p.add_argument("--targets", nargs="*", default=None, help="Subset of targets (default: all)")
    p.add_argument("--n-jobs", type=int, default=-1)
    a = p.parse_args()
    cfg = load_config(a.config)
    out = Path(cfg["paths"]["forward_selection"])
    meta_file = out.with_name(out.stem + "_meta.json")

    result = json.loads(out.read_text()) if out.is_file() else {}
    meta = json.loads(meta_file.read_text()) if meta_file.is_file() else {}
    meta.update(n_features=a.n_features, seed=SEED, versions=_versions())
    for target, t_cfg in cfg["targets"].items():
        if a.targets and target not in a.targets:
            continue
        for cancer, path in list_datasets(t_cfg["dataset_dir"]).items():
            print(f"--- {target} / {cancer}")
            df = load_dataset(path)
            genes, aucs = forward_selection(df.drop(columns=[target]), df[target],
                                            a.n_features, a.n_jobs)
            if genes:
                result.setdefault(target, {})[cancer] = genes
                meta.setdefault("cv_auc", {}).setdefault(target, {})[cancer] = dict(
                    cv_auc=aucs, n_samples=len(df))
                meta["updated"] = datetime.now().isoformat(timespec="seconds")
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(result, indent=4))      # persist after every dataset
                meta_file.write_text(json.dumps(meta, indent=2))
    print(f"Saved {display_path(out)}")


if __name__ == "__main__":
    main()
