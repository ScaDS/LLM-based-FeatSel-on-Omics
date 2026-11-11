"""
Build data/baselines/forward_selection.json: the data-driven reference gene lists.

For every (target, cancer type) dataset, sequential forward selection (mlxtend)
with a standardised, class-balanced logistic regression picks n_features genes by
cross-validated ROC-AUC (stratified k-fold, k = min(5, minority size), seed 42).
Genes are stored in the order they were added. Output layout:
    {target: {cancer type: [gene_1, ..., gene_n]}}

This is slow (hours on all cores; every step scans all ~16k genes). It uses the
full dataset, so the resulting AUCs in phase 2b are an optimistic upper reference,
not a fair competitor. Requires the optional dependency: pip install -e .[fs]

Usage:
    python -m llm_featsel.build_forward_selection [--config ...] [--n-features 10]
        [--targets PFS_STATUS ...] [--n-jobs -1]
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from llm_featsel.config import display_path, load_config
from llm_featsel.data import list_datasets, load_dataset


def forward_selection(X: pd.DataFrame, y: pd.Series, n: int = 10, n_jobs: int = -1) -> list:
    """Genes in selection order; [] if the minority class has < 2 samples."""
    from mlxtend.feature_selection import SequentialFeatureSelector as SFS

    min_class = int(y.value_counts().min())
    if min_class < 2:
        return []
    cv = StratifiedKFold(n_splits=min(5, min_class), shuffle=True, random_state=42)
    Xs = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=X.index)
    n_sel = min(n, X.shape[1])
    sfs = SFS(LogisticRegression(max_iter=10000, class_weight="balanced"),
              k_features=n_sel, forward=True, floating=False, scoring="roc_auc",
              cv=cv, n_jobs=n_jobs, verbose=1).fit(Xs, y)

    ordered = []
    for i in range(1, n_sel + 1):
        if i in sfs.subsets_:
            new = set(sfs.subsets_[i]["feature_names"]) - set(ordered)
            if new:
                ordered.append(next(iter(new)))
    return ordered


def main() -> None:
    p = argparse.ArgumentParser(description="Forward-selection baseline gene lists.")
    p.add_argument("--config", default=None)
    p.add_argument("--n-features", type=int, default=10)
    p.add_argument("--targets", nargs="*", default=None, help="Subset of targets (default: all)")
    p.add_argument("--n-jobs", type=int, default=-1)
    a = p.parse_args()
    cfg = load_config(a.config)
    out = Path(cfg["paths"]["forward_selection"])

    result = json.loads(out.read_text()) if out.is_file() else {}
    for target, t_cfg in cfg["targets"].items():
        if a.targets and target not in a.targets:
            continue
        for cancer, path in list_datasets(t_cfg["dataset_dir"]).items():
            print(f"--- {target} / {cancer}")
            df = load_dataset(path)
            genes = forward_selection(df.drop(columns=[target]), df[target],
                                      a.n_features, a.n_jobs)
            if genes:
                result.setdefault(target, {})[cancer] = genes
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(result, indent=4))      # persist after every dataset
    print(f"Saved {display_path(out)}")


if __name__ == "__main__":
    main()
