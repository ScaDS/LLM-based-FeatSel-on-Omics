"""
Cross-validated AUC of a gene set (the evaluation used for every method).

Features are standardised, the classifier is LogisticRegression (liblinear,
balanced class weights) or TabPFN, and AUC is estimated by stratified k-fold CV
with k = 3 (<50 samples), 4 (<100) or 5, capped at the minority-class size.
Binary targets use ROC-AUC, multi-class targets weighted one-vs-rest ROC-AUC.
Returns the per-fold test AUCs.
"""

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn import model_selection
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from llm_featsel.seeding import derive_seed


class InsufficientSamplesError(ValueError):
    """Minority class too small for a reliable AUC; callers skip the dataset."""


def minority_count(y: pd.Series) -> int:
    return int(y.value_counts().min())


def _classifier(name: str, random_state: Optional[int], device: str = "auto"):
    if name == "LogisticRegression":
        return LogisticRegression(l1_ratio=0, solver="liblinear", class_weight="balanced",
                                  random_state=random_state)
    if name == "TabPFN":
        from tabpfn import TabPFNClassifier
        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return TabPFNClassifier(device=device, random_state=random_state)
    raise ValueError(f"Unknown classifier {name!r}")


def cross_validated_auc(
    df:                   pd.DataFrame,
    genes:                List[str],
    target:               str,
    classifier:           str = "LogisticRegression",
    seed:                 Optional[int] = None,
    min_minority_samples: int = 3,
    device:               str = "auto",
) -> np.ndarray:
    """
    Per-fold test AUCs for predicting df[target] from df[genes].

    The CV split and the classifier's random_state are seeded from
    (seed, target, n_samples, sorted gene set), so the same evaluation always gets
    the same folds regardless of call order. Duplicate genes are dropped.

    Raises:
        InsufficientSamplesError: minority class < min_minority_samples.
    """
    target = target.upper()
    genes = sorted({g.upper() for g in genes})
    y = df[target]
    n_min = minority_count(y)
    if n_min < min_minority_samples:
        raise InsufficientSamplesError(
            f"minority class has {n_min} samples (< {min_minority_samples})")

    X = StandardScaler().fit_transform(df[genes])
    n = X.shape[0]
    rs = derive_seed(seed, "mlmodel", target, n, *genes)

    n_splits = 3 if n < 50 else 4 if n < 100 else 5
    n_splits = min(n_splits, n_min)
    cv = model_selection.StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rs)
    scoring = "roc_auc" if y.nunique() == 2 else "roc_auc_ovr_weighted"
    scores = model_selection.cross_validate(
        _classifier(classifier, rs, device), X, y, cv=cv, scoring=scoring)
    return scores["test_score"]
