"""
TCGA dataset access.

Layout: one file per cancer type in each target's dataset_dir
(<Cancer_Type>.parquet, also .csv / .tsv), holding gene-expression columns plus
the target column. The cancer-type label is the file stem with "_" -> " ".
Column names are upper-cased on load; every gene-symbol comparison in this
package is done in upper case.

Cancer types are joined across sources (response filenames, forward-selection
and expert JSONs, PubMed table) on cancer_key(), never on the raw string:
response filenames spell "Non Small Cell Lung Cancer" where the dataset file
says "Non-Small Cell Lung Cancer".
"""

import re
from pathlib import Path
from typing import Dict, List

import pandas as pd

DATA_SUFFIXES = (".parquet", ".csv", ".tsv", ".txt")


def cancer_key(name: str) -> str:
    """Case- and separator-insensitive cancer-type key."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def cancer_label(path: Path) -> str:
    return Path(path).stem.replace("_", " ")


def list_datasets(dataset_dir: Path) -> Dict[str, Path]:
    """{cancer-type label: file path}, sorted by label."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    files = [p for p in dataset_dir.iterdir() if p.suffix in DATA_SUFFIXES]
    if not files:
        raise FileNotFoundError(f"No dataset files in {dataset_dir}")
    return dict(sorted((cancer_label(p), p) for p in files))


def all_datasets(cfg: dict) -> Dict[tuple, Path]:
    """{(target, cancer label): path} over every configured target."""
    out = {}
    for target, t_cfg in cfg["targets"].items():
        for cancer, path in list_datasets(t_cfg["dataset_dir"]).items():
            out[(target, cancer)] = path
    return out


def cancer_names(cfg: dict) -> Dict[str, str]:
    """{cancer_key: canonical label} from the dataset files (the canonical spelling)."""
    return {cancer_key(c): c for (_t, c) in all_datasets(cfg)}


def load_dataset(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(path, sep="\t")
    df.columns = df.columns.str.upper()
    return df


def gene_columns(path: Path, target: str) -> List[str]:
    """Upper-case gene columns (target excluded) without loading the data (parquet schema)."""
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        cols = pq.read_schema(path).names
    else:
        cols = list(load_dataset(path).columns)
    target = target.upper()
    return [c.upper() for c in cols if c.upper() != target and not c.startswith("__")]
