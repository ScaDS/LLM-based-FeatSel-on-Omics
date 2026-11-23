"""
Loading of config/experiment.yaml.

Every relative path in the config is resolved against the repository root, so
the phases and notebooks can be run from any working directory.
"""

import os
from pathlib import Path
from typing import Optional

import yaml

DEFAULT_CONFIG = "config/experiment.yaml"


def repo_root() -> Path:
    """Repository root: $LLMFS_ROOT if set, else the first parent holding pyproject.toml."""
    env = os.environ.get("LLMFS_ROOT")
    if env:
        return Path(env).resolve()
    for parent in [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]:
        if (parent / "pyproject.toml").is_file() and (parent / "config").is_dir():
            return parent
    raise FileNotFoundError("Repository root not found; set LLMFS_ROOT.")


def display_path(path) -> str:
    """Path relative to the repository root when inside it (keeps machine-specific
    paths out of written outputs), else unchanged."""
    p = Path(path)
    try:
        return p.resolve().relative_to(repo_root()).as_posix()
    except (ValueError, FileNotFoundError):
        return str(p)


def _resolve(root: Path, value: Optional[str]) -> Optional[Path]:
    if value is None or value == "":
        return None
    p = Path(value)
    return p if p.is_absolute() else root / p


def load_config(path: Optional[str] = None) -> dict:
    """
    Load the experiment config and resolve its paths.

    path defaults to $LLMFS_CONFIG, then config/experiment.yaml (the notebooks rely
    on this, so `make figures CONFIG=...` reaches them through the environment).

    Returns the parsed YAML with cfg["paths"][*], cfg["targets"][t]["dataset_dir"]
    and cfg["targets"][t]["prompt"] turned into absolute Path objects, plus
    cfg["root"] (the repository root) and cfg["config_path"].
    """
    root = repo_root()
    cfg_path = _resolve(root, path or os.environ.get("LLMFS_CONFIG") or DEFAULT_CONFIG)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["root"] = root
    cfg["config_path"] = cfg_path
    cfg["paths"] = {k: _resolve(root, v) for k, v in cfg.get("paths", {}).items()}
    for target, t_cfg in cfg["targets"].items():
        t_cfg["dataset_dir"] = _resolve(root, t_cfg["dataset_dir"])
        t_cfg["prompt"] = _resolve(root, t_cfg["prompt"])

    _validate(cfg)
    return cfg


def _validate(cfg: dict) -> None:
    """Fail loudly at startup on config values that would silently corrupt results."""
    reps = cfg.get("inference", {}).get("nr_of_llm_repeats", 1)
    if not 1 <= int(reps) <= 10:
        raise ValueError("inference.nr_of_llm_repeats must be in 1..10 "
                         "(the repeat index is one digit of the response filename).")
    ks = [g["n_genes"] for g in cfg["gene_config"]]
    if len(ks) != len(set(ks)):
        raise ValueError(f"gene_config lists an n_genes value twice: {ks}")
    clf = cfg.get("evaluation", {}).get("classifier", "LogisticRegression")
    if clf not in ("LogisticRegression", "TabPFN"):
        raise ValueError(f"evaluation.classifier must be LogisticRegression or TabPFN, got {clf!r}")


def rag_responses(cfg: dict):
    """(directory, prompt_id) of the RAG answers that phase 2 evaluates, or None if the
    config has no inference_rag section. Mirrors phase1_inference_rag: answers live in
    paths.responses_rag_dir/<doc_scope>/<text_mode> with prompt id
    <prompt_id>-<doc_scope>-<text_mode>."""
    rag = cfg.get("inference_rag")
    root = cfg["paths"].get("responses_rag_dir")
    if not rag or root is None:
        return None
    scope, mode, base = rag["doc_scope"], rag["text_mode"], str(rag["prompt_id"])
    suffix = f"{scope}-{mode}"
    return root / scope / mode, (base if base.endswith(suffix) else f"{base}-{suffix}")


def k_grid(cfg: dict) -> list:
    """Gene counts k queried from the LLMs, ascending."""
    return sorted(g["n_genes"] for g in cfg["gene_config"])


def evaluation_dir(cfg: dict) -> Path:
    """Phase 2b output directory; one subdirectory per classifier."""
    return cfg["paths"]["evaluation_dir"] / cfg["evaluation"]["classifier"]
