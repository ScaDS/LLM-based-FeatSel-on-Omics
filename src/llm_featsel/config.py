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


def data_root() -> Path:
    """Where data/ and results/ live: $LLMFS_DATA_ROOT if set (e.g. an HPC workspace,
    while code, config and .venv stay in the repository), else the repository root."""
    env = os.environ.get("LLMFS_DATA_ROOT")
    return Path(env).expanduser().resolve() if env else repo_root()


def display_path(path) -> str:
    """Path relative to the repository root or the data root when inside one (keeps
    machine-specific paths out of written outputs), else unchanged."""
    p = Path(path)
    for base in (repo_root, data_root):
        try:
            return p.resolve().relative_to(base()).as_posix()
        except (ValueError, FileNotFoundError):
            pass
    return str(p)


def _resolve(root: Path, value: Optional[str]) -> Optional[Path]:
    if value is None or value == "":
        return None
    p = Path(value)
    return p if p.is_absolute() else root / p


def _deep_merge(base: dict, override: dict) -> dict:
    """base updated by override; nested dicts are merged, everything else replaced."""
    out = dict(base)
    for k, v in override.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read_yaml(path: Path, _seen: tuple = ()) -> dict:
    """
    Parse a config file. A file with `extends: <other.yaml>` (relative to its own
    folder) inherits that file and overrides only the keys it sets, e.g. the TabPFN
    run config changes `evaluation` and keeps everything else.
    """
    path = path.resolve()
    if path in _seen:
        raise ValueError(f"config 'extends' cycle: {[str(p) for p in _seen + (path,)]}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _deep_merge(_read_yaml(path.parent / parent, _seen + (path,)), cfg)
    return cfg


def load_config(path: Optional[str] = None) -> dict:
    """
    Load the experiment config and resolve its paths.

    path defaults to $LLMFS_CONFIG, then config/experiment.yaml (the notebooks rely
    on this, so `make figures CONFIG=...` reaches them through the environment).

    Returns the parsed YAML with cfg["paths"][*], cfg["targets"][t]["dataset_dir"]
    (resolved against data_root()) and cfg["targets"][t]["prompt"] (against the
    repository root) turned into absolute Path objects, plus cfg["root"] (the
    repository root), cfg["data_root"] and cfg["config_path"].
    """
    root = repo_root()
    cfg_path = _resolve(root, path or os.environ.get("LLMFS_CONFIG") or DEFAULT_CONFIG)
    cfg = _read_yaml(cfg_path)

    droot = data_root()
    cfg["root"] = root
    cfg["data_root"] = droot
    cfg["config_path"] = cfg_path
    cfg["paths"] = {k: _resolve(droot, v) for k, v in cfg.get("paths", {}).items()}
    for target, t_cfg in cfg["targets"].items():
        t_cfg["dataset_dir"] = _resolve(droot, t_cfg["dataset_dir"])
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
    ev = cfg.get("evaluation", {})
    clf = ev.get("classifier", "LogisticRegression")
    if clf not in ("LogisticRegression", "TabPFN"):
        raise ValueError(f"evaluation.classifier must be LogisticRegression or TabPFN, got {clf!r}")
    bad = set(ev.get("baselines", [])) - {"forward_selection", "expert"}
    if bad:
        raise ValueError(f"evaluation.baselines may contain forward_selection and expert, got {sorted(bad)}")
    src = ev.get("forward_selection_from")
    if src is not None:
        if src not in ("LogisticRegression", "TabPFN") or src == clf:
            raise ValueError("evaluation.forward_selection_from must name another classifier "
                             f"(LogisticRegression | TabPFN), got {src!r}")
        if "forward_selection" in ev.get("baselines", []):
            raise ValueError("evaluation.forward_selection_from is only for runs without the "
                             "forward_selection baseline")
    if int(ev.get("tabpfn_workers", 1)) < 1:
        raise ValueError("evaluation.tabpfn_workers must be >= 1")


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
