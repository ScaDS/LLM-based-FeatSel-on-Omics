"""
Model registry: display labels, families, parameter counts and the fixed plotting order.

Keys are model tokens as they appear in response filenames: the provider model id
after the last "/", with every non-alphanumeric character removed
(e.g. "google/gemma-4-31B-it" -> "gemma431Bit"). A new model only needs
an entry here to get a label, a colour family and a place in every figure.

params_b is the total parameter count in billions (None for closed models, which
are left out of the size-scaling figures and ordered by closed_rank instead).
"""

import re
from typing import Dict, Iterable, List, Optional, Tuple

MODELS: Dict[str, dict] = {
    # token                      label                  family      params_b  size label
    # Gemma 4: E2B/E4B totals include per-layer embeddings; 26B-A4B is MoE (3.8B active)
    "gemma4e2b":                 dict(label="Gemma 4 E2B",         family="gemma",    params_b=5.1,   size_label="Gemma 4 E2B (5.1B)"),
    "gemma4e4b":                 dict(label="Gemma 4 E4B",         family="gemma",    params_b=8.0,   size_label="Gemma 4 E4B (8B)"),
    # Planned: Gemma 4 12B. The key must equal the filename token, i.e. model_token() of the
    # provider id ("gemma4:12b" -> "gemma412b", "google/gemma-4-12B-it" -> "gemma412Bit").
    # "gemma412b":               dict(label="Gemma 4 12B",         family="gemma",    params_b=12,    size_label="Gemma 4 12B"),
    "gemma426BA4Bit":            dict(label="Gemma 4 26B-A4B",     family="gemma",    params_b=25.2,  size_label="Gemma 4 26B-A4B"),
    "gemma431Bit":               dict(label="Gemma 4 31B",         family="gemma",    params_b=30.7,  size_label="Gemma 4 31B"),
    "Qwen3827B":                 dict(label="Qwen 3.8 27B",        family="qwen",     params_b=27,    size_label="Qwen 3.8 27B"),
    "GLM53Flash":                dict(label="GLM 5.3 Flash",       family="glm",      params_b=320,   size_label="GLM 5.3 Flash (320B)"),
    "MiniMaxM3":                 dict(label="MiniMax M3",          family="minimax",  params_b=428,   size_label="MiniMax M3 (428B)"),
    "DeepSeekV41Flash":          dict(label="DeepSeek V4.1 Flash", family="deepseek", params_b=748,   size_label="DeepSeek V4.1 Flash (748B)"),
    "gemini31propreview":        dict(label="Gemini 3.1 Pro",      family="gemini",   params_b=None,  closed_rank=2),
    # RAG condition of the same model (token + "__rag"). Exact keys, so
    # canonical_token does not fold them back onto the parametric run.
    # Only the with-rag figure set contains these tokens.
    "gemma426BA4Bit__rag":       dict(label="Gemma 4 26B-A4B (RAG)",     family="gemma",    params_b=25.2,  size_label="Gemma 4 26B-A4B (RAG)"),
    "Qwen3827B__rag":            dict(label="Qwen 3.8 27B (RAG)",        family="qwen",     params_b=27,    size_label="Qwen 3.8 27B (RAG)"),
    "GLM53Flash__rag":           dict(label="GLM 5.3 Flash (RAG)",       family="glm",      params_b=320,   size_label="GLM 5.3 Flash (RAG)"),
    "DeepSeekV41Flash__rag":     dict(label="DeepSeek V4.1 Flash (RAG)", family="deepseek", params_b=748,   size_label="DeepSeek V4.1 Flash (RAG)"),
}

# Family blocks in plotting order (closed models last); legend name and HLS hue.
FAMILIES: Dict[str, Tuple[str, float]] = {
    "gemma":    ("Gemma 4",  0.36),
    "qwen":     ("Qwen",     0.78),
    "glm":      ("GLM",      0.97),
    "minimax":  ("MiniMax",  0.49),
    "deepseek": ("DeepSeek", 0.14),
    "gemini":   ("Gemini",   0.00),
}


def model_token(model_name: str) -> str:
    """Provider model id -> filename token (drop provider prefix, strip non-alphanumerics)."""
    return re.sub(r"[^a-zA-Z0-9]", "", model_name.split("/")[-1])


def canonical_token(token: str) -> str:
    """Map date-suffixed variants (gemini31propreview20260219) onto their registry key."""
    if token in MODELS:
        return token
    for key in MODELS:
        if token.startswith(key):
            return key
    return token


def info(token: str) -> dict:
    return MODELS.get(canonical_token(token), {})


def label(token: str) -> str:
    return info(token).get("label", token)


def family(token: str) -> str:
    return info(token).get("family", "")


def params_b(token: str) -> Optional[float]:
    return info(token).get("params_b")


def sort_key(token: str) -> Tuple[int, float, str]:
    """Family block first, then ascending size (closed models by closed_rank)."""
    fams = list(FAMILIES)
    fam = family(token)
    m = info(token)
    size = m.get("params_b") or m.get("closed_rank") or float("inf")
    return (fams.index(fam) if fam in fams else len(fams), float(size), token)


def sort_models(tokens: Iterable[str]) -> List[str]:
    return sorted(set(tokens), key=sort_key)
