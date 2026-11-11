"""
Model registry: display labels, families, parameter counts and the fixed plotting order.

Keys are model tokens as they appear in response filenames: the provider model id
after the last "/", with every non-alphanumeric character removed
(e.g. "mistralai/ministral-8b-2512" -> "ministral8b2512"). A new model only needs
an entry here to get a label, a colour family and a place in every figure.

params_b is the total parameter count in billions (None for closed models, which
are left out of the size-scaling figures and ordered by closed_rank instead).
"""

import re
from typing import Dict, Iterable, List, Optional, Tuple

MODELS: Dict[str, dict] = {
    # token                      label                  family      params_b  size label
    "ministral3b2512":           dict(label="Ministral 3B",        family="mistral",  params_b=3,     size_label="Ministral 3B"),
    "ministral8b2512":           dict(label="Ministral 8B",        family="mistral",  params_b=8,     size_label="Ministral 8B"),
    "ministral14b2512":          dict(label="Ministral 14B",       family="mistral",  params_b=14,    size_label="Ministral 14B"),
    "mistralsmall3224binstruct": dict(label="Mistral Small 3.2",   family="mistral",  params_b=24,    size_label="Mistral Small 3.2 (24B)"),
    "mistrallarge2512":          dict(label="Mistral Large 3",     family="mistral",  params_b=675,   size_label="Mistral Large 3 (675B)"),
    # Gemma 4: E2B/E4B totals include per-layer embeddings; 26B-A4B is MoE (3.8B active)
    "gemma4e2b":                 dict(label="Gemma 4 E2B",         family="gemma",    params_b=5.1,   size_label="Gemma 4 E2B (5.1B)"),
    "gemma4e4b":                 dict(label="Gemma 4 E4B",         family="gemma",    params_b=8.0,   size_label="Gemma 4 E4B (8B)"),
    "gemma426BA4Bit":            dict(label="Gemma 4 26B-A4B",     family="gemma",    params_b=25.2,  size_label="Gemma 4 26B-A4B"),
    "gemma431Bit":               dict(label="Gemma 4 31B",         family="gemma",    params_b=30.7,  size_label="Gemma 4 31B"),
    "Llama3370BInstruct":        dict(label="Llama 3.3 70B",       family="llama",    params_b=70,    size_label="Llama 3.3 70B"),
    "Qwen3827B":                 dict(label="Qwen 3.8 27B",        family="qwen",     params_b=27,    size_label="Qwen 3.8 27B"),
    "GLM53Flash":                dict(label="GLM 5.3 Flash",       family="glm",      params_b=320,   size_label="GLM 5.3 Flash (320B)"),
    "MiniMaxM3":                 dict(label="MiniMax M3",          family="minimax",  params_b=428,   size_label="MiniMax M3 (428B)"),
    "DeepSeekV41Flash":          dict(label="DeepSeek V4.1 Flash", family="deepseek", params_b=748,   size_label="DeepSeek V4.1 Flash (748B)"),
    "gemini3flashpreview":       dict(label="Gemini 3 Flash",      family="gemini",   params_b=None,  closed_rank=1),
    "gemini31propreview":        dict(label="Gemini 3.1 Pro",      family="gemini",   params_b=None,  closed_rank=2),
}

# Family blocks in plotting order (closed models last); legend name and HLS hue.
FAMILIES: Dict[str, Tuple[str, float]] = {
    "mistral":  ("Mistral",  0.60),
    "gemma":    ("Gemma 4",  0.36),
    "llama":    ("Llama",    0.07),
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
