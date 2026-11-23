"""
Response files: naming, metadata and gene-list parsing.

Filename convention (shared by the archived corpus and new phase 1 runs):

    {model_token}{prompt_id}{k}{repeat}_{Cancer-Type}_{TARGET-WITH-HYPHENS}_{dd_mm_YYYY_HH_MM_SS}.json
    e.g. gemma431Bitpancancerdatamodalitymeta201_Seminoma_PATH-N-STAGE_06_08_2026_05_43_49.json
         -> model gemma431Bit, k = 20, repeat = 1

Responses written by this package additionally carry a "request_meta" block with
the same facts (and the prompt text), which takes precedence over the filename.
The archived corpus predates that block, so the filename parser stays the
fallback. The repeat index is the last digit, hence at most 10 repeats.
"""

import json
import re
from datetime import datetime
from json import JSONDecodeError
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from llm_featsel.models import canonical_token, model_token

LEGACY_PROMPT_MARKER = "pancancer"

TARGET_ALIASES = {
    "PFS": "PFS_STATUS", "PFS-STATUS": "PFS_STATUS",
    "TMB": "TMB_NONSYNONYMOUS", "TMB-NONSYNONYMOUS": "TMB_NONSYNONYMOUS",
    "N-STAGE": "PATH_N_STAGE", "PATH-N-STAGE": "PATH_N_STAGE",
    "M-STAGE": "PATH_M_STAGE", "PATH-M-STAGE": "PATH_M_STAGE",
}


# ---------------------------------------------------------------------------
# Naming
# ---------------------------------------------------------------------------

def response_filename(model_name: str, prompt_id: str, k: int, repeat: int,
                      cancer_type: str, target: str, when: Optional[datetime] = None) -> str:
    if not 0 <= repeat <= 9:
        raise ValueError("repeat must be a single digit")
    stamp = (when or datetime.now()).strftime("%d_%m_%Y_%H_%M_%S")
    return (f"{model_token(model_name)}{prompt_id}{k}{repeat}_"
            f"{cancer_type.replace(' ', '-')}_{target.replace('_', '-')}_{stamp}.json")


def canonical_target(token: str) -> str:
    t = token.upper()
    return TARGET_ALIASES.get(t, t.replace("-", "_"))


def parse_response_filename(filename: str, prompt_id: Optional[str] = None) -> dict:
    """
    Metadata from a response filename. Raises ValueError if it does not follow the
    convention. prompt_id defaults to the legacy marker "pancancer...".
    """
    stem = Path(filename).name
    if stem.endswith(".json"):
        stem = stem[:-5]
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected response filename: {filename}")
    head, cancer, target = parts[0], parts[1], parts[2]

    marker = prompt_id if prompt_id and prompt_id in head else LEGACY_PROMPT_MARKER
    if marker not in head:
        raise ValueError(f"Prompt marker {marker!r} not in {filename}")
    model, rest = head.split(marker, 1)
    m = re.search(r"(\d{2,})$", rest)
    if not m:
        raise ValueError(f"No k/repeat digits in {filename}")
    digits = m.group(1)
    return dict(
        model       = canonical_token(model),
        prompt_id   = marker + rest[: m.start()],
        k           = int(digits[:-1]),
        repeat      = int(digits[-1]),
        cancer_type = cancer.replace("-", " "),
        target      = canonical_target(target),
    )


# ---------------------------------------------------------------------------
# Content parsing
# ---------------------------------------------------------------------------

def extract_content(response: dict) -> Optional[str]:
    """choices[0].message.content of an OpenAI-compatible response, or None."""
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    if isinstance(content, (dict, list)):
        return json.dumps(content)
    return content


def parse_gene_list(content: Optional[str]) -> Tuple[List[Tuple[str, int]], str]:
    """
    Gene symbols in the order the LLM listed them, with the rank it reported.

    Tries plain JSON, then JSON with markdown fences stripped, then a regex over
    "hugo_gene_symbol"/"gene_symbol" fields. Symbols are stripped and upper-cased.

    Returns:
        ([(symbol, rank), ...], parse_status)  parse_status in
        {"json", "json_fenced", "regex", "empty"}
    """
    if not content or not isinstance(content, str):
        return [], "empty"

    data, status = None, "json"
    try:
        data = json.loads(content)
    except (JSONDecodeError, ValueError):
        try:
            data = json.loads(content.replace("```json", "").replace("```", "").strip())
            status = "json_fenced"
        except (JSONDecodeError, ValueError):
            data = None

    if data is not None:
        rows = data.get("genes", data) if isinstance(data, dict) else data
        out = []
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                symbol = (row.get("hugo_gene_symbol") or row.get("gene_symbol") or "")
                symbol = str(symbol).strip().upper()
                if not symbol:
                    continue
                try:
                    rank = int(row.get("rank", len(out) + 1))
                except (TypeError, ValueError):
                    rank = len(out) + 1
                out.append((symbol, rank))
        return out, (status if out else "empty")

    symbols = re.findall(r'"hugo_gene_symbol"\s*:\s*"([^"]+)"', content)
    symbols += re.findall(r'"gene_symbol"\s*:\s*"([^"]+)"', content)
    seen, out = set(), []
    for s in symbols:
        s = s.strip().upper()
        if s and s not in seen:
            seen.add(s)
            out.append((s, len(out) + 1))
    return out, ("regex" if out else "empty")


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------

def load_corpus(responses_dir: Path, prompt_id: Optional[str] = None,
                max_repeats: Optional[int] = None,
                cancer_names: Optional[dict] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parse every response JSON in responses_dir (non-recursive).

    Args:
        prompt_id:    only keep responses produced with this prompt id (None = all).
        max_repeats:  keep only the first max_repeats answers (by timestamp) of every
                      (model, target, cancer, k) cell (None = all). Selected by time,
                      not by repeat index, because re-runs in the archived corpus
                      reused repeat indices (same index, different answers).
        cancer_names: {cancer_key: canonical display name}; maps the hyphen-mangled
                      filename spelling ("Non Small Cell Lung Cancer") onto the
                      dataset spelling ("Non-Small Cell Lung Cancer").

    Returns:
        responses:  one row per file  (model, target, cancer_type, k, repeat, file,
                    parse_status, n_returned, usage tokens)
        selections: one row per returned gene  (response_id, model, target, cancer_type, k,
                    repeat, position [0-based list order], rank [LLM-reported], symbol)
    """
    from llm_featsel.data import cancer_key

    resp_rows, gene_rows = [], []
    files = sorted(Path(responses_dir).glob("*.json"))
    for path in files:
        try:
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, JSONDecodeError) as e:
            print(f"  [skip] unreadable {path.name}: {e}")
            continue

        meta = payload.get("request_meta")
        if meta:
            info = dict(model=canonical_token(model_token(meta["model"])),
                        prompt_id=meta["prompt_id"], k=int(meta["n_genes"]),
                        repeat=int(meta["repeat"]), cancer_type=meta["cancer_type"],
                        target=meta["target"])
        else:
            try:
                info = parse_response_filename(path.name, prompt_id)
            except ValueError as e:
                print(f"  [skip] {e}")
                continue

        if prompt_id and not info["prompt_id"].startswith(prompt_id):
            continue
        if cancer_names:
            info["cancer_type"] = cancer_names.get(cancer_key(info["cancer_type"]),
                                                   info["cancer_type"])

        genes, status = parse_gene_list(extract_content(payload))
        usage = payload.get("usage") or {}
        rid = len(resp_rows)
        resp_rows.append(dict(
            response_id=rid, **info, file=path.name, parse_status=status, n_returned=len(genes),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            provider_model=payload.get("model"),
        ))
        for pos, (symbol, rank) in enumerate(genes):
            gene_rows.append(dict(response_id=rid, model=info["model"], target=info["target"],
                                  cancer_type=info["cancer_type"], k=info["k"],
                                  repeat=info["repeat"], position=pos, rank=rank,
                                  symbol=symbol))

    responses = pd.DataFrame(resp_rows)
    selections = pd.DataFrame(gene_rows)
    cell = ["model", "target", "cancer_type", "k"]
    if max_repeats is not None and len(responses):
        responses["_ts"] = responses["file"].map(_file_timestamp)
        responses = (responses.sort_values(["_ts", "response_id"])
                              .groupby(cell, sort=False).head(max_repeats)
                              .drop(columns="_ts").sort_values("response_id"))
        selections = selections[selections["response_id"].isin(responses["response_id"])]
    clash = responses.duplicated(cell + ["repeat"], keep=False)
    if clash.any():
        print(f"  [note] {int(clash.sum())} answers share a repeat index with another answer "
              f"of the same cell (re-runs reused indices); every file counts as one answer.")
    return responses.reset_index(drop=True), selections.reset_index(drop=True)


def _file_timestamp(name: str) -> datetime:
    """Creation time encoded at the end of a response filename (dd_mm_YYYY_HH_MM_SS)."""
    m = re.search(r"(\d{2})_(\d{2})_(\d{4})_(\d{2})_(\d{2})_(\d{2})\.json$", name)
    if not m:
        return datetime.max
    d, mo, y, h, mi, se = map(int, m.groups())
    return datetime(y, mo, d, h, mi, se)


def load_responses(cfg: dict, max_repeats: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Phase 2 input: the parametric corpus (paths.responses_dir) plus the RAG answers
    (config.rag_responses) with model tokens "<token>__rag", as one pair of tables.
    Models in exclude_from_analysis (base token, so their RAG runs too) are dropped.
    response_id stays unique across both corpora.
    """
    from llm_featsel.config import display_path, rag_responses
    from llm_featsel.data import cancer_names as _cancer_names
    from llm_featsel.models import base_token, rag_token

    names = _cancer_names(cfg)
    responses, selections = load_corpus(cfg["paths"]["responses_dir"],
                                        prompt_id=cfg["inference"].get("prompt_id"),
                                        max_repeats=max_repeats, cancer_names=names)
    rag = rag_responses(cfg)
    if rag is not None:
        rag_dir, rag_pid = rag
        if rag_dir.is_dir():
            r_resp, r_sel = load_corpus(rag_dir, prompt_id=rag_pid,
                                        max_repeats=max_repeats, cancer_names=names)
            shift = int(responses["response_id"].max()) + 1 if len(responses) else 0
            for df in (r_resp, r_sel):
                if len(df):
                    df["model"] = df["model"].map(rag_token)
                    df["response_id"] += shift
            responses = pd.concat([responses, r_resp], ignore_index=True)
            selections = pd.concat([selections, r_sel], ignore_index=True)
        else:
            print(f"  [note] no RAG answers at {display_path(rag_dir)}; RAG rows are left out.")

    excluded = set(cfg.get("exclude_from_analysis") or [])
    if excluded:
        drop = responses["model"].map(base_token).isin(excluded)
        if drop.any():
            print(f"  [note] {int(drop.sum()):,} answers of {sorted(excluded)} left out "
                  f"(exclude_from_analysis).")
        responses = responses[~drop].reset_index(drop=True)
        selections = selections[selections["response_id"].isin(responses["response_id"])].reset_index(drop=True)
    return responses, selections
