"""
Paper results plus the RAG condition, for the parallel figure set.

RAG answers keep their model family but the filename token gains ``__rag``
(``Qwen3827B`` -> ``Qwen3827B__rag``), so a RAG run is an extra row next to the
parametric run and never replaces it. Baselines (random, forward selection,
expert) stay the paper run's rows. Jaccard and gene frequencies are recomputed
on the joined answers, so a parametric model can be compared with its RAG run
on the cancer types both answered.
"""

import pandas as pd

from llm_featsel.phase2a_response_analysis import cross_model_jaccard, gene_frequencies
from llm_featsel.plotting.common import load_response_analysis, load_summary

RAG_SUFFIX = "__rag"


def rag_token(token: str) -> str:
    return token if str(token).endswith(RAG_SUFFIX) else f"{token}{RAG_SUFFIX}"


def _retag(df: pd.DataFrame, column: str) -> pd.DataFrame:
    out = df.copy()
    out[column] = out[column].map(rag_token)
    return out


def _shift_ids(responses: pd.DataFrame, selections: pd.DataFrame, shift: int):
    responses = responses.copy()
    selections = selections.copy()
    responses["response_id"] = responses["response_id"] + shift
    selections["response_id"] = selections["response_id"] + shift
    return responses, selections


def load_combined(paper: dict, rag: dict) -> dict:
    """Joined phase-2 tables. ``paper`` and ``rag`` are loaded experiment configs."""
    gene_status = load_response_analysis(paper, "gene_status.parquet")
    responses = load_response_analysis(paper, "responses.parquet")
    selections = load_response_analysis(paper, "selections.parquet")
    summary = load_summary(paper)

    rag_genes = _retag(load_response_analysis(rag, "gene_status.parquet"), "model")
    rag_resp = _retag(load_response_analysis(rag, "responses.parquet"), "model")
    rag_sel = _retag(load_response_analysis(rag, "selections.parquet"), "model")
    shift = int(responses["response_id"].max()) + 1
    rag_resp, rag_sel = _shift_ids(rag_resp, rag_sel, shift)
    if "response_id" in rag_genes.columns:
        rag_genes = rag_genes.copy()
        rag_genes["response_id"] = rag_genes["response_id"] + shift

    rag_llm = load_summary(rag)
    rag_llm = rag_llm[rag_llm["method_type"] == "llm"].copy()
    rag_llm["method"] = rag_llm["method"].map(rag_token)

    responses = pd.concat([responses, rag_resp], ignore_index=True)
    selections = pd.concat([selections, rag_sel], ignore_index=True)
    return dict(
        gene_status=pd.concat([gene_status, rag_genes], ignore_index=True),
        responses=responses,
        selections=selections,
        summary=pd.concat([summary, rag_llm], ignore_index=True),
        jaccard=cross_model_jaccard(responses, selections),
        frequencies=gene_frequencies(responses, selections),
    )
