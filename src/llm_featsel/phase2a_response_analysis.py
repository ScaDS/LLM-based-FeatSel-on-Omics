"""
Phase 2a: analysis of the LLM responses themselves (no model training).

Steps
-----
1. Parse every response JSON into two tidy tables
       responses.parquet   one row per response file
       selections.parquet  one row per returned gene (list position + reported rank)
2. Error analysis: for every returned gene string, is it a column of the matching
   TCGA dataset as written ("exact"), mappable onto one via HGNC ("rescued"),
   or "missing"; every non-exact string gets an HGNC category
   (hallucinated / malformatted / synonym-deprecated / valid but absent from TCGA).
       gene_status.parquet
   Needs only the column names of each dataset (read from the parquet schema)
   and the HGNC reference.
3. Similarity of the selections (data-free):
       jaccard_cross_model.csv  mean Jaccard of the top-k sets per (model pair,
                                target, k), averaged within, then across cancer types
       gene_frequencies.csv     per (model, target, gene): share of answers whose
                                top-k contains the gene, and its mean rank

Outputs go to paths.response_analysis_dir; the notebooks read them from there.

Usage:
    python -m llm_featsel.phase2a_response_analysis [--config config/experiment.yaml]
"""

import argparse
import itertools
import json
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from llm_featsel import hgnc as hgnc_mod
from llm_featsel.config import display_path, load_config
from llm_featsel.data import all_datasets, cancer_names, gene_columns
from llm_featsel.models import sort_models
from llm_featsel.responses import load_corpus


# ---------------------------------------------------------------------------
# Step 1
# ---------------------------------------------------------------------------

def parse_corpus(cfg: dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ra = cfg.get("response_analysis", {})
    responses, selections = load_corpus(
        cfg["paths"]["responses_dir"],
        prompt_id    = cfg["inference"].get("prompt_id"),
        max_repeats  = ra.get("max_repeats"),
        cancer_names = cancer_names(cfg),
    )
    print(f"[2a] {len(responses):,} responses, {len(selections):,} returned genes, "
          f"{responses['model'].nunique()} models.")
    bad = responses[responses["parse_status"] == "empty"]
    if len(bad):
        print(f"[2a] {len(bad)} responses yielded no gene list (kept, count as empty answers).")
    return responses, selections


# ---------------------------------------------------------------------------
# Step 2: error analysis
# ---------------------------------------------------------------------------

def classify_selections(cfg: dict, selections: pd.DataFrame) -> pd.DataFrame:
    """Adds status / resolved_to / HGNC category columns to every returned gene."""
    hgnc = hgnc_mod.load_hgnc(cfg["paths"]["hgnc"])
    resolve = cfg["evaluation"].get("resolve_gene_symbols", True)
    datasets = all_datasets(cfg)

    status = np.empty(len(selections), dtype=object)
    resolved_to = np.empty(len(selections), dtype=object)

    for (target, cancer), idx in selections.groupby(["target", "cancer_type"]).groups.items():
        path = datasets.get((target, cancer))
        if path is None:
            status[selections.index.get_indexer(idx)] = "no_dataset"
            continue
        cols = set(gene_columns(path, target))
        cache: Dict[str, Tuple[str, str]] = {}
        pos = selections.index.get_indexer(idx)
        for i, sym in zip(pos, selections["symbol"].to_numpy()[pos]):
            if sym not in cache:
                if sym in cols:
                    cache[sym] = ("exact", None)
                else:
                    col = hgnc.resolve_to_column(sym, cols) if resolve else None
                    cache[sym] = ("rescued", col) if col else ("missing", None)
            status[i], resolved_to[i] = cache[sym]

    out = selections.copy()
    out["status"] = status
    out["resolved_to"] = resolved_to

    non_exact = out.loc[out["status"].isin(["rescued", "missing"]), "symbol"].unique()
    cls = pd.DataFrame([hgnc_mod.classify_gene(s, hgnc) for s in non_exact])
    if not cls.empty:
        cls = cls.rename(columns={"raw_gene": "symbol"})[
            ["symbol", "category", "category_detail", "hgnc_approved_symbol", "match_path"]]
        out = out.merge(cls, on="symbol", how="left")
        out.loc[out["status"] == "exact", ["category", "category_detail",
                                           "hgnc_approved_symbol", "match_path"]] = None

    counts = out["status"].value_counts().to_dict()
    print(f"[2a] Gene status: {counts}")
    return out


# ---------------------------------------------------------------------------
# Step 3: similarity
# ---------------------------------------------------------------------------

def _top_k_sets(responses: pd.DataFrame, selections: pd.DataFrame) -> Dict[tuple, List[frozenset]]:
    """{(model, cancer, target, k): [top-k gene set of each answer]}; empty answers -> empty set."""
    ranked = selections.sort_values(["response_id", "rank", "position"], kind="stable")
    genes_by_resp = ranked.groupby("response_id")["symbol"].apply(list).to_dict()
    buckets: Dict[tuple, List[frozenset]] = defaultdict(list)
    for r in responses.itertuples(index=False):
        genes = genes_by_resp.get(r.response_id, [])
        buckets[(r.model, r.cancer_type, r.target, r.k)].append(frozenset(genes[: r.k]))
    return buckets


def _jaccard(a: frozenset, b: frozenset) -> float:
    union = a | b
    return 1.0 if not union else len(a & b) / len(union)


def cross_model_jaccard(responses: pd.DataFrame, selections: pd.DataFrame) -> pd.DataFrame:
    """
    Pairwise Jaccard per (model_a, model_b, target, k).

    Diagonal: mean over all repeat pairs of the same model (within-model consistency).
    Off-diagonal: mean over all repeat pairs across the two models. Averaged first
    within each cancer type, then over the cancer types both models answered, so
    every cancer type counts once.
    """
    buckets = _top_k_sets(responses, selections)
    models = sort_models({b[0] for b in buckets})
    rows = []
    for target in sorted({b[2] for b in buckets}):
        for k in sorted({b[3] for b in buckets}):
            cancers = defaultdict(set)
            for (m, c, t, n) in buckets:
                if t == target and n == k:
                    cancers[m].add(c)
            for a, b in itertools.combinations_with_replacement(models, 2):
                common = cancers.get(a, set()) & cancers.get(b, set())
                per_cancer = []
                for c in sorted(common):
                    sa, sb = buckets[(a, c, target, k)], buckets[(b, c, target, k)]
                    pairs = (list(itertools.combinations(sa, 2)) if a == b
                             else list(itertools.product(sa, sb)))
                    if pairs:
                        per_cancer.append(float(np.mean([_jaccard(x, y) for x, y in pairs])))
                if per_cancer:
                    rows.append(dict(model_a=a, model_b=b, target=target, k=k,
                                     mean_jaccard=float(np.mean(per_cancer)),
                                     n_cancers=len(per_cancer)))
    return pd.DataFrame(rows)


def gene_frequencies(responses: pd.DataFrame, selections: pd.DataFrame) -> pd.DataFrame:
    """
    Per (model, target, gene): raw_count = answers whose top-k contains the gene,
    total_answers = all answers of that model for that target (pooled over cancer
    types and k), norm_freq = raw_count / total_answers, mean_rank.
    """
    ranked = selections.sort_values(["response_id", "rank", "position"], kind="stable")
    ranked = ranked.merge(responses[["response_id", "k"]].rename(columns={"k": "k_req"}),
                          on="response_id")
    ranked["slot"] = ranked.groupby("response_id").cumcount()
    top = ranked[ranked["slot"] < ranked["k_req"]]
    freq = (top.groupby(["model", "target", "symbol"])
               .agg(raw_count=("response_id", "size"), mean_rank=("rank", "mean"))
               .reset_index().rename(columns={"symbol": "gene"}))
    totals = responses.groupby(["model", "target"]).size().rename("total_answers").reset_index()
    freq = freq.merge(totals, on=["model", "target"])
    freq["norm_freq"] = freq["raw_count"] / freq["total_answers"]
    freq["mean_rank"] = freq["mean_rank"].round(2)
    return freq


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(cfg: dict) -> None:
    out = cfg["paths"]["response_analysis_dir"]
    out.mkdir(parents=True, exist_ok=True)

    responses, selections = parse_corpus(cfg)
    responses.to_parquet(out / "responses.parquet", index=False)
    selections.to_parquet(out / "selections.parquet", index=False)

    gene_status = classify_selections(cfg, selections)
    gene_status.to_parquet(out / "gene_status.parquet", index=False)

    jac = cross_model_jaccard(responses, selections)
    jac.to_csv(out / "jaccard_cross_model.csv", index=False)
    print(f"[2a] Jaccard: {len(jac):,} (model pair, target, k) cells.")

    freq = gene_frequencies(responses, selections)
    freq.to_csv(out / "gene_frequencies.csv", index=False)
    print(f"[2a] Frequencies: {len(freq):,} (model, target, gene) rows.")

    (out / "run_info.json").write_text(json.dumps(dict(
        finished=datetime.now().isoformat(timespec="seconds"),
        config=display_path(cfg["config_path"]),
        n_responses=int(len(responses)),
        models=sort_models(responses["model"].unique()),
    ), indent=2))
    print(f"[2a] Done. Outputs in {display_path(out)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default=None, help="Path to experiment YAML")
    run(load_config(p.parse_args().config))


if __name__ == "__main__":
    main()
