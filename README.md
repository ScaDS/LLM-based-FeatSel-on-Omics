# LLM-based feature selection on omics data

Can large language models select predictive genes for cancer prognosis from their
parametric knowledge alone? An LLM is told only the cancer type and the clinical
target and asked for a ranked list of k genes. It never sees the data or the
feature names. The selected genes are then evaluated by cross-validated AUC on
TCGA RNA-seq data and compared with random genes, a data-driven forward selection
and expert-curated lists. Four of the models are additionally queried with
retrieval-augmented generation (RAG): the prompt then also contains passages
retrieved from cancer research publications on the same cancer type and outcome.

* 9 LLMs (Gemma 4, Qwen, GLM, DeepSeek and Gemini families)
* 4 of them also with RAG (Gemma 4 26B-A4B, Qwen 3.8 27B, GLM 5.3 Flash, DeepSeek V4.1 Flash)
* 32 TCGA cancer types × 4 clinical targets (PFS status, TMB, pathological N- and M-stage):
  102 combinations of cancer type and target, 99 of them evaluable
* k ∈ {1, 3, 5, 10, 20} genes, 3 independent queries per cell: 13,770 parametric and
  6,120 RAG responses (19,890 in total)
* Baselines: 15 random gene sets, data-driven forward selection (20 genes) and 18 lists
  of five cancer research experts for 14 combinations

This repository contains the code that produces every result and figure of the
paper from the archived LLM responses. Data and results are not in git; `make download`
fetches them (see [Setup](#setup)) from the Zenodo record
[10.5281/zenodo.24717673](https://doi.org/10.5281/zenodo.24717673).

## Pipeline

```
 prompts/ + config ──► Phase 1  LLM queries ──────────────► results/responses/*.json      (archived)
   (+ literature)      phase1_inference_rag (RAG) ────────► results/responses_rag/<scope>/<mode>/
                                                                   │
                       Phase 2a response analysis ◄────────────────┤   no ML, ~30 s
                         parsing, error classification (HGNC),     │
                         Jaccard similarity, gene consensus        │
                                  │                                │
                                  ▼                                ▼
                       results/response_analysis/     Phase 2b ML evaluation   ~10 min, 8 cores
                                  │                     LLM / RAG / random / forward sel. / expert
                                  │                     cross-validated AUC, z, Mann-Whitney + BH
                                  │                                │
                                  ▼                                ▼
                       notebooks/ ──► results/figures/{main,supplement,tables}
```

Each phase reads only the files the previous phase wrote, so any later phase can
be rerun without repeating the earlier ones. In particular, Phase 1, which costs
API money and cannot be reproduced exactly, never has to be rerun.

## Setup

Python ≥ 3.11 (tested with 3.13.1 on Linux).

```bash
git clone https://github.com/ScaDS/LLM-based-FeatSel-on-Omics.git
cd LLM-based-FeatSel-on-Omics
python -m venv .venv && source .venv/bin/activate
pip install -e ".[notebooks]"          # extras: [tabpfn] alternative classifier, [fs] forward selection, [rag] phase 1 RAG
```

Then download the inputs and the archived results (about 4.6 GB + 0.6 GB unpacked):

```bash
make download            # or: make download-data / make download-results
```

This fetches two zip archives from the
[Zenodo record](https://doi.org/10.5281/zenodo.24717673) and unpacks them into `data/` and `results/`
(layout in [data/README.md](data/README.md) and [results/README.md](results/README.md)),
then runs `make check-data`, which lists anything still missing. Local files that
differ from the archive are never overwritten unless you pass
`make download DOWNLOAD_ARGS=--force`. The URLs are in the `downloads` section of
[config/experiment.yaml](config/experiment.yaml). The record also holds the assembled
paper figures (`Final_figures.zip`). The RAG literature corpus (`data/context/`,
the PDFs and abstracts) is not included for now: the rights in that text are not
settled (see [Methods in brief](#methods-in-brief)).

## Reproducing the results

```bash
make reproduce        # = make response-analysis evaluation figures
```

or step by step:

```bash
python -m llm_featsel.phase2a_response_analysis      # results/response_analysis/
python -m llm_featsel.phase2b_ml_evaluation          # results/evaluation/LogisticRegression/
make figures                                         # executes notebooks/*.ipynb in place
```

All settings are in [config/experiment.yaml](config/experiment.yaml). Phase 2b is
deterministic for a given seed (`evaluation.seed: 42`). The seeds of every CV split
and every random gene draw are derived from the seed and the identity of the task,
so the results do not depend on processing order or on `n_jobs`.

Figure numbers follow the manuscript. Notebooks are in [notebooks/](notebooks/).

| Figure | Content | Source | Output (`results/figures/`) |
|---|---|---|---|
| 1 | Study design (hand-drawn, numbers written in the script) | `scripts/make_fig1_overview.py` | `main/fig1_overview.svg` (PNG rendered from it) |
| 2a | Error categories of returned gene symbols per model | 01 | `main/fig2a_error_categories_per_model` |
| 2b | Top 5 gene strings per error category | 01 | `main/fig2b_top_error_genes_all_models` |
| 3a | Cross-model Jaccard similarity (diagonal: repeat consistency) | 02 | `main/fig3a_jaccard_cross_model_all_targets` |
| 3b | Gene selection consensus, top 20 | 02 | `main/fig3b_gene_consensus_all_targets_top20` |
| 4a | z-score vs random per method, target and k (incl. forward selection, expert) | 03 | `main/fig4a_overview_by_target_k` |
| 4b | Open-weight model size vs performance | 03 | `main/fig4b_open_weight_size_scaling` |
| 5a | z-score per cancer type and method (14 selected cancer types) | 04 | `main/fig5a_overview_by_cancer` |
| 5b | PubMed research volume vs performance, parametric → RAG (all cancer types) | 04 | `main/fig5b_pubmed_scatter_all_targets` |
| S1 | RAG literature corpus: papers and full-text share per combination, relevance, publication year, document length | 05 | shown in the notebook only (needs `data/context/`; the PDFs and abstracts are not in the archive for now, because the rights in them are not settled; `make figures` skips the notebook without it) |
| S2 | Error categories per target, without / with RAG | 01 | `supplement/S_error_categories_per_target_absolute` |
| S3 | Top 20 expert-survey genes per expert vs mean LLM selection frequency without / with RAG | 02 | `supplement/S_expert_gene_overlap` |
| S4 | Expert lists vs LLMs, forward selection and random genes (one column per expert) | 03 | `supplement/S_expert_comparison_lines` |
| S5 | Open-weight model size vs performance, A) M-stage B) PFS C) N-stage D) TMB | 03 | `supplement/S_open_weight_size_scaling_{PATH_M_STAGE,PFS_STATUS,PATH_N_STAGE,TMB_NONSYNONYMOUS}` |
| S6 | Fig. 5a for all 32 cancer types | 04 | `supplement/S_overview_by_cancer_all` |

Additional figures that are not in the manuscript: error shares per model and per target
(relative), top 5 error strings per model (01, `supplement/S_error_*`,
`supplement/top_error_genes_per_model/`), Jaccard and consensus per target (02,
`supplement/S_jaccard_*`, `S_gene_consensus_*`), and PubMed scatter over all LLMs or per
target (04, `supplement/S_pubmed_scatter_*`).

Each figure is also written as a CSV of the plotted values to `results/figures/tables/`;
`significance_counts.csv` (notebook 03) counts per method the tasks (target × cancer
type × k) that are significantly better, not different or worse than random.
RAG runs appear as extra rows/columns "<model> (RAG)" in italics, directly after their
model and framed by thin grey lines (Fig 2a, 4a, 5a; Fig 3 keeps a separate RAG block); in scatter plots they share the colour of their model and are
cross-hatched.

## Methods in brief

**Prompting (Phase 1).** One template per target ([prompts/](prompts/)) is filled with
the cancer type and k + buffer genes (buffer 1/2/3/5/10 for k = 1/3/5/10/20). The
models are asked for strict JSON output (`rank`, `hugo_gene_symbol`, `rationale`)
with provider-default sampling. The raw provider response is stored unchanged.

**Literature corpus.** For each of the 102 combinations of cancer type and target, an
LLM-assisted search collected 41–130 publications
(10,371 publication–combination assignments, 8,154 distinct documents). Search dates,
queries, the relevance prompt, the directness labels, the score thresholds,
deduplication and full-text handling are recorded in
[literature_retrieval.md](literature_retrieval.md). Open-access full
text is stored where available, otherwise the abstract (`data/context/`; layout and
statistics in notebook 05, Fig. S1). The corpus was built once, before and independently
of the gene-selection requests; the collection code is not part of this repository.
The PDFs and abstracts are not part of the data archive for now, because the rights
in them are not settled. The RAG responses built from the corpus are
(`results/responses_rag/`), so everything except notebook 05 (Fig. S1) and new RAG
inference runs can be reproduced from the archives.

**RAG (Phase 1, `phase1_inference_rag`).** Same request matrix and templates. LlamaIndex
chunks the publications collected for the combination (`data/context/`, cancer type ×
target) into passages of 512 tokens (overlap 64), embeds them locally (`BAAI/bge-small-en-v1.5`) and inserts the 8 best-matching
passages (at most one per paper) as knowledge context (`inference_rag` in the config).
Phase 2 reads these answers as an extra condition: model token `<model>__rag`,
method type `rag`.

**Gene matching.** Symbols are upper-cased. Strings that are not dataset columns are
mapped through HGNC (aliases, previous symbols, malformatted strings such as
`"MKI67 (Ki-67)"`) when that mapping is unambiguous. The first k genes that are
dataset columns are evaluated, so the buffer absorbs missing symbols.

**Error analysis.** Every non-matching string is classified against HGNC as
hallucinated/invalid, valid but malformatted, synonym/deprecated, or a valid
symbol absent from the TCGA matrix. Figure 2 counts the strings that remain
missing after HGNC resolution.

**Evaluation (Phase 2b).** Standardised features, logistic regression (liblinear,
balanced class weights), stratified k-fold CV (3/4/5 folds for < 50 / < 100 / ≥ 100
samples, capped at the minority-class size), ROC-AUC. Datasets with fewer than 3
minority-class samples are skipped (`skipped_cells.csv`). The null distribution
consists of 15 random gene sets of the same k per dataset.
z = (mean AUC − mean random AUC) / SD random AUC. Significance is tested with a
two-sided Mann–Whitney U test on the pooled fold AUCs, with Benjamini–Hochberg
correction at FDR 0.05 within each method family (all LLMs jointly, all RAG runs
jointly, forward selection, expert). The RAG runs share the random null and the CV
splits of their dataset, so a RAG run and its parametric model are compared on
identical folds.

**Baselines.** *Forward selection*: 20 genes chosen by sequential forward selection
(logistic regression, CV ROC-AUC, all ~16k genes per step) on the full dataset. It is an
optimistic, data-leaking upper reference, not a fair competitor. *Expert*: 18 ranked
lists of up to 10 genes from five cancer research experts for 14 combinations of cancer
type and target (survey form in the manuscript, Supplementary Box S1), evaluated at every
k up to the number of list genes found in the dataset. Where several experts answered the
same combination, each list is
evaluated on its own against the shared random null. The overview figures (4a, 5a)
show the mean over all expert lists in one row; the supplementary line plots show
each list separately.

## Re-running or extending Phase 1

```bash
cp .env.example .env                                   # API keys
python -m llm_featsel.phase1_inference --only-missing --dry-run   # what would be sent
python -m llm_featsel.phase1_inference --only-missing             # fill gaps
```

New responses embed a `request_meta` block (model, provider, prompt text, k, buffer,
repeat, cancer type, target). For a new prompt variant, change
`inference.prompt_id` so that its responses never mix with the archived corpus.
Knowledge-context packs (`data/knowledge_packs/<TARGET>/<Cancer_Type>.md`, enabled
with `inference.use_knowledge_packs`) are inserted at a `{knowledge_context}`
placeholder in the template. This hook is prepared but was not used for the paper.

To use TabPFN as the classifier, run `pip install -e .[tabpfn]` and set
`evaluation.classifier: TabPFN`. A GPU is recommended. The results go to
`results/evaluation/TabPFN/`; set the same classifier in the config before running
the notebooks.

## Notes for reviewers

* **Sampling is not reproducible.** LLM outputs cannot be regenerated exactly, so
  the archived responses are the primary data. Everything downstream of them is
  deterministic.
* **Three answers per cell.** Every parametric (model, target, cancer type, k) cell has
  exactly 3 answers. Gemma 4 31B was originally queried 5 times per cell; 2 answers per cell
  were removed at random (seed 42) before the analysis. Qwen 3.8 27B with RAG had 4–6
  answers per cell and was downsampled the same way. `max_repeats: 3`
  (both analysis sections of the config) keeps models added later at 3 answers as well,
  chosen by timestamp, not by the repeat index in the filename, because re-runs reused
  indices (14 files share an index with another answer of the same cell).
* **RAG gap fill.** Failed RAG requests left 326 answers missing (GLM 5.3 Flash 143,
  DeepSeek V4.1 Flash 180, Gemma 4 26B-A4B 3). They were requested again with
  `phase1_inference_rag --only-missing` and the same settings and persisted indexes,
  so every RAG cell now has exactly 3 answers (issue #2).
* **MiniMax M3** was queried (its responses are in `results/responses/`) but is left
  out of the analysis (`exclude_from_analysis` in the config) because it has no RAG run.
* **Coverage gaps.** Seminoma × PATH_M_STAGE has no dataset (only Gemini 3.1 Pro has
  responses for it), so it is excluded from the error analysis and the evaluation.
  Undifferentiated Stomach Adenocarcinoma × PATH_N_STAGE was never queried for
  Gemini 3.1 Pro. `make inference-dry` lists exactly these requests.
* **Unseeded randomness.** Phase 1 sampling and the TabPFN GPU kernels are not
  seeded.

## Repository layout

```
config/experiment.yaml        all settings
prompts/                      one prompt template per clinical target
src/llm_featsel/
  phase1_inference.py         prompts -> LLM -> results/responses
  phase1_inference_rag.py     the same with retrieved literature passages -> results/responses_rag
  phase2a_response_analysis.py  parsing, HGNC error classification, Jaccard, consensus
  phase2b_ml_evaluation.py    CV-AUC of LLM / random / forward selection / expert sets, z, p, q
  ml.py  hgnc.py  responses.py  data.py  models.py  seeding.py  config.py
  build_forward_selection.py  build_pubmed_counts.py   (regenerate reference inputs)
  plotting/                   figure functions used by the notebooks
scripts/make_fig1_overview.py Figure 1 (hand-drawn SVG)
notebooks/                    01–04, one per main-text figure 2–5 (+ its supplement);
                              05, RAG literature corpus (Fig. S1); committed with outputs
data/  results/               not versioned, see their README files
```

## Citation and license

Data and results: Fröhlich M, Hofer M, Franceschi A, Molinari C, Kreuz M, Ulivi P,
Bencivenga M, Ewald J. Extended data and results for study: Learnings from
Knowledge-Driven Gene Selection with Large Language Models for Cancer Research. Zenodo.
https://doi.org/10.5281/zenodo.24717673 (CC BY 4.0)

Code: Apache License 2.0, see [LICENSE](LICENSE).
