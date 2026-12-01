# data/ (not versioned)

Inputs are archived externally and fetched with `make download-data` (see the
main README). Only this file is tracked by git.

```
data/
├── tcga/                         TCGA PanCancer Atlas RNA-seq, one file per cancer type
│   ├── cancer_types_RNA_Seq_for_PFS/<Cancer_Type>.parquet                   target PFS_STATUS
│   ├── cancer_types_RNA_Seq_for_TMB_cutoff_twothird/<Cancer_Type>.parquet   target TMB_NONSYNONYMOUS
│   ├── cancer_types_RNA_Seq_for_N_STAGE/<Cancer_Type>.parquet               target PATH_N_STAGE
│   └── cancer_types_RNA_Seq_for_M_STAGE/<Cancer_Type>.parquet               target PATH_M_STAGE
├── reference/
│   ├── hgnc_complete_set.txt     HGNC complete set (TSV)
│   └── pubmed_counts.csv         PubMed publications per cancer type (queried 2026-05-05)
├── baselines/
│   ├── forward_selection.json    {target: {cancer type: [20 genes, selection order]}}
│   └── expert_gene_selections.json  {target: {cancer type: entry or [entry, ...]}},
│                                     entry = {expert, genes[rank, symbol, rationale]}, one per expert
├── context/                      RAG literature corpus (Fig. S1, notebook 05), one folder per combination;
│                                 NOT in the public archive (publisher copyright)
│   ├── <NN>-<cancer-slug>-<outcome>/task.json          search objective and collected documents
│   ├── <NN>-<cancer-slug>-<outcome>/<document-id>/     metadata.json (identifiers, relevance scores),
│   │                                                   document.md (text that is chunked), document.pdf
│   └── _cache/                                         collector cache, not read by phase 1
└── knowledge_packs/              optional prompt context, <TARGET>/<Cancer_Type>.md (not used yet)
```

**TCGA files.** Columns are gene symbols (expression values) plus the target
column named exactly as the target, binary 0/1 for all four targets
(TMB_NONSYNONYMOUS is cut at two thirds of the within-cancer distribution, i.e.
1 = upper third). **TODO:** add the TCGA download + preprocessing script and the exact
binarisation rules for PFS, N- and M-stage. The file stem with `_` → ` `
is the cancer-type label used in prompts and figures, so renaming a file orphans
every LLM response produced for it.

**Rebuilding the small reference files.**

| File | Command |
|---|---|
| `hgnc_complete_set.txt` | download https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt |
| `pubmed_counts.csv` | `python -m llm_featsel.build_pubmed_counts` (counts drift as PubMed grows) |
| `forward_selection.json` | `pip install -e .[fs]` then `python -m llm_featsel.build_forward_selection` (~30 min per dataset on 12 cores; also writes `forward_selection_meta.json` with the CV AUC per step, informative only) |

`expert_gene_selections.json` was curated by hand and cannot be regenerated.
Four expert strings that are not HGNC symbols were replaced by a representative
family member (the original is kept in `symbol_original`): ALDH1 → ALDH1A1,
COL1A → COL1A1 (two lists), DNMT3 → DNMT3A. IFI40 has no clear counterpart and
is left as written; it counts as a missing gene in the evaluation.
