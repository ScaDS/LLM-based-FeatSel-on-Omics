# data/ (not versioned)

Inputs are archived externally (Zenodo / Hugging Face, see the main README) and
must be placed here. Only this file is tracked by git.

```
data/
├── tcga/                         TCGA PanCancer Atlas RNA-seq, one file per cancer type
│   ├── PFS_STATUS/<Cancer_Type>.parquet
│   ├── TMB_NONSYNONYMOUS/<Cancer_Type>.parquet
│   ├── PATH_N_STAGE/<Cancer_Type>.parquet
│   └── PATH_M_STAGE/<Cancer_Type>.parquet
├── reference/
│   ├── hgnc_complete_set.txt     HGNC complete set (TSV)
│   └── pubmed_counts.csv         PubMed publications per cancer type (queried 2026-05-05)
├── baselines/
│   ├── forward_selection.json    {target: {cancer type: [10 genes, selection order]}}
│   └── expert_gene_selections.json  {target: {cancer type: {expert, genes[rank, symbol, rationale]}}}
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
| `forward_selection.json` | `pip install -e .[fs]` then `python -m llm_featsel.build_forward_selection` (hours) |

`expert_gene_selections.json` was curated by hand and cannot be regenerated.
