# results/ (not versioned)

Every file here is produced by the pipeline. The LLM responses are the only
results that cannot be regenerated deterministically; they are archived
externally and fetched with `make download-results` (see the main README). Everything else can be rebuilt with
`make reproduce`.

```
results/
├── responses/                    phase 1: raw provider JSON, one file per LLM answer
├── responses_rag/<scope>/<mode>/ phase 1 RAG answers (phase 2 reads inference_rag's doc_scope/text_mode)
├── rag_index/                    persisted LlamaIndex indexes (phase 1 RAG, regenerable)
├── response_analysis/            phase 2a
│   ├── responses.parquet         one row per response (model, target, cancer, k, repeat, parse status, tokens);
│   │                             RAG answers have the model token "<model>__rag"
│   ├── selections.parquet        one row per returned gene (list position, reported rank, symbol)
│   ├── gene_status.parquet       selections + exact / rescued / missing + HGNC error category
│   ├── jaccard_cross_model.csv   mean Jaccard per (model pair, target, k)
│   └── gene_frequencies.csv      selection frequency per (model, target, gene)
├── evaluation/<classifier>/      phase 2b
│   ├── scores.parquet            fold AUCs per (method, target, cancer, k, repeat, fold)
│   ├── summary.csv               mean/sd AUC, random mean/sd, z, p, q, label per (method, target, cancer, k)
│   ├── skipped_cells.csv         datasets not evaluated and why
│   └── run_info.json             settings and package versions
├── figures/{main,supplement,tables}/   notebook outputs (PNG + PDF, source tables as CSV)
└── logs/                         phase 1 failed requests (written locally, not archived)
```

Response filename: `{model}{prompt_id}{k}{repeat}_{Cancer-Type}_{TARGET}_{dd_mm_YYYY_HH_MM_SS}.json`
(e.g. `gemma431Bitpancancerdatamodalitymeta201_Seminoma_PATH-N-STAGE_...json` = k 20, repeat 1).
