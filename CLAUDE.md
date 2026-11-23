# CLAUDE.md

Code for the paper benchmarking LLMs as knowledge-driven gene selectors on TCGA
RNA-seq. See README.md for methods and the figure map.

## Commands

```bash
pip install -e ".[notebooks]"
make download                         # fetch data/ + results/ archives (URLs: config `downloads`)
make check-data                       # inputs present?
make response-analysis                # phase 2a, ~30 s
make evaluation                       # phase 2b, ~10-20 min on 8 cores
make figures                          # executes notebooks/ in place (outputs are committed) -> results/figures/
make inference-dry                    # phase 1 plan; never run `make inference` to "check" something (costs money)
```

No test suite. Verify changes by rerunning the affected phase and the notebook that
reads its output.

## Architecture

Phases communicate only through files under `results/`:
phase1_inference -> `responses/*.json` (+ phase1_inference_rag -> `responses_rag/<scope>/<mode>/`)
-> phase2a_response_analysis -> `response_analysis/`
(parquet/CSV) and phase2b_ml_evaluation -> `evaluation/<classifier>/summary.csv`
-> notebooks -> `figures/`. Notebooks must not compute anything expensive; figure logic
lives in `src/llm_featsel/plotting/`, the notebooks only call it and save.

## Conventions

- `config/experiment.yaml` is the single source of truth; paths are resolved against
  the repo root by `config.load_config` (env `LLMFS_CONFIG` overrides the file).
- Gene symbols are upper-cased everywhere. Cancer types are joined across sources with
  `data.cancer_key`, never by raw string (filenames say "Non Small Cell Lung Cancer",
  datasets "Non-Small Cell Lung Cancer").
- Randomness in phase 2b: `seeding.derive_seed(seed, *task_identity)`, passed explicitly
  (workers are separate processes). Never depend on processing order.
- Model labels / families / sizes: only in `models.py`. RAG answers are the same model
  with token `<model>__rag` (method_type `rag`, own BH family); `models.py` derives their
  label "<model> (RAG)". Plots mark RAG with italic labels / cross-hatched markers.
- `exclude_from_analysis` (config) drops models from phase 2 without deleting responses.
- Skip-don't-crash for data problems (small minority class, missing dataset -> recorded
  in `skipped_cells.csv`); fail loudly for bad config values.
- `data/` and `results/` are gitignored and archived externally; never commit them.
- Response filenames encode the repeat index as one digit; re-runs in the archived
  corpus reused indices, so count answers per cell, never trust the index to be unique.
