# Reproduction entry points. `make reproduce` rebuilds every result and figure
# from the archived LLM responses (no API calls). Override the config with
#   make reproduce CONFIG=config/my_experiment.yaml
PY      ?= python
CONFIG  ?= config/experiment.yaml
NOTEBOOKS := $(wildcard notebooks/*.ipynb)

.PHONY: help install check-data inference inference-dry response-analysis evaluation figures reproduce

help:
	@echo "make install            install the package (+ notebook extras)"
	@echo "make check-data         list missing inputs"
	@echo "make inference-dry      show which LLM requests phase 1 would send"
	@echo "make inference          phase 1: query LLMs (costs API money; fills gaps only)"
	@echo "make response-analysis  phase 2a: parsing, error analysis, similarity (~30 s)"
	@echo "make evaluation         phase 2b: ML evaluation (~10 min on 8 cores, LogisticRegression)"
	@echo "make figures            execute all notebooks in place (outputs kept) -> results/figures/"
	@echo "make reproduce          response-analysis + evaluation + figures"

install:
	$(PY) -m pip install -e ".[notebooks]"

check-data:
	@for p in data/tcga/PFS_STATUS data/tcga/TMB_NONSYNONYMOUS data/tcga/PATH_N_STAGE \
	          data/tcga/PATH_M_STAGE data/reference/hgnc_complete_set.txt \
	          data/reference/pubmed_counts.csv data/baselines/forward_selection.json \
	          data/baselines/expert_gene_selections.json results/responses; do \
	    if [ -e $$p ]; then echo "ok       $$p"; else echo "MISSING  $$p"; fi; done

inference-dry:
	$(PY) -m llm_featsel.phase1_inference --config $(CONFIG) --only-missing --dry-run

inference:
	$(PY) -m llm_featsel.phase1_inference --config $(CONFIG) --only-missing

response-analysis:
	$(PY) -m llm_featsel.phase2a_response_analysis --config $(CONFIG)

evaluation:
	$(PY) -m llm_featsel.phase2b_ml_evaluation --config $(CONFIG)

figures:
	@for nb in $(NOTEBOOKS); do \
	    echo "== $$nb"; \
	    LLMFS_CONFIG=$(CONFIG) $(PY) -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False $$nb || exit 1; \
	done

reproduce: response-analysis evaluation figures
