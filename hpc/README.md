# Running on the ZIH HPC clusters (TU Dresden)

Two independent runs, split into single-node Slurm jobs. The clusters compute only the
expensive parts; merging, statistics and figures run on the local machine.

| Run | Cluster | Jobs | Output per job | Estimate |
|---|---|---|---|---|
| Forward selection, k = 1..20, fresh for all 102 datasets | Barnard (CPU) | 34 x 26 cores | `data/baselines/forward_selection_parts/part_<i>-of-<N>.json` | 15-30 min per dataset, ~1-1.5 h per job |
| Phase 2b with TabPFN (LLM, RAG, random, expert; no forward selection) | Capella (H100) or Alpha (A100) | 17 x 1 GPU | `results/evaluation/TabPFN/parts/part_<i>-of-<N>.{parquet,json}` | ~140k fits, ~8.3k per job, ~1 h per job |

Estimates come from local measurements (12-core desktop; RTX 5060 Ti with 6 TabPFN
workers at 3.4 fits/s). Run the smoke tests below first to get the cluster numbers.
Both runs split the datasets round-robin (sorted by target, cancer type), so the
parts are of similar size. A job writes its part file only for the datasets it was
assigned; resubmitting a forward-selection part skips the datasets already finished.

## 1. One-time setup (per cluster, on a login node)

```bash
# Workspace (see `ws_allocate --help`; Barnard: horse, Capella: cat, Alpha: horse)
ws_allocate -F horse llmfs 30
cd /data/horse/ws/$USER-llmfs
git clone https://github.com/ScaDS/LLM-based-FeatSel-on-Omics.git
cd LLM-based-FeatSel-on-Omics
git checkout hpc-runs                 # until the branch is merged into main
bash hpc/setup_env.sh cpu             # Barnard
bash hpc/setup_env.sh gpu             # Capella / Alpha (needs .env, see below)
```

`setup_env.sh gpu` installs the versions of the local reference run (torch
2.10.0+cu128, TabPFN 10.2.0) and downloads the TabPFN weights into `.tabpfn_cache/`
(compute nodes may have no internet). It needs `TABPFN_TOKEN` in `.env`
(license accepted at https://ux.priorlabs.ai); copy `.env` with `scp`, never commit it.

## 2. Input data (from the local machine, through the dataport nodes)

Copy from the local repository, not from the download archive: the local
`data/baselines/expert_gene_selections.json` contains the revised expert symbols.

```bash
WS=<user>@dataport1.hpc.tu-dresden.de:/data/horse/ws/<user>-llmfs/LLM-based-FeatSel-on-Omics
# Barnard (forward selection): only the TCGA datasets
rsync -av --relative data/./tcga "$WS/data/"
# Capella / Alpha (TabPFN): datasets, HGNC reference, expert lists, LLM and RAG answers
rsync -av --relative data/./tcga data/./reference data/./baselines "$WS/data/"
rsync -av --relative results/./responses results/./responses_rag/task/both "$WS/results/"
```

(For Capella use its workspace path on `cat`.) Do not transfer to `horse` / `walrus`
from login nodes.

## 3. Submit

Set `ACCOUNT` (and `cluster` for TabPFN) at the top of each script, then from the
repository root on the login node:

```bash
bash hpc/submit_forward_selection.sh    # Barnard
bash hpc/submit_tabpfn.sh               # Capella or Alpha
```

Smoke tests: set `total_parts=102` and `select_parts_list=(0)` in the script (one
dataset per job) and use the commented-out loop. Slurm logs go to
`results/logs/slurm/`. Rerun failed or timed-out parts with `select_parts_list`.

Capella allows up to 14 CPUs per GPU, Alpha 6. TabPFN's per-fit cost is mostly CPU
overhead, so several worker processes share one GPU (`workers`); keep the datasets per
part (102 / `total_parts`) at least as large as `workers`.

## 4. Back on the local machine: merge, evaluate, plot

```bash
# copy the part files back (through the dataport nodes)
rsync -av "$WS/data/baselines/forward_selection_parts/" data/baselines/forward_selection_parts/
rsync -av "$WS/results/evaluation/TabPFN/parts/" results/evaluation/TabPFN/parts/

# forward selection: writes data/baselines/forward_selection.json (+ _meta.json with the
# CV AUC per step); keep a copy of the old 10-gene file if you want to compare
cp data/baselines/forward_selection.json data/baselines/forward_selection_k10_2026-11.json
python -m llm_featsel.build_forward_selection --merge --force
make evaluation figures                  # LogisticRegression, forward selection now k = 1..20

# TabPFN: statistics from all parts -> results/evaluation/TabPFN/, figures -> results/figures_TabPFN/
python -m llm_featsel.phase2b_ml_evaluation --config config/hpc_tabpfn.yaml --merge
make figures CONFIG=config/hpc_tabpfn.yaml
```

Both merges stop with an error if a part is missing or the parts do not cover all
configured datasets.
