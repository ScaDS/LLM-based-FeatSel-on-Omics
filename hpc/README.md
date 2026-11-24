# Running on the ZIH HPC clusters (TU Dresden)

Two independent runs, split into single-node Slurm jobs. The clusters compute only the
expensive parts; merging, statistics and figures run on the local machine.

| Run | Cluster | Jobs | Output per job (in the workspace) | Estimate |
|---|---|---|---|---|
| Forward selection, k = 1..20, fresh for all 102 datasets | Barnard (CPU) | 34 x 26 cores | `data/baselines/forward_selection_parts/part_<i>-of-<N>.json` | 11-15 min per dataset (Barnard test), ~1-1.5 h per job |
| Phase 2b with TabPFN (LLM, RAG, random, expert; no forward selection) | Capella (H100) or Alpha (A100) | 17 x 1 GPU | `results/evaluation/TabPFN/parts/part_<i>-of-<N>.{parquet,json}` | ~140k fits, ~15 min per job expected on Capella (test: 198 s for one small dataset) |

Estimates come from local measurements (12-core desktop; RTX 5060 Ti with 6 TabPFN
workers at 3.4 fits/s); the test scripts give the cluster numbers. Both runs split
the datasets round-robin (sorted by target, cancer type), so parts are of similar size.

**Layout.** The home directory is shared by Barnard, Capella and Alpha: the repository,
`.venv`, `.env` and the TabPFN weights live there, set up once. Data and results live
in a workspace named in `.env` (`LLMFS_DATA_ROOT`); the code resolves every data and
results path against it. Use a workspace on `horse`, which Barnard and Capella both
mount (the I/O of these jobs is small: each job reads a few datasets once and writes
one small file per part).

## 1. One-time setup (Capella login node)

```bash
ws_allocate -F horse llmfs 30            # see `ws_allocate --help`
cd ~ && git clone https://github.com/ScaDS/LLM-based-FeatSel-on-Omics.git
cd LLM-based-FeatSel-on-Omics
git checkout hpc-runs                    # until the branch is merged into main
cat >> .env <<'EOF'
LLMFS_DATA_ROOT=/data/horse/ws/<user>-llmfs
TABPFN_TOKEN=<key from https://ux.priorlabs.ai/account, license accepted>
EOF
bash hpc/setup_env.sh
```

`setup_env.sh` creates `.venv` with uv (Python 3.13, mlxtend, TabPFN 10.2.0, torch
2.10.0+cu128 as in the local reference run) and downloads the TabPFN weights into
`.tabpfn_cache/`, since compute nodes may have no internet. uv's package cache goes to
the workspace to spare the home quota.

## 2. Input data (Nextcloud download into the workspace)

```bash
source .venv/bin/activate && set -a && source .env && set +a
python -m llm_featsel.download            # data/ + results/ -> $LLMFS_DATA_ROOT
```

The Nextcloud archive contains the revised expert lists (checked: identical to the
local file). Forward selection needs `data/tcga`; TabPFN needs `data/` (datasets, HGNC,
expert lists) and `results/responses*` (LLM and RAG answers). Login nodes stop
processes after 600 s; if the download (~5.5 GB) is killed, run the same command in a
short Slurm job (if compute nodes have internet) or through the Datamover.

## 3. Test, then submit

From the repository root (`~/LLM-based-FeatSel-on-Omics`):

```bash
# Barnard login node
bash hpc/test_forward_selection.sh       # 2 jobs, 3 genes: a small (83) and the largest (1,081 samples) dataset
bash hpc/submit_forward_selection.sh     # 34 jobs

# Capella (or Alpha: set cluster="alpha" in both scripts)
bash hpc/test_tabpfn.sh                  # 1 small dataset (~15 min) + 1 real part of 6 datasets (timing)
bash hpc/submit_tabpfn.sh                # 17 jobs
```

Test outputs go to `data/baselines/forward_selection_parts_test/` and
`results/evaluation_test/` (`config/hpc_tabpfn_test.yaml`), so they never mix with
the full runs. From the tests, set `run_time` in the submit scripts: forward selection
= seconds per dataset x 20/3 x 3 datasets; TabPFN = run time of part 0 of 17. Slurm logs
go to `$LLMFS_DATA_ROOT/results/logs/slurm/`. Rerun failed or timed-out parts with
`select_parts_list`; a resubmitted forward-selection part skips finished datasets.

Capella allows up to 14 CPUs per GPU, Alpha 6. TabPFN's per-fit cost is mostly CPU
overhead, so several processes share one GPU (`workers`); keep the datasets per part
(102 / `total_parts`) at least as large as `workers`.

## 4. Back on the local machine: merge, evaluate, plot

Copy the part folders from the workspace into the local repository (same paths), e.g.
through the dataport nodes:

```bash
WS=<user>@dataport1.hpc.tu-dresden.de:/data/horse/ws/<user>-llmfs
rsync -av "$WS/data/baselines/forward_selection_parts/" data/baselines/forward_selection_parts/
rsync -av "$WS/results/evaluation/TabPFN/parts/" results/evaluation/TabPFN/parts/
```

```bash
# forward selection -> data/baselines/forward_selection.json (+ _meta.json: CV AUC per step)
cp data/baselines/forward_selection.json data/baselines/forward_selection_k10_2026-11.json
python -m llm_featsel.build_forward_selection --merge --force
make evaluation figures                  # LogisticRegression; forward selection now k = 1..20

# TabPFN -> results/evaluation/TabPFN/ (statistics), figures -> results/figures_TabPFN/
python -m llm_featsel.phase2b_ml_evaluation --config config/hpc_tabpfn.yaml --merge
make figures CONFIG=config/hpc_tabpfn.yaml
```

Both merges stop with an error if a part is missing or the parts do not cover all
configured datasets. Locally, `LLMFS_DATA_ROOT` is not set, so everything stays in the
repository.
