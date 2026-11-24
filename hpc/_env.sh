# Sourced by the hpc/*.sh scripts (run them from the repository root in $HOME, which
# is shared by Barnard, Capella and Alpha). Loads .env and checks the settings.
#   .env:  LLMFS_DATA_ROOT=/data/horse/ws/<user>-<name>   # workspace holding data/ and results/
#          TABPFN_TOKEN=...                                 # TabPFN runs only
set -a; source .env; set +a
: "${LLMFS_DATA_ROOT:?set LLMFS_DATA_ROOT (workspace for data/ and results/) in .env}"
ACCOUNT="p_scads_autoencodix"
SLURM_LOGS="$LLMFS_DATA_ROOT/results/logs/slurm"
mkdir -p "$SLURM_LOGS"
# TabPFN weights and Hugging Face cache in the (shared) home, next to .venv
export TABPFN_MODEL_CACHE_DIR="$PWD/.tabpfn_cache" HF_HOME="$PWD/.hf_cache"
