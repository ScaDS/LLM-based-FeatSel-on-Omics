#!/bin/bash
# One-time setup of the Python environment on a ZIH cluster, run on a LOGIN node
# from the repository root (see hpc/README.md):
#   bash hpc/setup_env.sh cpu     # Barnard: forward selection
#   bash hpc/setup_env.sh gpu     # Capella / Alpha: phase 2b with TabPFN
# Creates .venv with uv (uv brings its own Python 3.13, independent of the modules).
set -euo pipefail
kind=${1:?usage: bash hpc/setup_env.sh cpu|gpu}

module purge
module load release/25.06

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

uv venv --python 3.13 .venv
source .venv/bin/activate

case "$kind" in
  cpu)
    uv pip install -e ".[fs]"
    ;;
  gpu)
    # Same versions as the local reference run (RTX 5060 Ti): torch 2.10.0 (CUDA 12.8
    # build, needs NVIDIA driver >= 570) and TabPFN 10.2.0.
    uv pip install -e "." "tabpfn==10.2.0"
    uv pip install "torch==2.10.0+cu128" --index-url https://download.pytorch.org/whl/cu128 \
        --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
    # Download the TabPFN weights once (compute nodes may have no internet). Needs
    # TABPFN_TOKEN in .env (license accepted at https://ux.priorlabs.ai).
    set -a; source .env; set +a
    export TABPFN_MODEL_CACHE_DIR="$PWD/.tabpfn_cache" HF_HOME="$PWD/.hf_cache"
    CUDA_VISIBLE_DEVICES="" python - <<'EOF'
import numpy as np
from tabpfn import TabPFNClassifier
X = np.random.default_rng(0).normal(size=(40, 3)); y = (X[:, 0] > 0).astype(int)
TabPFNClassifier(device="cpu", random_state=0).fit(X, y).predict_proba(X)
print("TabPFN weights cached")
EOF
    ;;
  *) echo "unknown kind: $kind (cpu|gpu)"; exit 1 ;;
esac

python -c "import llm_featsel, sklearn; print('llm_featsel ok, scikit-learn', sklearn.__version__)"
