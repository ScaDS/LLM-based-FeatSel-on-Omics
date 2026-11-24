#!/bin/bash
# One-time setup, on a Capella LOGIN node, from the repository root in $HOME:
#   bash hpc/setup_env.sh
# Home is shared, so the same .venv serves Barnard (forward selection) and
# Capella / Alpha (TabPFN). uv brings its own Python 3.13 (no modules needed).
# Afterwards download the inputs into the workspace (see hpc/README.md).
set -euo pipefail
source hpc/_env.sh

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
export UV_CACHE_DIR="$LLMFS_DATA_ROOT/.uv_cache"      # keep the home quota free

uv venv --python 3.13 .venv
source .venv/bin/activate
# Same versions as the local reference run: torch 2.10.0 (CUDA 12.8 build, NVIDIA
# driver >= 570) and TabPFN 10.2.0; mlxtend for forward selection.
uv pip install -e ".[fs]" "tabpfn==10.2.0"
uv pip install "torch==2.10.0+cu128" --index-url https://download.pytorch.org/whl/cu128 \
    --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match

# Download the TabPFN weights once (compute nodes may have no internet). Needs
# TABPFN_TOKEN in .env (license accepted at https://ux.priorlabs.ai).
CUDA_VISIBLE_DEVICES="" python - <<'EOF'
import numpy as np
from tabpfn import TabPFNClassifier
X = np.random.default_rng(0).normal(size=(40, 3)); y = (X[:, 0] > 0).astype(int)
TabPFNClassifier(device="cpu", random_state=0).fit(X, y).predict_proba(X)
print("TabPFN weights cached")
EOF
python -c "import llm_featsel, mlxtend, tabpfn, torch; print('ok: mlxtend', mlxtend.__version__, '| tabpfn', tabpfn.__version__, '| torch', torch.__version__)"
