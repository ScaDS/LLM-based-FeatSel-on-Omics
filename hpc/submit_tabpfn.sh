#!/bin/bash
# Phase 2b with TabPFN (no forward selection; config/hpc_tabpfn.yaml) on Capella or Alpha.
# Submit from a login node of that cluster, in the repository root:  bash hpc/submit_tabpfn.sh
# One single-GPU job per part; each part handles every TOTAL_PARTS-th dataset (102
# datasets) with WORKERS TabPFN processes sharing the GPU and writes
# results/evaluation/TabPFN/parts/part_<i>-of-<N>.{parquet,json}.
# When all parts are done, copy results/evaluation/TabPFN/parts/ to the local repo and
# merge there (statistics + figures run locally, see hpc/README.md):
#   python -m llm_featsel.phase2b_ml_evaluation --config config/hpc_tabpfn.yaml --merge

ACCOUNT="p_XXXX"          # TODO: ZIH project account
cluster="capella"         # capella (H100, up to 14 CPUs / GPU) | alpha (A100, up to 6 CPUs / GPU)
total_parts=17            # 17 jobs x 6 datasets; keep datasets per part >= workers
if [ "$cluster" == "capella" ]; then
	workers=6; cpus=12; mem="120G"
else
	workers=6; cpus=6;  mem="100G"
fi
run_time="06:00:00"       # estimate ~1 h per part at ~3.4 fits/s (measured locally); margin for slower nodes

# Smoke test first (one dataset, ~20 min):  total_parts=102; select_parts_list=(0)
# Fallback: rerun only specific parts; uncomment both lines and comment out the full loop.
# select_parts_list=(0)
# for i in "${select_parts_list[@]}"; do
mkdir -p results/logs/slurm
for i in $(seq 0 $((total_parts - 1))); do
	echo "Submitting TabPFN part $i of $total_parts on $cluster"
	sbatch <<-EOT
	#!/bin/bash
	#SBATCH --job-name=llmfs_tabpfn_${i}
	#SBATCH --output=./results/logs/slurm/tabpfn_%j_part${i}.out
	#SBATCH --error=./results/logs/slurm/tabpfn_%j_part${i}.err
	#SBATCH --nodes=1
	#SBATCH --ntasks=1
	#SBATCH --cpus-per-task=${cpus}
	#SBATCH --mem=${mem}
	#SBATCH --gres=gpu:1
	#SBATCH --time=${run_time}
	#SBATCH --account=${ACCOUNT}

	module purge
	module load release/25.06
	source .venv/bin/activate
	set -a; source .env; set +a                    # TABPFN_TOKEN
	export TABPFN_MODEL_CACHE_DIR="\$PWD/.tabpfn_cache" HF_HOME="\$PWD/.hf_cache"
	export OMP_NUM_THREADS=$((cpus / workers)) OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # CPU threads per TabPFN worker
	nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
	python -m llm_featsel.phase2b_ml_evaluation --config config/hpc_tabpfn.yaml \
	    --part ${i} --total-parts ${total_parts} --n-jobs ${workers}
	exit 0
	EOT
done
