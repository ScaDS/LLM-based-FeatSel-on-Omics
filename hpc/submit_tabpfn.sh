#!/bin/bash
# Phase 2b with TabPFN (no forward selection; config/hpc_tabpfn.yaml) on Capella or Alpha.
# From the repository root on a login node of that cluster:  bash hpc/submit_tabpfn.sh
# Test first with hpc/test_tabpfn.sh.
# One single-GPU job per part; each part handles every total_parts-th dataset with
# `workers` TabPFN processes sharing the GPU and writes
# $LLMFS_DATA_ROOT/results/evaluation/TabPFN/parts/part_<i>-of-<N>.{parquet,json}.
# Afterwards: copy the parts to the local repository and merge there (hpc/README.md).
source hpc/_env.sh
cluster="capella"         # capella (H100, up to 14 CPUs / GPU) | alpha (A100, up to 6 CPUs / GPU)
total_parts=17            # 17 jobs x 6 datasets; keep datasets per part >= workers
workers=6
if [ "$cluster" == "capella" ]; then cpus=12; mem="120G"; else cpus=6; mem="100G"; fi
run_time="02:00:00"       # Capella test: 1 small dataset in 198 s (3.6x local); ~15 min expected per part, ample margin

# Fallback: rerun only specific parts; uncomment both lines and comment out the full loop.
# select_parts_list=(0)
# for i in "${select_parts_list[@]}"; do
for i in $(seq 0 $((total_parts - 1))); do
	echo "Submitting TabPFN part $i of $total_parts on $cluster"
	sbatch <<-EOT
	#!/bin/bash
	#SBATCH --job-name=llmfs_tabpfn_${i}
	#SBATCH --output=${SLURM_LOGS}/tabpfn_%j_part${i}.out
	#SBATCH --error=${SLURM_LOGS}/tabpfn_%j_part${i}.err
	#SBATCH --nodes=1
	#SBATCH --ntasks=1
	#SBATCH --cpus-per-task=${cpus}
	#SBATCH --mem=${mem}
	#SBATCH --gres=gpu:1
	#SBATCH --time=${run_time}
	#SBATCH --account=${ACCOUNT}

	source .venv/bin/activate
	set -a; source .env; set +a                 # LLMFS_DATA_ROOT, TABPFN_TOKEN (read at run time)
	export TABPFN_MODEL_CACHE_DIR="\$PWD/.tabpfn_cache" HF_HOME="\$PWD/.hf_cache"
	export OMP_NUM_THREADS=$((cpus / workers)) OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # CPU threads per TabPFN worker
	nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
	python -m llm_featsel.phase2b_ml_evaluation --config config/hpc_tabpfn.yaml \
	    --part ${i} --total-parts ${total_parts} --n-jobs ${workers}
	EOT
done
