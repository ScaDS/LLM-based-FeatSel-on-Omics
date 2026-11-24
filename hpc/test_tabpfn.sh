#!/bin/bash
# Quick test of the TabPFN Slurm jobs on Capella or Alpha (from the repository root):
#   bash hpc/test_tabpfn.sh
# Job 1 (function, ~10-15 min): part 43 of 102 = one small dataset (PFS / Cholangiocarcinoma).
# Job 2 (timing): part 0 of 17 = a real part of the full run (6 datasets, 6 workers);
#   its run time is the expected run time per job of hpc/submit_tabpfn.sh.
# Outputs: results/evaluation_test/TabPFN/parts/ (config/hpc_tabpfn_test.yaml).
source hpc/_env.sh
cluster="capella"         # capella (H100, up to 14 CPUs / GPU) | alpha (A100, up to 6 CPUs / GPU)
if [ "$cluster" == "capella" ]; then cpus=12; mem="120G"; else cpus=6; mem="100G"; fi
workers=6

for spec in "43 102 00:45:00" "0 17 04:00:00"; do
	read -r i total run_time <<< "$spec"
	sbatch <<-EOT
	#!/bin/bash
	#SBATCH --job-name=llmfs_tabpfn_test_${i}of${total}
	#SBATCH --output=${SLURM_LOGS}/tabpfn_test_%j_part${i}of${total}.out
	#SBATCH --error=${SLURM_LOGS}/tabpfn_test_%j_part${i}of${total}.err
	#SBATCH --nodes=1
	#SBATCH --ntasks=1
	#SBATCH --cpus-per-task=${cpus}
	#SBATCH --mem=${mem}
	#SBATCH --gres=gpu:1
	#SBATCH --time=${run_time}
	#SBATCH --account=${ACCOUNT}

	source .venv/bin/activate
	set -a; source .env; set +a                 # LLMFS_DATA_ROOT, TABPFN_TOKEN (read at run time, not stored in the job script)
	export TABPFN_MODEL_CACHE_DIR="\$PWD/.tabpfn_cache" HF_HOME="\$PWD/.hf_cache"
	export OMP_NUM_THREADS=$((cpus / workers)) OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
	nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
	python -m llm_featsel.phase2b_ml_evaluation --config config/hpc_tabpfn_test.yaml \
	    --part ${i} --total-parts ${total} --n-jobs ${workers}
	EOT
done
