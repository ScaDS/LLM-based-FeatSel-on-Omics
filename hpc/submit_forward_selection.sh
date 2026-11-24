#!/bin/bash
# Forward selection (k = 1..20, fresh run for all 102 datasets) on Barnard (CPU).
# From the repository root on a Barnard login node:  bash hpc/submit_forward_selection.sh
# Test first with hpc/test_forward_selection.sh.
# One job per part; each part handles every total_parts-th dataset and writes
# $LLMFS_DATA_ROOT/data/baselines/forward_selection_parts/part_<i>-of-<N>.json after
# every dataset. A resubmitted part skips the datasets it has finished.
# Afterwards: copy the parts to the local repository and merge there (hpc/README.md).
source hpc/_env.sh
total_parts=34            # 34 jobs x 3 datasets
cpus=26                   # 4 jobs per 104-core Barnard node
run_time="03:00:00"       # Barnard test: 102-133 s for 3 genes -> 11-15 min per dataset at k = 20; x2 for later (larger) steps, 3 datasets, x2 margin
n_features=20

# Fallback: rerun only specific parts (e.g. after a time-out); uncomment both lines
# and comment out the full loop below.
# select_parts_list=(3 17)
# for i in "${select_parts_list[@]}"; do
for i in $(seq 0 $((total_parts - 1))); do
	echo "Submitting forward-selection part $i of $total_parts"
	sbatch <<-EOT
	#!/bin/bash
	#SBATCH --job-name=llmfs_fs_${i}
	#SBATCH --output=${SLURM_LOGS}/fs_%j_part${i}.out
	#SBATCH --error=${SLURM_LOGS}/fs_%j_part${i}.err
	#SBATCH --nodes=1
	#SBATCH --ntasks=1
	#SBATCH --cpus-per-task=${cpus}
	#SBATCH --mem-per-cpu=2000
	#SBATCH --time=${run_time}
	#SBATCH --account=${ACCOUNT}

	source .venv/bin/activate
	set -a; source .env; set +a                 # LLMFS_DATA_ROOT
	export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # parallelism via joblib processes
	python -m llm_featsel.build_forward_selection --part ${i} --total-parts ${total_parts} \
	    --n-features ${n_features} --n-jobs ${cpus}
	EOT
done
