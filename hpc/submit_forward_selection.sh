#!/bin/bash
# Forward selection (k = 1..20, fresh run for all datasets) on Barnard (CPU).
# Submit from a Barnard login node, in the repository root:  bash hpc/submit_forward_selection.sh
# One job per part; each part handles every TOTAL_PARTS-th dataset (102 datasets) and
# writes data/baselines/forward_selection_parts/part_<i>-of-<N>.json after every
# dataset. A resubmitted part skips the datasets it has finished.
# When all parts are done, copy data/baselines/forward_selection_parts/ to the local repo
# and merge there (see hpc/README.md):
#   python -m llm_featsel.build_forward_selection --merge --force

ACCOUNT="p_XXXX"          # TODO: ZIH project account
total_parts=34            # 34 jobs x 3 datasets
cpus=26                   # 4 jobs fit on one 104-core Barnard node
run_time="08:00:00"       # estimate ~25 min per dataset at 26 cores; generous margin
n_features=20

# Fallback: rerun only specific parts (e.g. after a time-out); uncomment both lines
# and comment out the full loop below.
# select_parts_list=(3 17)
# for i in "${select_parts_list[@]}"; do
mkdir -p results/logs/slurm
for i in $(seq 0 $((total_parts - 1))); do
	echo "Submitting forward-selection part $i of $total_parts"
	sbatch <<-EOT
	#!/bin/bash
	#SBATCH --job-name=llmfs_fs_${i}
	#SBATCH --output=./results/logs/slurm/fs_%j_part${i}.out
	#SBATCH --error=./results/logs/slurm/fs_%j_part${i}.err
	#SBATCH --nodes=1
	#SBATCH --ntasks=1
	#SBATCH --cpus-per-task=${cpus}
	#SBATCH --mem-per-cpu=2000
	#SBATCH --time=${run_time}
	#SBATCH --account=${ACCOUNT}

	module purge
	module load release/25.06
	source .venv/bin/activate
	export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # parallelism via joblib processes
	python -m llm_featsel.build_forward_selection --part ${i} --total-parts ${total_parts} \
	    --n-features ${n_features} --n-jobs ${cpus}
	exit 0
	EOT
done
