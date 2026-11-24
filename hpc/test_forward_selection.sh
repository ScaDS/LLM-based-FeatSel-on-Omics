#!/bin/bash
# Quick test of the forward-selection Slurm jobs on Barnard (from the repository root):
#   bash hpc/test_forward_selection.sh
# Two jobs, 3 genes each, on the smallest-but-one and the largest kind of dataset:
#   part 12 of 102: PATH_M_STAGE / Pancreatic Cancer (83 samples)
#   part 41 of 102: PFS_STATUS / Breast Cancer (1,081 samples)
# Output goes to data/baselines/forward_selection_parts_test/ (never mixed with the full
# run). The .out log prints seconds per dataset; x 20/3 = time per dataset at k = 20.
source hpc/_env.sh
cpus=26
for i in 12 41; do
	sbatch <<-EOT
	#!/bin/bash
	#SBATCH --job-name=llmfs_fs_test_${i}
	#SBATCH --output=${SLURM_LOGS}/fs_test_%j_part${i}.out
	#SBATCH --error=${SLURM_LOGS}/fs_test_%j_part${i}.err
	#SBATCH --nodes=1
	#SBATCH --ntasks=1
	#SBATCH --cpus-per-task=${cpus}
	#SBATCH --mem-per-cpu=2000
	#SBATCH --time=01:00:00
	#SBATCH --account=${ACCOUNT}

	source .venv/bin/activate
	set -a; source .env; set +a                 # LLMFS_DATA_ROOT
	export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
	python -m llm_featsel.build_forward_selection --part ${i} --total-parts 102 --n-features 3 \
	    --n-jobs ${cpus} --parts-dir data/baselines/forward_selection_parts_test
	EOT
done
