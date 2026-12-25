#!/bin/bash
# Example SLURM array job for code grading with the Apptainer/Singularity backend.
# Usage: sbatch --array=0-N%K slurm_grade.sh /path/to/shards   (shard_<i>.jsonl -> graded_<i>.jsonl)
# Set REPO to a checkout of this repository and GRADERS_SIF_DIR to the directory that holds the images.
#SBATCH --job-name=grade
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=grade_%A_%a.log
set -euo pipefail
SHARDS=$1
i=${SLURM_ARRAY_TASK_ID}
export GRADERS_BACKEND=apptainer
export GRADERS_SIF_DIR=${GRADERS_SIF_DIR:-$HOME/graders/sif}
export GRADERS_SCRATCH=${TMPDIR:-/tmp}              # node-local scratch for per-execution /tmp dirs
export GRADERS_APPTAINER_CGROUPS=${GRADERS_APPTAINER_CGROUPS:-auto}
cd "${REPO:?set REPO to the repository root}"        # contains the `graders` package
python3 -m graders selfcheck                         # refuses to grade if the sandbox is not isolated
python3 -m graders grade-file "$SHARDS/shard_${i}.jsonl" "$SHARDS/graded_${i}.jsonl" --parallel $((SLURM_CPUS_PER_TASK - 1))
