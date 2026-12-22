#!/bin/bash
# SLURM array template (e.g. Compute Canada / Digital Research Alliance): one run per array task, 3 methods x 3 seeds.
# Edit the #SBATCH lines for your cluster and allocation, then, FROM THE REPOSITORY ROOT:
#   sbatch experiments/dubins_pa/slurm_array.sh orig  <outdir> [extra flags for run_one.sh...]
# Task i -> method = METHODS[i % 3], seed = i / 3. One GPU (or a GPU slice) per task; the networks are small, so a MIG
# slice / small GPU is enough where the cluster offers one. Expected time per task on a dedicated 4090-class GPU:
# ~1 h (adv, sticky), ~2-3 h (nominal: the diffusion nominal is sampled inside the training rollouts).
#SBATCH --job-name=dubins-pa
#SBATCH --array=0-8
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%A_%a.out
##SBATCH --account=def-<supervisor>      # Compute Canada: your allocation
set -euo pipefail
MAP=$1; OUT=$2; shift 2
METHODS=(nominal adv sticky)
M=${METHODS[$((SLURM_ARRAY_TASK_ID % 3))]}; SEED=$((SLURM_ARRAY_TASK_ID / 3))
# Environment (adjust): e.g. on Compute Canada
#   module load python/3.10 cuda; source ~/envs/latent_cbf/bin/activate
export WANDB_MODE=${WANDB_MODE:-offline}   # compute nodes usually have no internet
REPO=${SLURM_SUBMIT_DIR:?submit from the repository root}   # sbatch runs a spooled copy of this script
# --resume 1: a requeued / preempted / resubmitted task continues from its last iteration (fresh start if no checkpoint)
bash "$REPO/experiments/dubins_pa/run_one.sh" "$MAP" "$M" "$SEED" "$OUT" "$@" --resume 1
