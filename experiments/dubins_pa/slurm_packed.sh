#!/bin/bash
# SLURM job that runs SEVERAL Dubins runs side by side on ONE GPU (a single run uses a small part of a GPU; ~7 share an
# RTX 4090 well). Written for Trillium (Digital Research Alliance of Canada); adjust the #SBATCH lines elsewhere.
#
# Usage, FROM THE REPOSITORY ROOT (the job finds the repo through the submit directory):
#   sbatch --account=def-<supervisor> --output=$SCRATCH/dubins-%j.out experiments/dubins_pa/slurm_packed.sh RUNS_FILE
# RUNS_FILE: one run per line, '#' comments allowed:
#   <map: orig|gapwide> <method: nominal|adv|sticky> <seed> <outdir> [extra flags for run_one.sh ...]
# e.g.  orig adv 0 /scratch/me/dubins/greedy --greedy-safe 1 --greedy-adv 1 --adv-v-param margin
# All lines start at once, so the file's length is the number of runs on the GPU (~12 per H100 with MPS, see below). Every run gets --resume 1 and saves its
# full state after each iteration: resubmitting the same RUNS_FILE after a time limit continues every run where it stopped,
# and runs that already finished (their log has the final "[bust]" line) are skipped.
#
# Environment: VENV (default <repo>/.venv), NOMINALS_ROOT (default <repo>/data/dubins_pa_nominals; holds <map>/dp_bot.pt
# and <map>/dp_top.pt). Ground truth: <repo>/data/dubins_vq (see README.md, "Data").
# Trillium notes: GPU jobs get a quarter node per GPU (24 cores, 1 H100); max 24 h on 'compute', 2 h on 'debug'
# (sbatch -p debug -t 0:30:00 ... for tests). Write outputs and the job log to $SCRATCH.
#SBATCH --job-name=dubins-pa
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
set -uo pipefail
RUNS=${1:?usage: sbatch ... slurm_packed.sh RUNS_FILE}
REPO=${SLURM_SUBMIT_DIR:?submit from the repository root}   # sbatch runs a spooled copy of this script
module load StdEnv/2023 python/3.10.13 2>/dev/null || true     # Alliance clusters; harmless elsewhere
source "${VENV:-$REPO/.venv}/bin/activate"
export WANDB_MODE=offline DUBINS_DEV=cuda OMP_NUM_THREADS=1
# CUDA MPS (on by default; MPS=0 to disable): lets the runs' small GPU kernels execute concurrently instead of taking
# turns. Benchmark 2026-12-22 on one H100: 6 runs without MPS 5.2 run-iterations/min (12 runs: no gain); 12 runs with MPS
# 39 (7.6x); 18 runs with MPS 39 (saturated). So pack ~12 runs per GPU.
if [ "${MPS:-1}" = 1 ] && command -v nvidia-cuda-mps-control >/dev/null; then
  export CUDA_MPS_PIPE_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps_pipe_${SLURM_JOB_ID:-$$} CUDA_MPS_LOG_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps_log_${SLURM_JOB_ID:-$$}
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d && echo "[$(date +%T)] CUDA MPS daemon started" && trap 'echo quit | nvidia-cuda-mps-control' EXIT
fi
NR=${NOMINALS_ROOT:-$REPO/data/dubins_pa_nominals}
echo "[$(date +%T)] job $SLURM_JOB_ID on $(hostname), GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
n=0
while read -r map m s out rest; do
  [[ -z "${map:-}" || "$map" == \#* ]] && continue
  mkdir -p "$out"; log=$out/${m}_s$s.log
  if grep -q '^\[bust\]' "$log" 2>/dev/null; then echo "$map $m s$s ($out): already finished, skipped"; continue; fi
  NOMINALS=$NR/$map bash "$REPO/experiments/dubins_pa/run_one.sh" "$map" "$m" "$s" "$out" $rest --resume 1 >> "$log" 2>&1 &
  n=$((n + 1)); sleep 2
done < "$RUNS"
echo "[$(date +%T)] started $n runs"
wait
echo "[$(date +%T)] all runs exited"
for f in $(awk '!/^#/ && NF {print $4 "/" $2 "_s" $3 ".log"}' "$RUNS"); do
  echo "$f: $(grep -c '^\[conc\]' "$f" 2>/dev/null) evals, finished=$(grep -c '^\[bust\]' "$f" 2>/dev/null), errors=$(grep -c Traceback "$f" 2>/dev/null)"
done
