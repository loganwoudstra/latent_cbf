#!/bin/bash
# Run every line of a runs file side by side on THIS machine's GPU, with CUDA MPS (lab machines; the local counterpart of
# slurm_packed.sh). Launch from the repository root, e.g. with the lab's rjob:
#   rjob start <host> <name> bash experiments/dubins_pa/local_packed.sh RUNS_FILE
# RUNS_FILE: one run per line, '#' comments allowed:
#   <map: orig|gapwide> <method: nominal|adv|sticky> <seed> <outdir> [extra flags for run_one.sh ...]
# All lines start at once. Every run gets --resume 1 (restarting this script continues each run; finished runs, whose log
# has the final "[bust]" line, are skipped).
# CUDA MPS (on by default; MPS=0 to disable) lets the runs' small GPU kernels execute concurrently instead of taking turns
# (one H100, 2026-12-22: 12 runs with MPS did 7.6x the work of 6 without). The MPS daemon is this user's own, with its own
# pipe directory: other users' GPU processes are not affected.
# Nominal policies: NOMINALS_ROOT/<map> if set, else <repo>/data/dubins_pa_nominals/<map>, else the lab layout
# (orig: logs/dubins_pa/orig, gapwide: logs/dubins_pa).
set -uo pipefail
RUNS=${1:?usage: local_packed.sh RUNS_FILE}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "${VENV:-$REPO/.venv}/bin/activate"
export DUBINS_DEV=cuda OMP_NUM_THREADS=1 WANDB_MODE=${WANDB_MODE:-offline}
if [ "${MPS:-1}" = 1 ] && command -v nvidia-cuda-mps-control >/dev/null; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/${USER}_mps_pipe_$$ CUDA_MPS_LOG_DIRECTORY=/tmp/${USER}_mps_log_$$
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d && echo "[$(date +%T)] CUDA MPS daemon started" \
    && trap 'echo quit | nvidia-cuda-mps-control; rm -rf "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"' EXIT
fi
nominals() {  # map -> folder with dp_bot.pt / dp_top.pt
  if [ -n "${NOMINALS_ROOT:-}" ]; then echo "$NOMINALS_ROOT/$1"
  elif [ -d "$REPO/data/dubins_pa_nominals/$1" ]; then echo "$REPO/data/dubins_pa_nominals/$1"
  elif [ "$1" = orig ]; then echo "$REPO/logs/dubins_pa/orig"; else echo "$REPO/logs/dubins_pa"; fi
}
echo "[$(date +%T)] $(hostname), GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
n=0
while read -r map m s out rest; do
  [[ -z "${map:-}" || "$map" == \#* ]] && continue
  mkdir -p "$out"; log=$out/${m}_s$s.log
  if grep -q '^\[bust\]' "$log" 2>/dev/null; then echo "$map $m s$s ($out): already finished, skipped"; continue; fi
  NOMINALS=$(nominals "$map") bash "$REPO/experiments/dubins_pa/run_one.sh" "$map" "$m" "$s" "$out" $rest --resume 1 >> "$log" 2>&1 &
  n=$((n + 1)); sleep 2
done < "$RUNS"
echo "[$(date +%T)] started $n runs"
wait
echo "[$(date +%T)] all runs exited"
for f in $(awk '!/^#/ && NF {print $4 "/" $2 "_s" $3 ".log"}' "$RUNS"); do
  echo "$f: $(grep -c '^\[conc\]' "$f" 2>/dev/null) evals, finished=$(grep -c '^\[bust\]' "$f" 2>/dev/null), errors=$(grep -c Traceback "$f" 2>/dev/null)"
done
