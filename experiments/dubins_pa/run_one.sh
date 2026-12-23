#!/bin/bash
# One policy-agnostic-filter training run (state-space Dubins, concurrent mode). Usable on a lab machine or inside a SLURM
# array task (experiments/dubins_pa/slurm_array.sh). Run from anywhere; paths are repo-relative.
#
#   bash experiments/dubins_pa/run_one.sh <map: orig|gapwide> <method: nominal|adv|sticky> <seed> <outdir> [extra flags...]
#
# Defaults = the current main configuration (2026-12-22): no near-miss set, 20k random warm-up, 100k V_safe updates
# (50 iterations x 2000), tau 0.02, one-step adversary at 2:1 vs pi_safe (2000 adversary updates / iteration, pi_safe every
# 2nd V_safe update; runs before 2026-12-22 used 1000 / every update = 1:2), adversary trained on V_safe's rollout
# states, one policy per rollout, data-policy rollouts through the filter (adv / sticky), margin-structured V_safe
# (V_safe = l - softplus(net)). Extra flags are appended and override, e.g.
#   --adv-v-param margin            margin-structured V_adv too
#   --pis-every 1 --conc-adv-updates 1000   the old 1:2 rate (adversary at half pi_safe's update rate)
#   --margin-init-bias 0            start the margin correction at c ~ 0.69
#   --v-param free                  the earlier unconstrained V_safe
#   --greedy-safe 1 --greedy-adv 1  critic-only actors: pi_safe = argmax, adversary = argmin over 21 turn rates
#   --resume 1                      continue from <tag>_resume.pt (full training state, saved every iteration)
# Environment: PYTHON (interpreter; default: python on PATH, else <repo>/.venv/bin/python); DUBINS_DEV (cuda | cpu, default cuda); NOMINALS (folder holding dp_bot.pt / dp_top.pt for this map, default
# data/dubins_pa_nominals/<map>; train them with scripts/dubins_state_dp.py, see README.md).
set -euo pipefail
MAP=$1; METHOD=$2; SEED=$3; OUT=$4; shift 4
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DV=$REPO/data/dubins_vq
NOM=$(realpath -m "${NOMINALS:-$REPO/data/dubins_pa_nominals/$MAP}")
OUT=$(realpath -m "$OUT")   # absolute: the script cds into src/latent_cbf below
TAG=$([ "$MAP" = orig ] && echo "" || echo "_$MAP")
for f in "$DV/vstar$TAG.pt" "$DV/viab$TAG.pt" "$DV/ra$TAG.pt" "$NOM/dp_bot.pt" "$NOM/dp_top.pt"; do
  [ -f "$f" ] || { echo "missing $f (see experiments/dubins_pa/README.md, 'Data')" >&2; exit 1; }
done
DB=$NOM/dp_bot.pt; DT=$NOM/dp_top.pt
T="dp_bot=$DB:bot,dp_bot_mirror=$DB:top:mirror,dp_top=$DT:top,dp_top_mirror=$DT:bot:mirror,greedy_bot=greedy:bot,greedy_top=greedy:top,random=random:all,sticky=sticky:all"
case $METHOD in
  nominal) M="--adv-policy nominal --conc-nominal $DB";;   # online LatentCBF recipe (V_safe rollouts 50/50 pi_safe / nominal)
  adv)     M="--filter-rollouts 1 --adv-policy learned";;  # adversarial data policy
  sticky)  M="--filter-rollouts 1 --adv-policy sticky";;   # random-driving control
  *) echo "unknown method $METHOD" >&2; exit 1;;
esac
mkdir -p "$OUT"
cd "$REPO/src/latent_cbf"
PY=${PYTHON:-$(command -v python || echo "$REPO/.venv/bin/python")}   # active env's python, else the repo's .venv
exec env DUBINS_DEV=${DUBINS_DEV:-cuda} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} "$PY" scripts/dubins_filter_rl.py \
  --out "$OUT" --tag "$METHOD" --seed "$SEED" --geom "$MAP" --vstar "$DV/vstar$TAG.pt" \
  --train-filter 0 --cbf-reward 0 --eval-safe 1 --safety-states replay --v-bound 1 --sticky 1 --offline-eps 0 \
  --goal-band=-0.6,0 --no-nominal 1 --offline-filter none --offline-steps 20000 --offline-updates 0 --tau 0.02 \
  --concurrent 1 --conc-iters 50 --conc-safety-updates 2000 --conc-collect 2000 --conc-evals 10 --h-task 1 \
  --pis-every 2 --conc-adv-updates 2000 \
  --adv-states rollout --rollout-mix traj --test-policies "$T" --bust-collects 20 --v-param margin \
  $M "$@"
