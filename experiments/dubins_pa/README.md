# Policy-agnostic safety filters: state-space Dubins experiments

Question: can a learned HJ/CBF safety filter protect **any** policy, not only the nominal it was trained with (the gap in
LatentCBF, which trains with one nominal policy)? This folder runs the state-space Dubins version with exact dynamics and
exact grid ground truth, so every filter can be checked against the true safe set.

## Pieces (all in `src/latent_cbf/scripts/`)

| Script | What it does |
|---|---|
| `dubins_ground_truth.py` | exact grid ground truth for a map: discounted V\* (`vstar*.pt`), undiscounted viability kernel (`viab*.pt`), reach-avoid sets per goal (`ra*.pt`) |
| `dubins_state_dp.py` | test/nominal policies: MPPI demos (deliberately unsafe at times) -> state-input diffusion policy, per goal half |
| `dubins_filter_rl.py` | the filter: V_safe (filter value), pi_safe, CBF filter; `--concurrent 1` trains it from scratch with a **data policy**: `nominal` (LatentCBF recipe), `adv` (adversary trained through the filter, with its own critic V_adv) or `sticky` (random driving) |
| `dubins_exact_worst.py` | robustness test: a planner adversary (guided by the exact worst-case grid value of the filtered game) attacking the frozen filter in the true dynamics, from the evaluation starts; `--eps` sets the filter margin |
| `dubins_state_vq.py` | shared dynamics, margin, grid, network helpers |

Maps (`--geom`): `orig` (the paper's map: circles at (0.25, ±0.65), r 0.5, arena [-1.5, 1.5]^2) and `gapwide` (one narrow
gap: circles at (0, ±0.85), r 0.65, arena x in [-2, 2]).

## Data (not in git: `data/` is ignored)

```bash
# exact ground truth (~10-30 min per map on a GPU)
DUBINS_DEV=cuda python src/latent_cbf/scripts/dubins_ground_truth.py --geom orig
DUBINS_DEV=cuda python src/latent_cbf/scripts/dubins_ground_truth.py --geom gapwide
# diffusion nominals per goal half (MPPI demos from the start region; ~15 min each)
cd src/latent_cbf
N=../../data/dubins_pa_nominals/orig; mkdir -p $N
python scripts/dubins_state_dp.py --geom orig --goal-band=-0.6,0 --start-x=-1.5,-1.0 --workers 1 --seed 0 --out $N/dp_bot
python scripts/dubins_state_dp.py --geom orig --goal-band=0,0.6  --start-x=-1.5,-1.0 --workers 1 --seed 1 --out $N/dp_top
N=../../data/dubins_pa_nominals/gapwide; mkdir -p $N
python scripts/dubins_state_dp.py --geom gapwide --goal-band=-0.6,0 --workers 1 --seed 0 --out $N/dp_bot
python scripts/dubins_state_dp.py --geom gapwide --goal-band=0,0.6  --workers 1 --seed 1 --out $N/dp_top
```

On the lab machines the existing files can be copied instead: `data/dubins_vq/{vstar,viab,ra}{,_gapwide}.pt`, and the
nominals from `logs/dubins_pa/orig/dp_{bot,top}.pt` (orig) and `logs/dubins_pa/dp_{bot,top}.pt` (gapwide).

## Runs

```bash
# one run (lab machine or anywhere)
bash experiments/dubins_pa/run_one.sh orig adv 0 logs/dubins_pa/myrun [extra flags]
# 3 methods x 3 seeds on a SLURM cluster (edit the #SBATCH lines first; submit from the repo root)
sbatch experiments/dubins_pa/slurm_array.sh orig $SCRATCH/dubins_pa/myrun [extra flags]
```

`run_one.sh` documents the default configuration and the most useful extra flags. Each run writes
`f0_r0_<method>_s<seed>_offline.json` (an evaluation every 10k updates: grid errors vs V\*, the test-policy suite,
adversary success) and checkpoints `..._itNNN.pt`. On the lab machines use `~/bin/rjob` (see `CLAUDE.md`) and at most
~5 runs per machine: 21 runs on one host ran it out of memory (2026-12-21).

Useful extra flags: `--greedy-safe 1 --greedy-adv 1` (critic-only actors: argmax / argmin over the 21 turn rates; the
adversary arm is ~20x more compute than sticky), `--adv-v-param margin` (margin-structured V_adv). Every run saves its
full training state after each iteration (`<tag>_resume.pt`); `--resume 1` continues an interrupted run exactly.

Robustness test of a finished filter (add `--v-param margin` for margin-structured filters):

```bash
cd src/latent_cbf
DUBINS_DEV=cuda python scripts/dubins_exact_worst.py --geom orig --ckpt <run>/f0_r0_adv_s0_it050.pt --v-param margin --eps 0.2
```

## Findings so far (details: `logs/TAKEAWAYS.md`, `logs/paper_deviations.md` on the lab NFS)

- Nominal-free data (random or adversarial) gives more accurate, more policy-agnostic filters than the LatentCBF recipe.
- The margin structure V_safe = l - c (Manda et al. 2024, arXiv 2401.05629) removes impossible optimism; test-policy crashes
  near 0 at the end of training, but early training is optimistic on deeply doomed states.
- With the usual small margin (eps 0.02) every filter, even the exact V\*, is breakable by a patient adversary riding small
  value errors near the boundary; the exact V\* filter needs eps ~0.2 (at no cost in over-caution). How to choose and
  report the deployment margin fairly is open (see the notes: report crash-vs-eps curves, or one eps fixed in advance).
