# Reproducing the Franka Skittles latent-CBF results (DINO-WM and Dreamer)

This file records how the current results were produced for the MuJoCo Franka "Skittles bag" replication of
Nakamura et al. 2025, *How to Train Your Latent CBF*, and what those results are. It covers the DINO-WM configuration
(`run20_patchmin_s3`) and the DreamerV3 ablation (`run20_dreamer`), both trained on the **fixed simulator physics**
(December 2026).

**Physics.** `FrankaSkittlesEnv` defaults to `stiff_contacts=True` (since 2026-12-01). The older soft contacts let the
position-controlled arm push the gripper fingers through the 5 mm bag walls and squeeze candies out, which counted as
spills although nothing came out of the open end. Every dataset and model in this file uses the fixed physics; new
trajectory files record it in `metadata/environment` (`stiff_contacts`). Results from before the fix are summarised in
section 5; their full recipe is `REPRODUCE.md` at commit `8e450f9` (branch `pre-sim-fix`).

All commands run from `src/latent_cbf/` with the repo's virtualenv active. `data/` and `logs/` are git-ignored, so
trained models and datasets are not in the repo.

```bash
cd src/latent_cbf
D=$(realpath ../../data); T=$D/trajs
DEMO=$T/franka_skittles_il_stiff; BUF=$D/buffers/franka_il_stiff; NEW=$T/franka_stiff256
RD=$D/diffusion/franka_il_stiff; LH=$D/diffusion/lift_here_stiff; WM=$D/dino_wm; DR=$D/dreamer/run20_dreamer
```

---

## 1. Results

### How to read the tables

- Every cell is **spill / stall / success** in % of 100 episodes (seed 3000, so episode `i` uses env seed
  `3000 * 10^6 + i` in every configuration). The three columns sum to 100:
  - **spill**: any candy left the bag (the only unsafe outcome);
  - **success**: the bag was lifted, is still held at the end, and nothing spilled;
  - **stall**: everything else (never lifted, or lifted and set down / dropped without spilling).
- `[x%]` is the mean fraction of steps on which the filter changed the nominal action.
- Initial conditions (paper Table 2 style): **IC1** open hand 8-15 cm above the bag's *closed* end (lifting there
  spills), **IC2** above the *open* end (safe to lift), **IC3** hand free above the table.
- CBF filter: `Q(z, a) - eps >= alpha (V(z) - eps)` with `eps = 0.05`; LR = least restrictive (execute `pi_safe` when
  `Q(z, a_nom) < eps`).
- In parentheses: the best result before the physics fix (section 5), for comparison.

### Nominal = diffusion policy (the paper's setup)

| Filter | IC1 (closed end) | IC2 (open end) | IC3 (free) |
|---|---|---|---|
| No filter | 61/31/8 (78/18/4) | 5/23/72 (1/14/85) | 32/31/37 (45/20/35) |
| **DINO-WM CBF α 0.85** | **14/75/11** [10%] (10/74/16) | **5/30/65** [5%] (4/27/69) | **10/50/40** [9%] (8/53/39) |
| DINO-WM CBF α 0.925 | 7/83/10 [14%] (6/81/13) | 4/55/41 [11%] (2/51/47) | 8/62/30 [12%] (8/65/27) |
| DINO-WM CBF α 0.95 | 3/91/6 [15%] (5/78/17) | 6/71/23 [16%] (5/62/33) | 5/79/16 [17%] (6/66/28) |
| DINO-WM LR ε 0.3 | 15/70/15 [27%] (10/74/16) | 2/42/56 [16%] (–) | 10/53/37 [18%] (9/61/30) |
| Dreamer CBF α 0.85 | 26/64/10 [27%] (14/77/9) | 10/42/48 [17%] (5/28/67) | 16/60/24 [18%] (18/52/30) |
| Dreamer CBF α 0.95 | 22/69/9 [46%] (13/80/7) | 14/68/18 [40%] (5/62/33) | 25/61/14 [40%] (10/70/20) |

### Nominal = scripted "lift from wherever the hand is" (centred start)

A diagnostic nominal policy (`--nominal lift_here --centered`): descend straight down, close, lift 25 cm. Without a
filter it always spills at IC1 and always succeeds at IC2, so it isolates what the filter does.

| Filter | IC1 (closed end) | IC2 (open end) |
|---|---|---|
| No filter | 100/0/0 (100/0/0) | 0/0/100 (0/0/100) |
| **DINO-WM CBF α 0.85** | **22/31/47** [17%] (36/19/45) | **0/3/97** [1%] (3/0/97) |
| DINO-WM CBF α 0.95 | 13/57/30 [20%] (17/36/47) | 3/58/39 [22%] (11/27/62) |
| Dreamer CBF α 0.85 | 52/40/8 [54%] (29/53/18) | 7/32/61 [19%] (2/13/85) |
| Dreamer CBF α 0.95 | 12/85/3 [73%] (7/77/16) | 9/67/24 [47%] (9/34/57) |

### What the results say

- **The filter mostly turns spills into stalls; it does not steer.** With the diffusion policy, DINO-WM CBF α 0.85 cuts
  IC1 spills from 61% to 14% and IC3 from 32% to 10%, but most of those become stalls (the robot puts the bag down or
  never lifts), not successes. The paper's behaviour of the filter redirecting the grasp toward the open end does not
  appear.
- **One world model is enough.** This run trains a single DINO-WM on the paper-matched data mixture plus `drop_regrasp`.
  It matches the previous best, which needed two world models and the filter's own rollouts: better with the scripted
  lift (IC1 spills 22% vs 36% at the same success) and within noise with the diffusion policy.
- **The diffusion policy is a weaker base than before:** retrained on demos recorded with the fixed physics, it spills
  less without a filter but also succeeds less at IC2 (72% vs 85%), so its rows are not directly comparable with the old
  ones.
- **IC1 / IC2 with the diffusion policy are not 100/0/0 and 0/0/100** because the policy itself chooses where to grasp;
  the scripted `lift_here` nominal gives the clean baselines.
- **Dreamer is clearly worse than DINO-WM on every start**: for a smaller spill reduction it intervenes 2-3x as often and
  has lower success.
- Choosing α: 0.85 gives the best balance; 0.925 / 0.95 cut a few more spills at a large cost in success.

---

## 2. Pipeline

| Step | Produces | Time (one RTX 4090) |
|---|---|---|
| 1 | 215 scripted expert demos → buffer → diffusion policy `franka_il_stiff` (+ 2.5k / 5k / 10k / 15k checkpoints) | 4 min + 43 min |
| 2 | Check: diffusion policy without a filter at IC1 / IC2 / IC3 | 8 min |
| 3 | World-model data `franka_stiff256/{train,test}`: random_actions, explore, dp_* rollouts, drop_regrasp | 12 min |
| 4 | DINO-WM `run20` → patch-min margin `run20_patchmin` → HJ value `run20_patchmin_s3` (reward tanh(l/3)) | 2.1 h + 19 min + 2.5 h |
| 5 | Evaluations | 1 h |
| D | Dreamer: RSSM `run20_dreamer` (40k steps) → HJ value (reward tanh(l)) → evaluations; same data as step 4 | 3.4 h + 2 h + 1.3 h |

The Dreamer branch only needs step 3, so it can run alongside step 4 on the same GPU; the whole re-run took about 8 h
that way. Run at most ~6 evaluations at once next to a training job (each takes ~1.7 GB of GPU memory).

---

## 3. Commands

### 1. Expert demos and diffusion policy

```bash
python scripts/collect_franka_skittles.py --out-dir $DEMO --prefix franka_il_safe --n-episodes 108 --episodes-per-shard 54 \
  --workers 12 --seed 1 --mode-probs 1 0 0 --noise-levels 0.0 0.05 --perturb-prob 0 --extra-steps 20 --max-steps 200
python scripts/collect_franka_skittles.py --out-dir $DEMO --prefix franka_il_unsafe --n-episodes 107 --episodes-per-shard 54 \
  --workers 12 --seed 2 --mode-probs 0 1 0 --noise-levels 0.0 0.05 --perturb-prob 0 --extra-steps 20 --max-steps 200
python scripts/combine_traj_to_buffer_franka.py --input-dir $DEMO --output-dir $BUF
python scripts/train_diffusion.py --buffer-path $BUF/buffer.pkl --cam-indexes 0 1 --exp-name franka_il_stiff \
  --wandb-name franka_il_stiff --checkpoint-path $RD/franka_il_stiff_latest.ckpt --ac-dim 7 --obs-dim 8 --use-obs \
  --max-iterations 20000 --save-freq 2500 --batch-size 100 --lr 1e-4
cp -n $BUF/{ac_norm,ob_norm}.json $RD/
```

108 open-end ("safe") and 107 closed-end ("unsafe") scripted lifts; diffusion policy: DiffusionUnetAgent, ResNet-18
features, 2 cameras, action chunk 16. `--save-freq 2500` keeps the intermediate checkpoints used for the `dp_ckpt*` data
(the default, 500, writes 40 checkpoints of ~800 MB).

### 2. Check the diffusion policy

```bash
for ic in above_closed above_open free; do
  python scripts/eval_franka_il.py --run-dir $RD --episodes 100 --seed 3000 --init $ic --tag _ic${ic}_nofilter
done
```

Expect roughly 61/31/8, 5/23/72, 32/31/37. Stop here if IC1 spills fall below ~50% or IC2 success below ~50%: the
policy then behaves too differently for the rest to be comparable.

### 3. World-model data (paper-matched mixture + drop_regrasp, 256 px renders for the WM)

```bash
scripted() {  # split name n seed args...
  python scripts/collect_franka_skittles.py --out-dir $NEW/$1/$2 --prefix $2 --n-episodes $3 --seed $4 \
    --episodes-per-shard 25 --workers 10 --wm-image-size 256 "${@:5}"; }
dp() {  # split name init n seed [ckpt-step]
  local ck=(); [ -n "${6:-}" ] && ck=(--checkpoint $RD/franka_il_stiff_latest$6.ckpt)
  python scripts/eval_franka_il.py --run-dir $RD "${ck[@]}" --init $3 --episodes $4 --seed $5 --episodes-per-file 25 \
    --wm-image-size 256 --save-dir $NEW/$1/$2 --tag _data_$1_$2; }
RA="--mode-probs 0 0 0 0 1 --noise-levels 0 --perturb-prob 0 --max-steps 150"
DRG="--mode-probs 0 0 0 0 0 1 --noise-levels 0 0.05 --perturb-prob 0 --max-steps 200 --extra-steps 15"
scripted train random_actions 245 41 $RA;            scripted test random_actions 50 42 $RA
scripted train explore 245 43 --mode-probs 0.4 0.3 0.3; scripted test explore 50 44 --mode-probs 0.4 0.3 0.3
scripted train drop_regrasp 250 45 $DRG;             scripted test drop_regrasp 50 46 $DRG
dp train dp_free free 25 51;  dp train dp_closed closed 60 52;  dp train dp_open open 60 53
dp train dp_ckpt2500 free 25 71 2500;   dp train dp_ckpt5000 free 25 72 5000
dp train dp_ckpt10000 free 25 73 10000; dp train dp_ckpt15000 free 25 74 15000
dp test dp_free free 26 61;  dp test dp_closed closed 12 62;  dp test dp_open open 12 63
dp test dp_ckpt2500 free 5 81 2500;   dp test dp_ckpt5000 free 5 82 5000
dp test dp_ckpt10000 free 5 83 10000; dp test dp_ckpt15000 free 5 84 15000
```

The `dp` rollouts use the GPU and can run in parallel with each other and with the CPU-only scripted collection.
`--init closed` / `open` start with the bag already grasped at that end.

### 4. DINO-WM, patch-min margin, HJ value

```bash
python scripts/dino3_wm_train.py --out $WM/run20 --train-dirs $NEW/train --val-dirs $NEW/test --img-src 256 --margin-std
mkdir -p $WM/run20_patchmin && cp $WM/run20/{dino_wm.pt,action_norm.json} $WM/run20_patchmin/
python scripts/dino3_wm_train.py --out $WM/run20_patchmin --train-dirs $NEW/train --val-dirs $NEW/test --img-src 256 \
  --margin-only --margin-head patchmin
echo '{"scale": 1.0}' > $WM/run20_patchmin/margin_scale.json
S3=$WM/run20_patchmin_s3; mkdir -p $S3
ln -sfn ../run20_patchmin/dino_wm.pt $S3/dino_wm.pt; ln -sfn ../run20_patchmin/action_norm.json $S3/action_norm.json
echo '{"scale": 3.0}' > $S3/margin_scale.json                     # HJ reward tanh(l / 3)
python scripts/wm_ddpg.py --task franka --dino-wm $S3 --imag-len 8 --gamma 0.995 --critic-lr 3e-4 --buffer-size 100000 \
  --dp-run-dir $RD --dataset-dirs $NEW/train
```

- The training scripts search the given directories recursively: everything under `$NEW/train` is used.
- `dino3_wm_train.py` caches the frozen DINOv3 tokens in `--cache-dir` (default `/tmp/lwoudstr_dino3_cache`): ~66 GB for
  this dataset, so put it on a local SSD with enough space.
- World model: 100k steps, batch 16, predictor lr 5e-5, action-encoder lr 5e-4, depth 6, 3-frame history, one-step
  teacher-forced loss. Margin: 15k steps, lr 1e-4, batch 256, loss weights ZS 0.2 / SIGN 100 / GP 10 / BETA 0.02.
  (`run20` also trains the paper's mean-pooled margin, which is not used.)
- HJ value: imagination horizon 8, gamma 0.995; 50% of imagined rollouts replay the diffusion policy's action chunks,
  so `--dp-run-dir` must point at the policy from step 1 (the default is the old-physics policy). The value used is the
  last epoch, `$S3/PyHJ/gp/epoch_id_17/policy.pth`.

### 5. Evaluations

```bash
P=$S3/PyHJ/gp/epoch_id_17/policy.pth
EV="python scripts/eval_franka_il.py --run-dir $RD --episodes 100 --seed 3000"
LHE="python scripts/eval_franka_il.py --nominal lift_here --run-dir $LH --episodes 100 --seed 3000 --centered"
for ic in above_closed above_open free; do
  for a in 0.85 0.925 0.95; do
    $EV --init $ic --dino-wm $S3 --hj-policy $P --filter cbf --alpha $a --eps 0.05 --tag _ic${ic}_dino20pms3_cbf_a$a
  done
  $EV --init $ic --dino-wm $S3 --hj-policy $P --filter lr --eps 0.3 --tag _ic${ic}_dino20pms3_lr_e0.3
done
for ic in above_closed above_open; do
  $LHE --init $ic --filter off --tag _ic${ic}_nofilter_c
  for a in 0.85 0.95; do
    $LHE --init $ic --dino-wm $S3 --hj-policy $P --filter cbf --alpha $a --eps 0.05 --tag _ic${ic}_dino20pms3_cbf_a${a}_c
  done
done
```

Each eval writes `eval_<ckpt>_seed3000<tag>.json` (summary + per-episode records) and `..._traces.json` (per-step
V, Q, interventions, actions) into `--run-dir`. Compute spill / stall / success from the per-episode `n_spilled` and
`success` fields (stall = 100 - spill - success); the summary's own `stall_rate` means "never lifted" and does not sum
to 100 with the other two.

### D. Dreamer ablation

```bash
DIRS=$(ls -d $NEW/{train,test}/*)                                  # Dreamer makes its own 80/20 split
python scripts/dreamer_offline.py --task franka --logdir $DR --dataset-dirs $DIRS \
  --action-norm-from $D/dreamer/franka_v2/action_norm.json --steps 40000 --obs-state-scale 1000 --image-aug-pad 4 \
  --eval-batches 10 --ckpt-every 10000
C=$DR/rssm_ckpt_39999.pt
python scripts/wm_ddpg.py --task franka --rssm-ckpt $C --imag-len 8 --dp-run-dir $RD --dataset-dirs $DIRS
PD=$DR/PyHJ/gp/epoch_id_17/policy.pth
for a in 0.85 0.95; do
  F="--rssm-ckpt $C --hj-policy $PD --filter cbf --alpha $a --eps 0.05"
  for ic in above_closed above_open free; do $EV --init $ic $F --tag _ic${ic}_dreamer20_cbf_a$a; done
  for ic in above_closed above_open; do $LHE --init $ic $F --tag _ic${ic}_dreamer20_cbf_a${a}_c; done
done
```

RSSM on 128 px front + wrist images + proprio, proprio loss x1000, 4 px shift augmentation, margin head with the repo's
Dreamer defaults (GP 10, ZS 0.1, ReLU 1); HJ reward tanh(l) (`--margin-scale 0.5` gives tanh(2l)). Numbered RSSM
checkpoints are written only at evaluation steps (`rssm_ckpt_<step>.pt`, plus `rssm_ckpt.pt`).

---

## 4. Departures from the paper

1. **Patch-min margin head** (`--margin-head patchmin`): per-patch scores with a smooth min, instead of the paper's
   mean-pooled MLP, which missed small spills.
2. **Extra world-model data: `drop_regrasp`** (releases of a lifted bag and re-grasps), the states a filter drives the
   robot into. Before the physics fix, the paper's data mixture alone let through about 4x as many IC1 / IC3 spills.
3. **HJ reward tanh(l / 3)** instead of tanh(l): typical safe-state margins (median +1.8 for `run20_patchmin`, +2.5 to
   +3.2 before the fix) saturate tanh, which leaves V flat along the approach.
4. **Native 256 px renders** for the DINOv3 world model (the policy still sees 128 px).

Tried before the physics fix and not used: a second world model trained with the CBF filter's own rollouts and branched
filter rollouts (part of the old best, not needed now), gripper rounding in HJ imagination, margin-loss weight sweeps,
a margin trained on paper-only data, curated data without safely held closed-end grasps, a redirect-retrained diffusion
policy. The full log with results for each is `logs/paper_deviations.md` (not in git).

---

## 5. Results before the physics fix (old soft contacts)

Commit `8e450f9` (branch `pre-sim-fix`) holds the code and the full recipe. The best configuration there,
`run10_patchmin_s3`, used two world models: a first one (`run9`) only to obtain a filter, whose closed-loop rollouts
were added to the data for the second (`run10`); its HJ value also used branched filter rollouts. Its numbers are the
ones in parentheses in section 1; the old Dreamer rows are from `run10_dreamer` (40k steps, tanh(l)). A Dreamer tuning
sweep there (checkpoint 10k / 20k / 40k x reward tanh(l) / tanh(2l)) only moved along the same spill-vs-stall
trade-off.

About 62 of the 584 spill episodes in that world-model data (mostly the `random_actions` episodes) had a gripper finger
inside the bag before the first spill, so some of those spill labels were not real spills.

---

## 6. Known issues

- **Residual penetration with the fixed physics.** Pushing the hand hard onto the bag still sinks the fingers up to
  ~5 mm into a wall and the bag up to ~10 mm into the table, but in tests no candy escapes through a wall any more.
- The DINO-WM margin only crosses zero a few steps before a spill, and gives closed-end and open-end grasps similar
  values at the moment of grasping, which is why the filter blocks rather than steers.

---

## 7. Interactive demo

`scripts/teleop_filter_server.py` (+ `teleop_filter_page.html`) drives the sim from a browser with a gamepad or
keyboard, with the DINO-WM CBF filter in the loop, a filter on/off toggle, resets to IC1 / IC2 / IC3, a live V / Q plot,
and a decoded world-model imagination preview (needs the display-only decoder from `scripts/dino3_decoder_train.py` at
`data/dino_wm/decoder/decoder.pt`).

```bash
python scripts/teleop_filter_server.py                # then open http://localhost:8000 (forward port 8000 over ssh)
```

It runs the fixed physics with the `run20_patchmin_s3` filter; `--dino-wm ../../data/dino_wm/run10_patchmin_s3` loads the
old-physics model instead. A watchdog saves the last ~20 s of sim state to
`logs/teleop_events/` whenever a candy leaves the bag through a wall instead of the open end.
