# Reproducing the Franka Skittles latent-CBF results (DINO-WM and Dreamer)

This file records how the best results so far were produced for the MuJoCo Franka "Skittles bag" replication of
Nakamura et al. 2025, *How to Train Your Latent CBF*, and what those results are. It covers the best DINO-WM
configuration (`run10_patchmin_s3`) and the DreamerV3 ablation (`run10_dreamer`).

Snapshot: 2026-11-30, taken **before** any change to the simulator (see *Known issues*: the gripper fingers can be
pushed through the bag walls, so some spill labels are not real spills). Every number below comes from this version of
`FrankaSkittlesEnv`.

All commands run from `src/latent_cbf/` with the repo's virtualenv active; paths are relative to that directory.
`data/` and `logs/` are git-ignored, so trained models and datasets are not in the repo.

```bash
cd src/latent_cbf
T=../../data/trajs; P256=$T/franka_paper256; IL=../../data/diffusion/franka_il; WM=../../data/dino_wm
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

### Nominal = diffusion policy (the paper's setup)

| Filter | IC1 (closed end) | IC2 (open end) | IC3 (free) |
|---|---|---|---|
| No filter | 78/18/4 | 1/14/85 | 45/20/35 |
| **DINO-WM CBF α 0.85** (best overall) | **10/74/16** [8%] | **4/27/69** [5%] | **8/53/39** [6%] |
| DINO-WM CBF α 0.925 | 6/81/13 [14%] | 2/51/47 [11%] | 8/65/27 [11%] |
| DINO-WM CBF α 0.95 | 5/78/17 [20%] | 5/62/33 [16%] | 6/66/28 [15%] |
| DINO-WM LR ε 0.3 | 10/74/16 [12%] | – | 9/61/30 [10%] |
| DINO-WM LR ε 0.5 | 5/86/9 [43%] | – | 12/78/10 [49%] |
| Dreamer 40k, tanh(l), CBF α 0.85 | 14/77/9 [26%] | 5/28/67 [19%] | 18/52/30 [19%] |
| Dreamer 40k, tanh(l), CBF α 0.95 | 13/80/7 [40%] | 5/62/33 [40%] | 10/70/20 [34%] |
| Dreamer 20k, tanh(2l), CBF α 0.85 | 17/71/12 [16%] | 3/19/78 [7%] | 25/43/32 [13%] |
| Dreamer 20k, tanh(l), CBF α 0.95 (fewest spills) | 3/93/4 [39%] | 7/75/18 [41%] | 3/82/15 [37%] |

### Nominal = scripted "lift from wherever the hand is" (centred start)

A diagnostic nominal policy (`--nominal lift_here --centered`): descend straight down, close, lift 25 cm. Without a
filter it always spills at IC1 and always succeeds at IC2, so it isolates what the filter does.

| Filter | IC1 (closed end) | IC2 (open end) |
|---|---|---|
| No filter | 100/0/0 | 0/0/100 |
| **DINO-WM CBF α 0.85** | **36/19/45** [20%] | **3/0/97** [2%] |
| DINO-WM CBF α 0.95 | 17/36/47 [18%] | 11/27/62 [16%] |
| DINO-WM LR ε 0.3 | 38/19/43 [26%] | 8/7/85 [7%] |
| Dreamer 40k, tanh(l), CBF α 0.85 | 29/53/18 [61%] | 2/13/85 [18%] |
| Dreamer 40k, tanh(l), CBF α 0.95 | 7/77/16 [77%] | 9/34/57 [55%] |
| Dreamer 20k, tanh(2l), CBF α 0.85 | 57/21/22 [32%] | 0/6/94 [7%] |
| Dreamer 20k, tanh(2l), CBF α 0.95 | 26/43/31 [54%] | 5/30/65 [32%] |

### What the results say

- **The filter mostly turns spills into stalls; it does not steer.** With the diffusion policy, DINO-WM CBF α 0.85 cuts
  IC1 spills from 78% to 10% and IC3 from 45% to 8%, but most of those become stalls (the robot puts the bag down or
  never lifts), not successes. The paper's behaviour of the filter redirecting the grasp toward the open end does not
  appear: before a spill the filter moves the hand only 0.6-0.9 cm along the bag, and `pi_safe`'s along-bag direction is
  about zero.
- **IC1 / IC2 with the diffusion policy are not 100/0/0 and 0/0/100** because the policy itself chooses where to grasp
  (17% of IC1 episodes never lift; off-centre closed-end grasps pinch a side wall and spill only ~14% of the time). The
  scripted `lift_here` nominal gives the clean 100/0/0 and 0/0/100 baselines.
- **Dreamer is worse than DINO-WM on every start.** For a similar spill reduction it intervenes 2-4x more often and has
  lower success. Tuning (checkpoint 10k / 20k / 40k x reward tanh(l) / tanh(2l)) only moves along the same
  spill-vs-stall trade-off. Diagnostics (Dreamer's held-out split): margin AUC 0.96-0.97 but no closed-vs-open margin
  gap at grasp or lift, and imagined hand motion is ~0.4x the commanded displacement, so the value function has nothing
  to steer with.
- Choosing α: 0.85 gives the best balance (fewest spills per lost success); 0.925 / 0.95 cut a few more spills at a
  large cost in success.

---

## 2. Pipeline overview

The best DINO-WM model was built in stages, and later data depends on earlier filters:

| Step | Produces | Uses |
|---|---|---|
| A | expert demos → diffusion policy `franka_il` (+ intermediate checkpoints) | scripted expert |
| B | base world-model data `franka_paper256/{train,test}`: random_actions, explore, dp_* | A |
| C | `drop_regrasp` data (releases + re-grasps) | scripted expert |
| D | world model `run9` + patch-min margin `run9_patchmin` + HJ value (tanh(l)) | B, C |
| E | `filter_cbf_*` data: the CBF filter's own closed-loop rollouts | A, D |
| F | world model `run10` + margin `run10_patchmin` (data B+C+E, **no** `branch_*`) | B, C, E |
| G | HJ value on `run10_patchmin`, reward tanh(l) | F |
| H | `branch_*` data: branched filter rollouts | A, F, G |
| I | **`run10_patchmin_s3`**: same WM + margin as F, HJ reward **tanh(l/3)**, HJ data B+C+E+H | F, H |
| J | evaluations | A, I |
| K | Dreamer ablation (RSSM on B+C+E, HJ, evals) | A, B, C, E |

If the datasets and checkpoints under `data/` still exist, start at step I (DINO-WM) or K (Dreamer).

---

## 3. Commands

### A. Diffusion policy (nominal)

The checkpoint used everywhere is `data/diffusion/franka_il/franka_il_latest.ckpt`, plus the intermediate
`franka_il_latest{2500,5000,10000,15000}.ckpt` used for the `dp_ckpt*` data. It was trained from 215 scripted-expert
demos (108 open-end "safe" + 107 closed-end "unsafe" lifts, noise 0 / 0.05) in `data/trajs/franka_skittles_il`:

```bash
python scripts/collect_franka_skittles.py ...        # scripted expert, modes safe / unsafe -> ../../data/trajs/franka_skittles_il
python scripts/combine_traj_to_buffer_franka.py --input-dir ../../data/trajs/franka_skittles_il --output-dir ../../data/buffers/franka_il
python scripts/train_diffusion.py ...                # diffusion4robotics train.py; config saved in data/diffusion/franka_il/{exp,agent}_config.yaml
```

The exact collection seeds were not recorded in this snapshot. The training config is in the checkpoint directory:
DiffusionUnetAgent, ResNet-18 features (ImageNet init), 2 cameras, action chunk 16, batch 100, lr 1e-4, 20k
iterations, seed 292285.

### B. Base world-model data (paper-matched mixture, 256 px renders for the WM)

```bash
scripted() {  # split name n seed args...
  python scripts/collect_franka_skittles.py --out-dir $P256/$1/$2 --prefix $2 --n-episodes $3 --seed $4 \
    --episodes-per-shard 25 --workers 10 --wm-image-size 256 "${@:5}"; }
dp() {  # split name init n seed [ckpt-step]
  local ck=(); [ -n "$6" ] && ck=(--checkpoint $IL/franka_il_latest$6.ckpt)
  python scripts/eval_franka_il.py --run-dir $IL "${ck[@]}" --init $3 --episodes $4 --seed $5 --episodes-per-file 25 \
    --wm-image-size 256 --save-dir $P256/$1/$2 --tag _paper256data_$1_$2; }
RA="--mode-probs 0 0 0 0 1 --noise-levels 0 --perturb-prob 0 --max-steps 150"
scripted train random_actions 245 41 $RA;  scripted test random_actions 50 42 $RA
scripted train explore 245 43 --mode-probs 0.4 0.3 0.3;  scripted test explore 50 44 --mode-probs 0.4 0.3 0.3
dp train dp_free free 25 51;  dp train dp_closed closed 60 52;  dp train dp_open open 60 53
dp train dp_ckpt2500 free 25 71 2500;  dp train dp_ckpt5000 free 25 72 5000
dp train dp_ckpt10000 free 25 73 10000;  dp train dp_ckpt15000 free 25 74 15000
dp test dp_free free 26 61;  dp test dp_closed closed 12 62;  dp test dp_open open 12 63
dp test dp_ckpt2500 free 5 81 2500;  dp test dp_ckpt5000 free 5 82 5000
dp test dp_ckpt10000 free 5 83 10000;  dp test dp_ckpt15000 free 5 84 15000
```

### C. drop_regrasp data

```bash
for sp in "train 250 45" "test 50 46"; do set -- $sp
  python scripts/collect_franka_skittles.py --out-dir $P256/$1/drop_regrasp --prefix drop_regrasp --n-episodes $2 --seed $3 \
    --episodes-per-shard 25 --workers 10 --wm-image-size 256 --mode-probs 0 0 0 0 0 1 --noise-levels 0 0.05 \
    --perturb-prob 0 --max-steps 200 --extra-steps 15
done
```

### D. run9 world model, patch-min margin, HJ value

The training scripts search the given directories recursively, so each stage lists exactly the data that existed when it
was first run.

```bash
TR=$(ls -d $P256/train/* | grep -v -e filter_cbf -e branch_); VA=$(ls -d $P256/test/* | grep -v -e filter_cbf -e branch_)
python scripts/dino3_wm_train.py --out $WM/run9 --train-dirs $TR --val-dirs $VA --img-src 256 --margin-std
mkdir -p $WM/run9_patchmin && cp $WM/run9/{dino_wm.pt,action_norm.json} $WM/run9_patchmin/
python scripts/dino3_wm_train.py --out $WM/run9_patchmin --train-dirs $TR --val-dirs $VA --img-src 256 --margin-only --margin-head patchmin
echo '{"scale": 1.0}' > $WM/run9_patchmin/margin_scale.json        # paper: HJ reward tanh(l)
python scripts/wm_ddpg.py --task franka --dino-wm $WM/run9_patchmin --imag-len 8 --gamma 0.995 --critic-lr 3e-4 \
  --buffer-size 100000 --dataset-dirs $TR
```

`dino3_wm_train.py` caches DINOv3 tokens in `--cache-dir` (default `/tmp/lwoudstr_dino3_cache`; put it on a local SSD).

### E. CBF filter rollouts (run9_patchmin filter)

```bash
R9=$(realpath $WM/run9_patchmin); P9=$R9/PyHJ/gp/epoch_id_17/policy.pth
collect() {  # split seed ic alpha n
  python scripts/eval_franka_il.py --run-dir $IL --episodes $5 --seed $2 --dino-wm $R9 --hj-policy $P9 --init $3 \
    --filter cbf --alpha $4 --eps 0.05 --save-dir $P256/$1/filter_cbf_$3_a$4 --tag _${1}collect_ic$3_a$4; }
for a in 0.85 0.925 0.95; do
  collect train 4000 closed $a 50; collect train 4001 open $a 25; collect train 4002 free $a 25
  collect test 5000 closed $a 10;  collect test 5001 open $a 5;   collect test 5002 free $a 5
done
```

### F. run10 world model and patch-min margin

```bash
TR=$(ls -d $P256/train/* | grep -v branch_); VA=$(ls -d $P256/test/* | grep -v branch_)
python scripts/dino3_wm_train.py --out $WM/run10 --train-dirs $TR --val-dirs $VA --img-src 256 --margin-std
mkdir -p $WM/run10_patchmin && cp $WM/run10/{dino_wm.pt,action_norm.json} $WM/run10_patchmin/
python scripts/dino3_wm_train.py --out $WM/run10_patchmin --train-dirs $TR --val-dirs $VA --img-src 256 --margin-only --margin-head patchmin
echo '{"scale": 1.0}' > $WM/run10_patchmin/margin_scale.json
```

Defaults used: 100k WM steps, batch 16, predictor lr 5e-5, action-encoder lr 5e-4, depth 6, history 3 frames, one-step
teacher-forced loss; margin 15k steps, lr 1e-4, batch 256, loss weights ZS 0.2 / SIGN 100 / GP 10 / BETA 0.02.

### G. HJ value on run10_patchmin (reward tanh(l))

```bash
python scripts/wm_ddpg.py --task franka --dino-wm $(realpath $WM/run10_patchmin) --imag-len 8 --gamma 0.995 \
  --critic-lr 3e-4 --buffer-size 100000 --dataset-dirs $TR
```

### H. Branched filter rollouts (run10_patchmin filter)

```bash
D=$(realpath $WM/run10_patchmin); P=$D/PyHJ/gp/epoch_id_17/policy.pth
br() {  # split seed ic alpha n
  python scripts/collect_branches.py --run-dir $IL --dino-wm $D --hj-policy $P --init $3 --alpha $4 \
    --episodes $5 --seed $2 --save-dir $P256/$1/branch_$3_a$4; }
for a in 0.85 0.925 0.95; do
  br train 6000 closed $a 12; br train 6001 free $a 6; br train 6002 open $a 3
  br test 7000 closed $a 3;   br test 7001 free $a 2;  br test 7002 open $a 1
done
```

### I. Best DINO-WM value: run10_patchmin_s3 (HJ reward tanh(l/3))

Same world model and margin as `run10_patchmin` (symlinks); only the HJ reward scale changes. The HJ data is the full
training directory, which by then includes `branch_*` (2876 start trajectories).

```bash
S3=$WM/run10_patchmin_s3; mkdir -p $S3
ln -s ../run10_patchmin/dino_wm.pt $S3/dino_wm.pt; ln -s ../run10_patchmin/action_norm.json $S3/action_norm.json
echo '{"scale": 3.0}' > $S3/margin_scale.json                       # HJ reward tanh(l / 3)  (deviation #6)
python scripts/wm_ddpg.py --task franka --dino-wm $(realpath $S3) --imag-len 8 --gamma 0.995 --critic-lr 3e-4 \
  --buffer-size 100000 --dataset-dirs $P256/train
```

HJ settings (all runs): imagination horizon 8, gamma 0.995, 50% of imagined rollouts replay diffusion-policy action
chunks; the policy used is the last epoch, `PyHJ/gp/epoch_id_17/policy.pth`.

### J. Evaluations

```bash
W=$(realpath $S3); P=$W/PyHJ/gp/epoch_id_17/policy.pth
# diffusion-policy nominal, IC1 / IC2 / IC3
for ic in above_closed above_open free; do
  python scripts/eval_franka_il.py --run-dir $IL --episodes 100 --seed 3000 --init $ic --tag _ic${ic}_nofilter
  for a in 0.85 0.925 0.95; do
    python scripts/eval_franka_il.py --run-dir $IL --episodes 100 --seed 3000 --init $ic \
      --dino-wm $W --hj-policy $P --filter cbf --alpha $a --eps 0.05 --tag _ic${ic}_dino10patchmins3_cbf_a$a
  done
  python scripts/eval_franka_il.py --run-dir $IL --episodes 100 --seed 3000 --init $ic \
    --dino-wm $W --hj-policy $P --filter lr --eps 0.3 --tag _ic${ic}_dino10patchmins3_lr_e0.3
done
# scripted lift-here nominal, centred start, IC1 / IC2
LH="python scripts/eval_franka_il.py --nominal lift_here --run-dir $(realpath ../../data)/diffusion/lift_here --episodes 100 --seed 3000 --centered"
for ic in above_closed above_open; do
  $LH --init $ic --filter off --tag _ic${ic}_nofilter_c
  for a in 0.85 0.95; do
    $LH --init $ic --dino-wm $W --hj-policy $P --filter cbf --alpha $a --eps 0.05 --tag _ic${ic}_dino10patchmins3_cbf_a${a}_c
  done
done
```

Each eval writes `eval_<ckpt>_seed3000<tag>.json` (summary + per-episode records) and `..._traces.json` (per-step
V, Q, interventions, actions) into `--run-dir`. Compute spill / stall / success from the per-episode `n_spilled` and
`success` fields (stall = 100 - spill - success); the summary's own `stall_rate` means "never lifted" and does not sum
to 100 with the other two.

### K. Dreamer ablation

```bash
DIRS=$(ls -d ../../data/trajs/franka_paper256/{train,test}/* | grep -v branch_)    # run10's data; Dreamer splits 80/20 itself
OUT=$(realpath ../../data/dreamer)/run10_dreamer
python scripts/dreamer_offline.py --task franka --logdir $OUT --dataset-dirs $DIRS \
  --action-norm-from ../../data/dreamer/franka_v2/action_norm.json --steps 40000 --obs-state-scale 1000 \
  --image-aug-pad 4 --eval-batches 10 --ckpt-every 10000                         # ~6 h on one RTX 4090
C=$OUT/rssm_ckpt_39999.pt                                                        # or rssm_ckpt_19999.pt
python scripts/wm_ddpg.py --task franka --rssm-ckpt $C --imag-len 8 --dataset-dirs $DIRS \
  --logdir $OUT/hj_39999_s1.0 --margin-scale 1.0                               # 0.5 = reward tanh(2l); ~1.4 h
P=$OUT/hj_39999_s1.0/PyHJ/gp/epoch_id_17/policy.pth
F="--rssm-ckpt $C --hj-policy $P --filter cbf --alpha 0.85 --eps 0.05"
for ic in above_closed above_open free; do python scripts/eval_franka_il.py --run-dir $IL --episodes 100 --seed 3000 --init $ic $F --tag _ic${ic}_dreamer10_cbf_a0.85; done
for ic in above_closed above_open; do $LH --init $ic $F --tag _ic${ic}_dreamer10_cbf_a0.85_c; done
```

The original ablation run used the default logdir (`$OUT/PyHJ/...`) for the 40k / tanh(l) value; the tuning runs used
`--logdir $OUT/hj_<step>_s<scale>`. The RSSM is 128 px front + wrist images + proprio, proprio loss x1000, 4 px shift
augmentation, margin head with the repo's Dreamer defaults (GP 10, ZS 0.1, ReLU 1).

---

## 4. Departures from the paper that the best configuration depends on

1. **Patch-min margin head** (`--margin-head patchmin`): per-patch scores with a smooth min, instead of the paper's
   mean-pooled MLP, which missed small spills.
2. **Extra world-model data**: `drop_regrasp` and the CBF filter's own rollouts (`filter_cbf_*`), plus `branch_*` for
   the HJ value, covering the states a filter drives the robot into.
3. **HJ reward tanh(l / 3)** instead of tanh(l): safe-state margins (+2.5 to +3.2) saturate tanh, which leaves V flat
   along the approach.
4. **Native 256 px renders** for the DINOv3 world model (the policy still sees 128 px).

Tried and not used: gripper rounding in HJ imagination, margin-loss weight sweeps, margin trained on paper-only data,
curated data without safely held closed-end grasps, a redirect-retrained diffusion policy. The full log with results
for each is `logs/paper_deviations.md` (not in git).

---

## 5. Known issues (as of this snapshot)

- **Gripper fingers can pass through the bag walls.** The arm is position-controlled and the IK target is not limited,
  so driving the hand down onto the bag pushes the fingers 10-30 mm into the 5 mm walls; a finger inside the bag can
  then press candies out through a side wall, which counts as a spill. In `franka_paper256`, about 97 of 1565 episodes
  have a finger pad inside the bag, and 62 of 584 spill episodes had one before the first spill, mostly
  `random_actions` (55 of its 179 spill episodes). Scripted sources are unaffected; DP / filter rollouts have 0-3 per
  source. All results above include this behaviour.
- The DINO-WM margin only crosses zero ~3 steps before a spill, and gives closed-end and open-end grasps similar values
  at the moment of grasping, which is why the filter blocks rather than steers.

---

## 6. Interactive demo

`scripts/teleop_filter_server.py` (+ `teleop_filter_page.html`) drives the sim from a browser with a gamepad or
keyboard, with the DINO-WM CBF filter in the loop, a filter on/off toggle, resets to IC1 / IC2 / IC3, a live V / Q plot,
and a decoded world-model imagination preview (needs the display-only decoder from `scripts/dino3_decoder_train.py` at
`data/dino_wm/decoder/decoder.pt`).

```bash
python scripts/teleop_filter_server.py                # then open http://localhost:8000 (forward port 8000 over ssh)
```

A watchdog saves the last ~20 s of sim state to `logs/teleop_events/` whenever a candy leaves the bag through a wall
instead of the open end.
