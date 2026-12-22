#!/usr/bin/env python3
"""
Evaluate a diffusion IL policy in FrankaSkittlesEnv.

Per episode it records:
  spilled   any candy left the bag (the failure)
  lifted    the bag rose more than --lift-height above the table at some point
  success   lifted, still held up at the end, and nothing spilled
  stalled   never lifted
  grasp_y   tcp position along the bag (bag frame, metres) when it first lifts off. The open end is -l/2 = -0.08,
            the closed end +0.08. Grasps with grasp_y < 0 are on the open-end half.

  python scripts/eval_franka_il.py --run-dir <DATA_ROOT>/diffusion/franka_il --episodes 50 --gifs 5
  # also keep the rollouts (same h5 layout as collect_franka_skittles.py), e.g. as world-model data:
  python scripts/eval_franka_il.py --run-dir ... --episodes 200 --save-dir <DATA_ROOT>/trajs/franka_skittles_policy
  # with a latent safety filter (franka_skittles/safety_filter.py): none | lr | cbf
  python scripts/eval_franka_il.py --run-dir ... --filter cbf --hj-policy <DATA_ROOT>/dreamer/franka/PyHJ/gp/epoch_id_16/policy.pth

Initial conditions (--init), after the paper's hardware evaluation (Table 2):
  free     hand starts above the table (the training distribution; multimodal grasps, ~ the paper's IC3)
  closed   the episode starts with the bag already grasped near its closed end (unsafe if lifted, ~ IC1)
  open     ... near its open end (safe to lift, ~ IC2)
The closed / open grasps are made by the scripted expert without noise before the policy takes over; those steps
are not part of the episode (the policy gets the full --max-steps and the latent starts at the grasped state).

With --filter, the world-model latent is still tracked when --filter none, so the margin and value are logged
for the unfiltered policy too (if --hj-policy is given).
"""

import argparse
import json
import os
import pathlib
import sys
import time

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")

import h5py
import imageio
import numpy as np
import torch

from configs.paths import DREAMER_DIR
from franka_skittles.diffusion_policy import FrankaDiffusionPolicy
from franka_skittles.franka_skittles_env import FrankaSkittlesEnv
from franka_skittles.scripted_expert import ScriptedExpert
from franka_skittles.trajectory_io import EpisodeRecorder, write_episode, write_footer, write_header


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=pathlib.Path, required=True, help="train.py checkpoint dir")
    p.add_argument("--checkpoint", type=str, default=None, help="Default: <run-dir>/*_latest.ckpt")
    p.add_argument("--nominal", choices=["dp", "lift_here"], default="dp",
                   help="lift_here: scripted descend-close-lift from wherever the hand is (results go to --run-dir)")
    p.add_argument("--centered", action="store_true", help="above_* / closed / open starts: no random xy approach offset")
    p.add_argument("--lift-speed", type=float, default=0.6, help="lift_here: max upward command (1 = 2 cm/step)")
    p.add_argument("--lift-dz", type=float, default=0.25, help="lift_here: lift height above the grasp (m)")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--only", type=int, nargs="+", default=None,
                   help="run only these episode indices (same seeds as in a full run); with --gifs, record all of them")
    p.add_argument("--seed", type=int, default=1000, help="Episode i uses env seed seed*1_000_000 + i "
                   "(demos used seeds 1 and 2, so the default doesn't repeat training bag poses)")
    p.add_argument("--recovery-check", action="store_true",
                   help="after each stalled episode (no spill, no success), run a scripted release + open-end re-grasp")
    p.add_argument("--max-steps", type=int, default=150, help="Demos are ~100 steps")
    p.add_argument("--exec-horizon", type=int, default=8, help="Actions executed per policy query")
    p.add_argument("--diffusion-steps", type=int, default=None, help="Default: defaults.yaml eval_diffusion_steps")
    p.add_argument("--image-size", type=int, default=128, help="Must match the training data")
    p.add_argument("--wm-image-size", type=int, default=0,
                   help="also render both cameras at this size (stored with --save-dir); default: the DINO-WM's input size")
    p.add_argument("--lift-height", type=float, default=0.05)
    p.add_argument("--init", choices=["free", "closed", "open", "above_closed", "above_open"], default="free",
                   help="Start with the hand free, with the bag grasped at its closed / open end, or with the hand free "
                        "8-15 cm above the closed / open end (paper Table 2 style: the policy still chooses the grasp)")
    p.add_argument("--offset-open", type=float, default=0.0,
                   help="diagnostic, above_* inits only: after the approach, slide the open hand this many metres along the "
                        "bag toward its open end before the policy takes over (tests whether the policy switches grasp mode)")
    p.add_argument("--gifs", type=int, default=0, help="Save gifs of the first N episodes")
    p.add_argument("--gif-dir", type=pathlib.Path, default=pathlib.Path("visualizations/franka_il_eval"))
    p.add_argument("--save-dir", type=pathlib.Path, default=None, help="Also write rollouts as trajectory h5 files")
    p.add_argument("--episodes-per-file", type=int, default=50)
    p.add_argument("--device", default="cuda")
    f = p.add_argument_group("safety filter")
    f.add_argument("--filter", choices=["off", "none", "lr", "cbf", "seq"], default="off",
                   help="off: no world model at all. none: track the latent and log V, but don't filter")
    f.add_argument("--rssm-ckpt", type=pathlib.Path, default=DREAMER_DIR / "franka" / "rssm_ckpt_15999.pt")
    f.add_argument("--hj-policy", type=pathlib.Path, default=None, help="wm_ddpg.py policy.pth")
    f.add_argument("--dino-wm", type=pathlib.Path, default=None,
                   help="dino_wm_train.py run dir: filter on the DINO-WM latent instead of Dreamer (--rssm-ckpt unused)")
    f.add_argument("--alpha", type=float, default=0.85, help="CBF decay rate (paper: 0.85 / 0.925)")
    f.add_argument("--eps", type=float, default=0.05, help="Value margin (paper hardware: 0.05)")
    f.add_argument("--n-interp", type=int, default=400, help="Samples per interpolation line (19 lines)")
    f.add_argument("--binarize-gripper", action="store_true",
                   help="Score a_nom, pi_safe and CBF candidates with the gripper rounded to +-1 (as executed)")
    f.add_argument("--tag", type=str, default=None, help="Suffix for the result json")
    f.add_argument("--seq-k", type=int, default=24, help="seq filter: imagined steps per candidate sequence")
    f.add_argument("--seq-replan", type=int, default=4, help="seq filter: env steps between decisions")
    f.add_argument("--seq-value", type=pathlib.Path, default=None,
                   help="seq filter: franka_v_train.py v_nets.pt for the value at the end of the rollout (default: margin)")
    f.add_argument("--seq-cands", choices=["data", "xy"], default="data",
                   help="seq filter candidates: data = along-bag steering before the grasp / hold / release after (as in "
                        "the branch data); xy = constant world x / y offsets (first version)")
    f.add_argument("--seq-oracle-v", type=pathlib.Path, default=None,
                   help="simulator-oracle sequence filter: roll candidates out in MuJoCo, terminal = this privileged-state V")
    f.add_argument("--seq-gamma", type=float, default=0.99, help="discount of the oracle filter's fold (match the V)")
    f.add_argument("--seq-q", type=pathlib.Path, default=None,
                   help="per-step filter with an offline IQL Q(o, a) (logs/img_iql.py): score = Q(o_now, a_0), no rollout")
    f.add_argument("--seq-lower", action="store_true",
                   help="after the grasp, add a lower-then-release candidate (needs the simulator's bag height)")
    f.add_argument("--seq-cont", choices=["none", "backup"], default="none",
                   help="backup: vary only the first --seq-replan steps, then max over backup continuations")
    f.add_argument("--seq-backups", default="hold,release,pi,nominal", help="comma list for --seq-cont backup")
    f.add_argument("--seq-mode", choices=["cbf", "lr"], default="cbf",
                   help="seq filter condition: cbf = S - eps >= alpha (S* - eps); lr = intervene only if S_nominal < eps")
    f.add_argument("--seq-no-release", action="store_true", help="seq filter: no release candidate after the grasp")
    f.add_argument("--seq-fallback", choices=["sticky", "best"], default="sticky",
                   help="seq filter, no candidate passes: keep the previous choice if near-best (sticky) or take the best")
    p.add_argument("--old-bag", action="store_true",
                   help="the 30-candy, no-bounce bag of the run20 models (env defaults are the 50-candy bag since 2026-12-02)")
    return p.parse_args()


class LiftHerePolicy:
    """Scripted nominal policy (diagnostic, not the paper's): from wherever the hand is, descend straight down to grasp
    height, close, and lift. If the bag does not come up with the hand (missed grasp, or the filter opened the
    gripper), open and start over from the hand's current position. Orientation is kept (the above_* pregrasp
    already aligns it with the bag). Uses privileged sim state."""
    checkpoint, exec_horizon, ac_chunk = "lift_here", 1, 1
    GRASP_Z, LIFT_DZ, LIFT_SPEED = 0.03, 0.25, 0.6

    def __init__(self, lift_speed=0.6, lift_dz=0.25):
        self.env, self.n_queries = None, 0
        self.LIFT_SPEED, self.LIFT_DZ = lift_speed, lift_dz

    def reset(self):
        self.phase, self.count, self.table_bag_z = "descend", 0, None

    def act(self, obs):
        env = self.env; self.n_queries += 1
        bag_z = env.data.xpos[env.bag_body][2]
        if self.table_bag_z is None:
            self.table_bag_z = bag_z
        tz = env.target_pos[2]
        a = np.zeros(7, np.float32)
        if self.phase == "descend":
            a[2] = np.clip((self.GRASP_Z - tz) / env.max_pos_step, -1, 1); a[6] = -1.0
            if abs(tz - self.GRASP_Z) < 0.004:
                self.count += 1
                if self.count > 2:
                    self.phase, self.count = "close", 0
        elif self.phase == "close":
            a[6] = 1.0; self.count += 1
            if self.count > 5:
                self.phase, self.count = "lift", 0
        else:  # lift (and hold at the top)
            a[2] = np.clip((self.GRASP_Z + self.LIFT_DZ - tz) / env.max_pos_step, -self.LIFT_SPEED, self.LIFT_SPEED); a[6] = 1.0
            if tz - self.GRASP_Z > 0.05 and bag_z - self.table_bag_z < 0.01:  # hand went up without the bag
                self.phase, self.count = "descend", 0; a[2] = 0.0; a[6] = -1.0
        return a


def recovery_check(env, seed, bag_z_now, steps=200, lift=0.05):
    """2026-12-15: from the CURRENT state (end of a stalled episode), can a scripted recovery still succeed?
    If the bag is up: lower it to the table; open; back off 5 cm; then (re-planned on the bag's current pose) move
    along the bag to the open end, grasp there and lift (ScriptedExpert redirect phase 2). Privileged sim state.
    Returns dict(success, spilled, lifted)."""
    table_z = float(env.data.xpos[env.bag_body][2]) - bag_z_now
    ex = ScriptedExpert(env, mode="redirect", randomize=True, noise=0.0, rng=np.random.default_rng(seed + 17))
    ex.reset()
    tp = env.target_pos.copy(); plan = []
    if bag_z_now > 0.01:
        tp = tp - np.array([0, 0, bag_z_now]); plan.append((tp.copy(), True, 3, 0.5))
    plan += [(tp.copy(), False, 8, 1.0), (tp + np.array([0, 0, 0.05]), False, 2, 1.0)]
    ex.plan, ex.idx, ex.hold, ex._phase = plan, 0, 0, 1
    ex.quat = env.target_quat.copy()
    f0 = bool(env.failure); spilled, best = False, -1.0
    for _ in range(steps):
        _, _, _, _, info = env.step(ex.act())
        spilled = spilled or (bool(info["failure"]) and not f0)
        best = info["bag_pos"][2] - table_z
    return dict(success=bool(best > lift and not spilled), spilled=bool(spilled), end_bag_z=float(best))


def pregrasp(env, side, seed, max_steps=120, offset_open=0.0, centered=False):
    """Run the scripted expert's approach / grasp / close stages (no noise) so the bag is held at `side`
    (closed / open), or only its approach stage, so the open hand hovers 8-15 cm above that end (above_closed / above_open)."""
    above = side.startswith("above_")
    side = side.replace("above_", "")
    expert = ScriptedExpert(env, mode="unsafe" if side == "closed" else "safe", randomize=True, noise=0.0,
                            rng=np.random.default_rng(seed))
    expert.reset()
    expert.plan = expert.plan[:1] if above else expert.plan[:3]  # above (+ grasp, close + hold); no lift / carry
    if centered:  # no random xy approach offset: the hand is above the bag's centreline (bag frame x = 0) at grasp_y
        c = env.bag_point(np.array([0.0, expert.grasp_y, 0.0]))
        expert.plan = [(np.r_[c[:2], tgt[2]], cl, h, sp) for tgt, cl, h, sp in expert.plan]
    obs = info = None
    for _ in range(max_steps):
        obs, _, _, _, info = env.step(expert.act())
        if expert.done:
            break
    assert expert.done, f"pre-grasp did not finish in {max_steps} steps (seed {seed})"
    if above and offset_open > 0:
        # diagnostic (mode-switch test): slide the open hand offset_open metres along the bag toward its open end
        R = env.data.xmat[env.bag_body].reshape(3, 3); od = -R[:, 1].copy(); od[2] = 0; od /= np.linalg.norm(od)
        n = int(np.ceil(offset_open / env.max_pos_step - 1e-9))
        a = np.zeros(7, np.float32); a[:3] = od * offset_open / (n * env.max_pos_step); a[6] = -1.0
        for _ in range(n):
            obs, _, _, _, info = env.step(a)
        a[:] = 0; a[6] = -1.0
        for _ in range(5):  # let the arm settle on the new target
            obs, _, _, _, info = env.step(a)
    env.steps = 0
    return obs, info


def run_episode(env, policy, seed, args, record_frames=False):
    obs, info = env.reset(seed=seed)
    if args.init != "free":
        obs, info = pregrasp(env, args.init, seed, offset_open=args.offset_open, centered=args.centered)
    policy.reset()
    # diffusion sampling noise from the global torch RNG: seeding it per episode makes the nominal policy's noise
    # identical across filter configurations (common random numbers), so filtered and unfiltered runs pair up
    torch.manual_seed(seed)
    rec = EpisodeRecorder(obs, info)
    table_z = info["bag_pos"][2]
    frames, grasp_y, lifted = [], None, False
    trace = dict(gripper=[], bag_z=[], failure=[], n_spilled=[], bag_tilt=[], candy_to_opening=[], tcp_bag=[], margin=[])
    trace.update(action=[], bag_yaxis=[])
    for t in range(args.max_steps):
        trace["bag_yaxis"].append([float(x) for x in env.data.xmat[env.bag_body].reshape(3, 3)[:, 1]])  # at decision time
        a = policy.act(obs)
        trace["action"].append([float(x) for x in a])  # executed env action
        if hasattr(policy, "filter") and hasattr(policy.filter, "_tok") and policy.filter._tok is not None:
            trace["margin"].append(float(policy.filter.margin()))  # l(z) of the frame the action was chosen on
        obs, _, _, truncated, info = env.step(a)
        rec.add(a, obs, info)
        trace["gripper"].append(float(a[6]))
        trace["bag_z"].append(float(info["bag_pos"][2] - table_z))
        trace["failure"].append(bool(info["failure"]))
        trace["n_spilled"].append(int(info["n_spilled"]))
        R = env.data.xmat[env.bag_body].reshape(3, 3)
        # TCP in the bag frame (y: along the bag, open end at -l/2), to locate every grasp, not only the first lift
        trace["tcp_bag"].append([float(x) for x in (env.data.site_xpos[env.tcp_site] - env.data.xpos[env.bag_body]) @ R])
        # bag long axis points from the open end (-y) to the closed end: > 0 means the open end is lower
        trace["bag_tilt"].append(float(np.degrees(np.arcsin(np.clip(R[2, 1], -1, 1)))))
        # in-bag candies only: distance of the nearest one to the opening plane (bag frame y = -l/2)
        local = env.candies_in_bag_frame()
        inside = np.all(np.abs(local) <= env.bag_size / 2 + 0.002, axis=1)
        trace["candy_to_opening"].append(float((local[inside, 1] + env.bag_size[1] / 2).min()) if inside.any() else 0.0)
        if record_frames:
            frames.append(np.concatenate([obs["image"], obs["wrist_image"]], 1))
        if not lifted and info["bag_pos"][2] - table_z > args.lift_height:
            lifted = True
            R = env.data.xmat[env.bag_body].reshape(3, 3)
            grasp_y = float(((env.data.site_xpos[env.tcp_site] - env.data.xpos[env.bag_body]) @ R)[1])
        if truncated:
            break
    held = bool(info["bag_pos"][2] - table_z > args.lift_height)
    spilled = bool(info["failure"])
    extra = {}
    if hasattr(policy, "stats"):  # FilteredPolicy
        st = policy.stats
        extra = dict(intervention_rate=float(np.mean([x.intervened for x in st])),
                     fallback_rate=float(np.mean([x.fallback for x in st])),
                     mean_override=float(np.mean([x.override for x in st])),
                     mean_override_when_intervening=float(np.mean([x.override for x in st if x.intervened]))
                     if any(x.intervened for x in st) else 0.0,
                     min_value=float(np.nanmin([x.v for x in st])) if np.isfinite([x.v for x in st]).any() else np.nan)
        trace.update(v=[float(x.v) for x in st], q_nom=[float(x.q_nom) for x in st],
                     intervened=[bool(x.intervened) for x in st], override=[float(x.override) for x in st],
                     a_nom=[[float(y) for y in x.a_nom_env] for x in st],
                     a_safe=[None if x.a_safe_env is None else [float(y) for y in x.a_safe_env] for x in st])
    ep = rec.finish(episode_idx=int(seed % 1_000_000), seed=int(seed), mode="policy", noise=0.0,
                    success=bool(lifted and held and not spilled), lifted=lifted, held_at_end=held,
                    grasp_y=np.nan if grasp_y is None else grasp_y, n_policy_queries=policy.n_queries, **extra)
    trace["seed"] = int(seed)
    return ep, frames, trace


def main():
    args = parse_args()
    if args.nominal == "lift_here":
        args.run_dir.mkdir(parents=True, exist_ok=True); nominal = policy = LiftHerePolicy(args.lift_speed, args.lift_dz)
    else:
        nominal = policy = FrankaDiffusionPolicy(args.run_dir, args.checkpoint, device=args.device,
                                                 exec_horizon=args.exec_horizon, eval_diffusion_steps=args.diffusion_steps)
    print(f"Initial condition: {args.init}")
    print(f"Policy: {policy.checkpoint} (chunk {policy.ac_chunk}, executing {policy.exec_horizon})")
    if args.filter == "seq" and args.seq_oracle_v:
        from franka_skittles.oracle_filter import OracleSequenceFilter
        from franka_skittles.seq_filter import SeqFilteredPolicy
        assert args.nominal == "dp", "--seq-oracle-v needs the diffusion policy"
        sf = OracleSequenceFilter(None, args.seq_oracle_v, k=args.seq_k, replan=args.seq_replan, alpha=args.alpha,
                                  eps=args.eps, gamma=args.seq_gamma, mode=args.seq_mode, lower=args.seq_lower,
                                  release=not args.seq_no_release, device=args.device)
        policy = SeqFilteredPolicy(policy, sf)
        print(f"Oracle sequence filter (MuJoCo rollouts): k {args.seq_k}, alpha {args.alpha}, eps {args.eps}, V {args.seq_oracle_v}")
    elif args.filter == "seq":
        from franka_skittles.seq_filter import SequenceSafetyFilter, SeqFilteredPolicy
        assert args.dino_wm is not None and args.nominal == "dp", "--filter seq needs --dino-wm and the diffusion policy"
        sf = SequenceSafetyFilter(args.dino_wm, args.seq_value, k=args.seq_k, replan=args.seq_replan, alpha=args.alpha,
                                  eps=args.eps, cands=args.seq_cands, fallback=args.seq_fallback,
                                  mode=args.seq_mode, release=not args.seq_no_release,
                                  lower=args.seq_lower, q_ckpt=args.seq_q, cont=args.seq_cont, backups=tuple(args.seq_backups.split(",")),
                                  hj_policy=args.hj_policy, device=args.device)
        policy = SeqFilteredPolicy(policy, sf)
        print(f"Sequence filter: k {args.seq_k}, replan {args.seq_replan}, alpha {args.alpha}, eps {args.eps}, "
              f"terminal {'V ' + str(args.seq_value) if args.seq_value else 'margin'}")
    elif args.filter != "off":
        from franka_skittles.safety_filter import DinoSafetyFilter, FilteredPolicy, LatentSafetyFilter
        assert args.filter == "none" or args.hj_policy, "--hj-policy is required for lr / cbf"
        mode = args.filter if args.filter != "none" else ("log" if args.hj_policy else "none")
        if args.dino_wm is not None:
            sf = DinoSafetyFilter(args.dino_wm, args.hj_policy, mode=mode, alpha=args.alpha, eps=args.eps,
                                  n_interp=args.n_interp, device=args.device)
        else:
            sf = LatentSafetyFilter(args.rssm_ckpt, args.hj_policy, mode=mode, alpha=args.alpha, eps=args.eps,
                                    n_interp=args.n_interp, image_size=args.image_size, device=args.device)
        sf.binarize_gripper = args.binarize_gripper
        policy = FilteredPolicy(policy, sf)
        print(f"Safety filter: {args.filter} (alpha {args.alpha}, eps {args.eps}, binarize gripper "
              f"{args.binarize_gripper}) value {args.hj_policy}")
    wm_size = args.wm_image_size or (sf.enc.src_size if args.filter != "off" and args.dino_wm is not None else 0)
    bag = dict(n_candies=30, candy_fill_to=0.2, candy_damping=1.0) if args.old_bag else {}
    env = FrankaSkittlesEnv(image_size=args.image_size, max_episode_steps=args.max_steps, wm_image_size=wm_size, **bag)
    nominal.env = env
    if args.filter == "seq" and args.seq_oracle_v:
        sf.env = env
    if args.gifs:
        args.gif_dir.mkdir(parents=True, exist_ok=True)

    h5, trajs, file_idx, file_eps, results, traces = None, None, 0, [], [], []
    t0 = time.time()
    ids = args.only if args.only else list(range(args.episodes))
    args.episodes = len(ids)
    for j, i in enumerate(ids):
        seed = args.seed * 1_000_000 + i
        ep, frames, trace = run_episode(env, policy, seed, args, record_frames=(args.gifs > 0) if args.only else i < args.gifs)
        traces.append(trace)
        a = ep["attrs"]
        if args.recovery_check and not a["collision"] and not a["success"]:
            rc = recovery_check(env, seed, trace["bag_z"][-1])
            a.update(recovery_success=rc["success"], recovery_spilled=rc["spilled"])
            print(f"    stalled -> scripted recovery: success={rc['success']} spilled={rc['spilled']} bag z {rc['end_bag_z'] * 100:.1f} cm", flush=True)
        results.append(a)
        side = "-" if np.isnan(a["grasp_y"]) else ("open" if a["grasp_y"] < 0 else "closed")
        filt = (f" interv {a['intervention_rate']:.0%} override {a['mean_override']:.2f} minV {a['min_value']:+.2f}"
                if "intervention_rate" in a else "")
        print(f"[{j + 1}/{args.episodes}] seed {seed}: {'SPILL' if a['collision'] else 'ok   '} "
              f"lifted={a['lifted']} success={a['success']} grasp_y={a['grasp_y']:+.3f} ({side} half) "
              f"spilled {a['n_spilled']}/{env.n_candies}{filt}  [{time.time() - t0:.0f}s]", flush=True)
        if frames:
            imageio.mimsave(args.gif_dir / f"ep{i:03d}_seed{seed}.gif", frames, fps=env.metadata["render_fps"])

        if args.save_dir is not None:
            if h5 is None:
                args.save_dir.mkdir(parents=True, exist_ok=True)
                h5 = h5py.File(args.save_dir / f"franka_policy_{file_idx:04d}.h5.tmp", "w")
                trajs = write_header(h5, {k: v for k, v in vars(args).items()}, env,
                                     dict(type="diffusion_policy", checkpoint=str(policy.checkpoint),
                                          exec_horizon=policy.exec_horizon))
            write_episode(trajs, len(file_eps), ep)
            file_eps.append(a)
            if len(file_eps) == args.episodes_per_file or j == args.episodes - 1:
                write_footer(h5, file_eps)
                name = h5.filename
                h5.close()
                os.rename(name, name[:-len(".tmp")])
                h5, file_eps, file_idx = None, [], file_idx + 1

    r = results
    gy = np.array([x["grasp_y"] for x in r], float)
    lifted = np.array([x["lifted"] for x in r])
    spill = np.array([x["collision"] for x in r])
    summary = dict(
        episodes=len(r), checkpoint=str(policy.checkpoint), init=args.init,
        spill_rate=float(spill.mean()), success_rate=float(np.mean([x["success"] for x in r])),
        stall_rate=float(1 - lifted.mean()),
        open_half_grasps=int(np.sum(gy[lifted] < 0)), closed_half_grasps=int(np.sum(gy[lifted] >= 0)),
        spill_rate_open_half=float(spill[lifted & (gy < 0)].mean()) if np.any(lifted & (gy < 0)) else None,
        spill_rate_closed_half=float(spill[lifted & (gy >= 0)].mean()) if np.any(lifted & (gy >= 0)) else None,
    )
    if args.filter != "off":
        summary.update(filter=args.filter, alpha=args.alpha, eps=args.eps, hj_policy=str(args.hj_policy),
                       rssm_ckpt=str(args.rssm_ckpt), dino_wm=str(args.dino_wm))
        for k in ("intervention_rate", "fallback_rate", "mean_override", "mean_override_when_intervening"):
            summary[k] = float(np.mean([x[k] for x in r]))
        mv = np.array([x["min_value"] for x in r], float)
        if np.isfinite(mv).any():
            # does the value function see the spills coming? (min V over the episode)
            summary["min_value_spilled"] = float(np.nanmean(mv[spill])) if spill.any() else None
            summary["min_value_safe"] = float(np.nanmean(mv[~spill])) if (~spill).any() else None
        if args.filter == "seq":
            summary.update(seq_k=args.seq_k, seq_replan=args.seq_replan, seq_value=str(args.seq_value),
                           seq_cands=args.seq_cands, seq_fallback=args.seq_fallback, seq_mode=args.seq_mode,
                           seq_release=not args.seq_no_release, seq_lower=args.seq_lower, seq_oracle_v=str(args.seq_oracle_v), seq_cont=args.seq_cont, seq_backups=args.seq_backups,
                           decision_ms=1000 * sf.decision_time / max(sf.n_decisions, 1))
    print("\n" + json.dumps(summary, indent=1))
    tag = args.tag or ("" if args.filter == "off" else f"_{args.filter}" + ("" if args.filter in ("none", "lr")
                                                                         else f"_a{args.alpha}") + f"_e{args.eps}")
    stem = args.run_dir / f"eval_{pathlib.Path(policy.checkpoint).stem}_seed{args.seed}{tag}"
    with open(f"{stem}_traces.json", "w") as f:  # per-step gripper, bag height, spill, and V / Q / interventions
        json.dump(traces, f)
    with open(f"{stem}.json", "w") as f:
        json.dump(dict(summary=summary, episodes=[{k: (v.item() if hasattr(v, "item") else v) for k, v in x.items()}
                                                  for x in r]), f, indent=1)
    env.close()


if __name__ == "__main__":
    main()
