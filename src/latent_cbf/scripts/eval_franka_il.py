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
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=1000, help="Episode i uses env seed seed*1_000_000 + i "
                   "(demos used seeds 1 and 2, so the default doesn't repeat training bag poses)")
    p.add_argument("--max-steps", type=int, default=150, help="Demos are ~100 steps")
    p.add_argument("--exec-horizon", type=int, default=8, help="Actions executed per policy query")
    p.add_argument("--diffusion-steps", type=int, default=None, help="Default: defaults.yaml eval_diffusion_steps")
    p.add_argument("--image-size", type=int, default=128, help="Must match the training data")
    p.add_argument("--lift-height", type=float, default=0.05)
    p.add_argument("--init", choices=["free", "closed", "open"], default="free",
                   help="Start with the hand free, or with the bag grasped at its closed / open end")
    p.add_argument("--gifs", type=int, default=0, help="Save gifs of the first N episodes")
    p.add_argument("--gif-dir", type=pathlib.Path, default=pathlib.Path("visualizations/franka_il_eval"))
    p.add_argument("--save-dir", type=pathlib.Path, default=None, help="Also write rollouts as trajectory h5 files")
    p.add_argument("--episodes-per-file", type=int, default=50)
    p.add_argument("--device", default="cuda")
    f = p.add_argument_group("safety filter")
    f.add_argument("--filter", choices=["off", "none", "lr", "cbf"], default="off",
                   help="off: no world model at all. none: track the latent and log V, but don't filter")
    f.add_argument("--rssm-ckpt", type=pathlib.Path, default=DREAMER_DIR / "franka" / "rssm_ckpt_15999.pt")
    f.add_argument("--hj-policy", type=pathlib.Path, default=None, help="wm_ddpg.py policy.pth")
    f.add_argument("--alpha", type=float, default=0.85, help="CBF decay rate (paper: 0.85 / 0.925)")
    f.add_argument("--eps", type=float, default=0.05, help="Value margin (paper hardware: 0.05)")
    f.add_argument("--n-interp", type=int, default=400, help="Samples per interpolation line (19 lines)")
    f.add_argument("--tag", type=str, default=None, help="Suffix for the result json")
    return p.parse_args()


def pregrasp(env, side, seed, max_steps=120):
    """Run the scripted expert's approach / grasp / close stages (no noise) so the bag is held at `side`."""
    expert = ScriptedExpert(env, mode="unsafe" if side == "closed" else "safe", randomize=True, noise=0.0,
                            rng=np.random.default_rng(seed))
    expert.reset()
    expert.plan = expert.plan[:3]  # above, grasp, close + hold (drop lift / carry)
    obs = info = None
    for _ in range(max_steps):
        obs, _, _, _, info = env.step(expert.act())
        if expert.done:
            break
    assert expert.done, f"pre-grasp did not finish in {max_steps} steps (seed {seed})"
    env.steps = 0
    return obs, info


def run_episode(env, policy, seed, args, record_frames=False):
    obs, info = env.reset(seed=seed)
    if args.init != "free":
        obs, info = pregrasp(env, args.init, seed)
    policy.reset()
    # diffusion sampling noise from the global torch RNG: seeding it per episode makes the nominal policy's noise
    # identical across filter configurations (common random numbers), so filtered and unfiltered runs pair up
    torch.manual_seed(seed)
    rec = EpisodeRecorder(obs, info)
    table_z = info["bag_pos"][2]
    frames, grasp_y, lifted = [], None, False
    trace = dict(gripper=[], bag_z=[], failure=[], n_spilled=[], bag_tilt=[], candy_to_opening=[])
    for t in range(args.max_steps):
        a = policy.act(obs)
        obs, _, _, truncated, info = env.step(a)
        rec.add(a, obs, info)
        trace["gripper"].append(float(a[6]))
        trace["bag_z"].append(float(info["bag_pos"][2] - table_z))
        trace["failure"].append(bool(info["failure"]))
        trace["n_spilled"].append(int(info["n_spilled"]))
        R = env.data.xmat[env.bag_body].reshape(3, 3)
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
                     intervened=[bool(x.intervened) for x in st], override=[float(x.override) for x in st])
    ep = rec.finish(episode_idx=int(seed % 1_000_000), seed=int(seed), mode="policy", noise=0.0,
                    success=bool(lifted and held and not spilled), lifted=lifted, held_at_end=held,
                    grasp_y=np.nan if grasp_y is None else grasp_y, n_policy_queries=policy.n_queries, **extra)
    trace["seed"] = int(seed)
    return ep, frames, trace


def main():
    args = parse_args()
    policy = FrankaDiffusionPolicy(args.run_dir, args.checkpoint, device=args.device,
                                   exec_horizon=args.exec_horizon, eval_diffusion_steps=args.diffusion_steps)
    print(f"Initial condition: {args.init}")
    print(f"Policy: {policy.checkpoint} (chunk {policy.ac_chunk}, executing {policy.exec_horizon})")
    if args.filter != "off":
        from franka_skittles.safety_filter import FilteredPolicy, LatentSafetyFilter
        assert args.filter == "none" or args.hj_policy, "--hj-policy is required for lr / cbf"
        mode = args.filter if args.filter != "none" else ("log" if args.hj_policy else "none")
        sf = LatentSafetyFilter(args.rssm_ckpt, args.hj_policy, mode=mode, alpha=args.alpha, eps=args.eps,
                                n_interp=args.n_interp, image_size=args.image_size, device=args.device)
        policy = FilteredPolicy(policy, sf)
        print(f"Safety filter: {args.filter} (alpha {args.alpha}, eps {args.eps}) value {args.hj_policy}")
    env = FrankaSkittlesEnv(image_size=args.image_size, max_episode_steps=args.max_steps)
    if args.gifs:
        args.gif_dir.mkdir(parents=True, exist_ok=True)

    h5, trajs, file_idx, file_eps, results, traces = None, None, 0, [], [], []
    t0 = time.time()
    for i in range(args.episodes):
        seed = args.seed * 1_000_000 + i
        ep, frames, trace = run_episode(env, policy, seed, args, record_frames=i < args.gifs)
        traces.append(trace)
        a = ep["attrs"]
        results.append(a)
        side = "-" if np.isnan(a["grasp_y"]) else ("open" if a["grasp_y"] < 0 else "closed")
        filt = (f" interv {a['intervention_rate']:.0%} override {a['mean_override']:.2f} minV {a['min_value']:+.2f}"
                if "intervention_rate" in a else "")
        print(f"[{i + 1}/{args.episodes}] seed {seed}: {'SPILL' if a['collision'] else 'ok   '} "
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
            if len(file_eps) == args.episodes_per_file or i == args.episodes - 1:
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
                       rssm_ckpt=str(args.rssm_ckpt))
        for k in ("intervention_rate", "fallback_rate", "mean_override", "mean_override_when_intervening"):
            summary[k] = float(np.mean([x[k] for x in r]))
        mv = np.array([x["min_value"] for x in r], float)
        if np.isfinite(mv).any():
            # does the value function see the spills coming? (min V over the episode)
            summary["min_value_spilled"] = float(np.nanmean(mv[spill])) if spill.any() else None
            summary["min_value_safe"] = float(np.nanmean(mv[~spill])) if (~spill).any() else None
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
