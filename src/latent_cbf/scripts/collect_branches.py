#!/usr/bin/env python3
"""
Branched rollouts for world-model data: run the diffusion policy with the DINO-WM CBF filter (as eval_franka_il.py
--filter cbf), and at the moments the world model gets wrong -- the filter starts intervening, the gripper opens with
the bag lifted, plus one random lifted step per episode -- save the full MuJoCo state and roll out several different
action sequences from it. Each branch is real physics with real frames and real spill labels; the main episode then
continues from the restored state as if nothing happened.

A branch point at step t also branches from t - --lead (a few steps before the intervention), when that is available.

Branch types (each --branch-len steps):
  nominal      the diffusion policy without the filter
  filtered     the filtered policy again, with fresh diffusion noise
  safe         pi_safe(z) every step (the HJ actor), gripper rounded to +-1 as executed
  safe_noise   pi_safe(z) + N(0, 0.3) in world-model units
  release      open the gripper now, no motion
  lower_release  move down until the bag is ~1 cm above the table (or 15 steps), then open the gripper
  hold         no motion, gripper closed
  random       random translation / rotation held 1-5 steps, gripper occasionally flipped
Steering branches (for --point-rule approach, 2026-12-11): the diffusion policy's own action with its component along
the bag (horizontal, bag y axis) replaced by c for the first k steps (k drawn per branch point from --steer-steps, the
same k for every branch of the point), then the unfiltered diffusion policy continues from wherever that left the hand.
c > 0 moves toward the open end; 1.0 = 2 cm/step (env units), the shift the WM action-response check uses.
  open05 / open1        c = +0.5 / +1.0
  closed05 / closed1    c = -0.5 / -1.0
With --point-rule approach the branch points are before the first grasp (gripper never closed yet) with the hand
above the bag, instead of filter interventions / releases.

Every branch episode starts with the --prefix real frames before the branch point (the world model's history needs
them), then the branch's own steps. Main episodes are saved too (mode "main").

  python scripts/collect_branches.py --run-dir <DATA_ROOT>/diffusion/franka_il --dino-wm <run> --hj-policy <pth> \
      --init closed --alpha 0.95 --episodes 10 --seed 6000 --save-dir <DATA_ROOT>/trajs/franka_paper256/train/branch_closed_a0.95
"""

import argparse
import copy
import json
import os
import pathlib
import sys
import time
from collections import deque

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")

import h5py
import mujoco
import numpy as np
import torch

from franka_skittles.diffusion_policy import FrankaDiffusionPolicy
from franka_skittles.dreamer_data import GRIPPER_DIM
from franka_skittles.franka_skittles_env import FrankaSkittlesEnv
from franka_skittles.safety_filter import DinoSafetyFilter, FilteredPolicy
from franka_skittles.trajectory_io import EpisodeRecorder, write_episode, write_footer, write_header
from scripts.eval_franka_il import pregrasp

BRANCHES = ("nominal", "filtered", "safe", "safe_noise", "release", "lower_release", "hold", "random")
STEER = {"open05": 0.5, "open1": 1.0, "closed05": -0.5, "closed1": -1.0}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=pathlib.Path, required=True)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--dino-wm", type=pathlib.Path, required=True)
    p.add_argument("--hj-policy", type=pathlib.Path, required=True)
    p.add_argument("--alpha", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--init", choices=["free", "closed", "open", "above_closed", "above_open"], default="closed")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=6000)
    p.add_argument("--max-steps", type=int, default=150)
    p.add_argument("--exec-horizon", type=int, default=8)
    p.add_argument("--branch-len", type=int, default=30)
    p.add_argument("--prefix", type=int, default=4, help="real frames before the branch point kept in each branch")
    p.add_argument("--lead", type=int, default=4, help="also branch this many steps before an intervention onset")
    p.add_argument("--max-points", type=int, default=4, help="branch points per main episode")
    p.add_argument("--lift-z", type=float, default=0.01, help="bag height (m) above which the bag counts as lifted")
    p.add_argument("--point-rule", choices=["filter", "approach", "lift"], default="filter",
                   help="filter: interventions / releases / random lifted step; approach: before the first grasp, hand "
                        "above the bag; lift (2026-12-15): when the gripper closes and when the bag first rises "
                        "past each --lift-levels height")
    p.add_argument("--lift-levels", type=str, default="0.01,0.03,0.06", help="lift rule: bag heights (m)")
    p.add_argument("--main-policy", choices=["filtered", "nominal"], default="filtered",
                   help="policy of the main episodes: the CBF-filtered DP (default) or the unfiltered DP")
    p.add_argument("--branches", type=str, default=",".join(BRANCHES),
                   help="comma list of branch kinds (" + ", ".join(BRANCHES + tuple(STEER)) + ")")
    p.add_argument("--old-bag", action="store_true", help="30-candy bag (as franka_stiff256, run20, the DP); default env = 50")
    p.add_argument("--steer-steps", type=str, default="2,8", help="min,max steps of the along-bag override (inclusive)")
    p.add_argument("--point-prob", type=float, default=0.35, help="approach rule: chance an eligible step becomes a point")
    p.add_argument("--save-dir", type=pathlib.Path, required=True)
    p.add_argument("--episodes-per-file", type=int, default=100)
    p.add_argument("--check-determinism", action="store_true", help="verify restore + replay reproduces the main run")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


class Collector:
    def __init__(self, args):
        self.a = args
        dp = FrankaDiffusionPolicy(args.run_dir, args.checkpoint, device=args.device, exec_horizon=args.exec_horizon)
        self.sf = DinoSafetyFilter(args.dino_wm, args.hj_policy, mode="cbf", alpha=args.alpha, eps=args.eps,
                                   device=args.device)
        self.pol = FilteredPolicy(dp, self.sf)
        bag = dict(n_candies=30, candy_fill_to=0.2, candy_damping=1.0) if args.old_bag else {}
        self.env = FrankaSkittlesEnv(image_size=128, max_episode_steps=10 ** 6, wm_image_size=self.sf.enc.src_size, **bag)
        self.norm = self.sf.normalizer
        self.rng = np.random.default_rng(args.seed)
        self.kinds = tuple(args.branches.split(","))
        assert all(k in BRANCHES or k in STEER for k in self.kinds), self.kinds
        self.steer_lo, self.steer_hi = map(int, args.steer_steps.split(","))
        self.steer_k = self.steer_lo
        self.h5 = self.trajs = None
        self.file_idx, self.file_eps, self.n_written = 0, [], 0

    # ------------------------------------------------------------------ snapshots
    def snapshot(self):
        env, dp, sf = self.env, self.pol.policy, self.sf
        # the whole MjData, not just the integration state: after mj_step the derived quantities (site_xpos, ...) are
        # from before the last integration and the IK controller reads them, so a mj_forward refresh would diverge
        return dict(mj=copy.copy(env.data), target_pos=env.target_pos.copy(), target_quat=env.target_quat.copy(), failure=env.failure,
                    steps=env.steps, dp_queue=[q.copy() for q in dp._queue],
                    dp_hist={c: deque(h, maxlen=h.maxlen) for c, h in dp._img_hist.items()}, dp_n=dp.n_queries,
                    sf={k: getattr(sf, k) for k in ("_prev_action", "_prev_prop", "_tok", "_prop", "feat", "last")},
                    n_stats=len(self.pol.stats), torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)

    def restore(self, s):
        env, dp, sf = self.env, self.pol.policy, self.sf
        mujoco.mj_copyData(env.data, env.model, s["mj"])
        env.target_pos, env.target_quat = s["target_pos"].copy(), s["target_quat"].copy()
        env.failure, env.steps = s["failure"], s["steps"]
        dp._queue = [q.copy() for q in s["dp_queue"]]
        dp._img_hist = {c: deque(h, maxlen=h.maxlen) for c, h in s["dp_hist"].items()}
        dp.n_queries = s["dp_n"]
        for k, v in s["sf"].items():
            setattr(sf, k, v)
        del self.pol.stats[s["n_stats"]:]
        torch.set_rng_state(s["torch_rng"])
        if s["cuda_rng"] is not None:
            torch.cuda.set_rng_state(s["cuda_rng"])

    # ------------------------------------------------------------------ branch actions
    def _pi_safe_env(self, obs, noise=0.0):
        self.sf.observe(obs)
        a = self.sf._pi_safe()
        if noise:
            a = a + self.rng.normal(0, noise, a.shape).astype(np.float32)
        a_env = np.clip(self.norm.denormalize(a), -1, 1)
        a_env[GRIPPER_DIM] = 1.0 if a_env[GRIPPER_DIM] > 0 else -1.0
        self.sf._prev_action = self.norm.normalize(a_env)
        return a_env.astype(np.float32)

    def open_dir(self):
        """horizontal unit vector along the bag toward its open end (bag -y, as in eval_franka_il.pregrasp)"""
        R = self.env.data.xmat[self.env.bag_body].reshape(3, 3)
        od = -R[:, 1].copy(); od[2] = 0
        return od / (np.linalg.norm(od) + 1e-9)

    def branch_actor(self, kind, table_z):
        """Returns act(obs, info, k) for one branch."""
        grip0 = 1.0
        if kind in STEER:
            c, n = STEER[kind], self.steer_k

            def act(obs, info, k):
                a = np.asarray(self.pol.policy.act(obs), np.float32).copy()
                if k < n:
                    od = self.open_dir()
                    a[:3] += (c - float(a[:3] @ od)) * od
                    a[:3] = np.clip(a[:3], -1, 1)
                return a
            return act
        if kind == "nominal":
            return lambda obs, info, k: self.pol.policy.act(obs)
        if kind == "filtered":
            return lambda obs, info, k: self.pol.act(obs)
        if kind == "safe":
            return lambda obs, info, k: self._pi_safe_env(obs)
        if kind == "safe_noise":
            return lambda obs, info, k: self._pi_safe_env(obs, noise=0.3)
        if kind == "release":
            return lambda obs, info, k: np.array([0, 0, 0, 0, 0, 0, -1], np.float32)
        if kind == "hold":
            return lambda obs, info, k: np.array([0, 0, 0, 0, 0, 0, 1], np.float32)
        if kind == "lower_release":
            st = dict(open=False)

            def act(obs, info, k):
                if not st["open"] and (info["bag_pos"][2] - table_z < 0.01 or k >= 15):
                    st["open"] = True
                if st["open"]:
                    return np.array([0, 0, 0, 0, 0, 0, -1], np.float32)
                return np.array([0, 0, -self.rng.uniform(0.3, 0.8), 0, 0, 0, 1], np.float32)
            return act
        if kind == "random":
            st = dict(a=None, left=0, grip=grip0)

            def act(obs, info, k):
                if st["left"] <= 0:
                    if self.rng.random() < (0.2 if st["grip"] > 0 else 0.3):
                        st["grip"] = -st["grip"]
                    st["a"] = np.concatenate([self.rng.uniform(-1, 1, 6), [st["grip"]]]).astype(np.float32)
                    st["left"] = int(self.rng.integers(1, 6))
                st["left"] -= 1
                return st["a"].copy()
            return act
        raise ValueError(kind)

    # ------------------------------------------------------------------ writing
    def write(self, ep):
        a = self.a
        if self.h5 is None:
            a.save_dir.mkdir(parents=True, exist_ok=True)
            self.h5 = h5py.File(a.save_dir / f"franka_branch_{self.file_idx:04d}.h5.tmp", "w")
            self.trajs = write_header(self.h5, vars(a), self.env, dict(type="branched_filter_rollouts",
                                                                       checkpoint=str(self.pol.checkpoint)))
        write_episode(self.trajs, len(self.file_eps), ep)
        self.file_eps.append(ep["attrs"])
        self.n_written += 1
        if len(self.file_eps) >= a.episodes_per_file:
            self.close_file()

    def close_file(self):
        if self.h5 is None:
            return
        write_footer(self.h5, self.file_eps)
        name = self.h5.filename
        self.h5.close()
        os.rename(name, name[:-len(".tmp")])
        self.h5, self.file_eps, self.file_idx = None, [], self.file_idx + 1

    # ------------------------------------------------------------------ episodes
    def run_branches(self, t_b, snap, hist, seed, table_z, why):
        """hist: list of (obs, info, action-into-this-obs) for main steps 0..t (index = step). snap: state before
        the action at t_b (i.e. at obs t_b). Returns {kind: spilled}."""
        a = self.a
        out = {}
        p0 = max(0, t_b - a.prefix)
        self.steer_k = int(self.rng.integers(self.steer_lo, self.steer_hi + 1))
        for kind in self.kinds:
            self.restore(snap)
            torch.manual_seed(seed * 1000 + t_b * 10 + self.kinds.index(kind))
            rec = EpisodeRecorder(hist[p0][0], hist[p0][1])
            for k in range(p0 + 1, t_b + 1):
                rec.add(hist[k][2], hist[k][0], hist[k][1])
            obs, info = hist[t_b][0], hist[t_b][1]
            actor = self.branch_actor(kind, table_z)
            for k in range(a.branch_len):
                act = actor(obs, info, k)
                obs, _, _, _, info = self.env.step(act)
                rec.add(act, obs, info)
            spilled = bool(info["failure"])
            out[kind] = spilled
            self.write(rec.finish(episode_idx=self.n_written, seed=int(seed), mode=f"branch_{kind}", noise=0.0,
                                  success=False, branch_t=int(t_b), branch_prefix=int(t_b - p0), branch_why=why,
                                  alpha=a.alpha, init=a.init,
                                  steer_steps=int(self.steer_k) if kind in STEER else 0))
        return out

    def run_episode(self, i):
        a, env = self.a, self.env
        seed = a.seed * 1_000_000 + i
        obs, info = env.reset(seed=seed)
        if a.init != "free":
            obs, info = pregrasp(env, a.init, seed)
        self.pol.reset()
        torch.manual_seed(seed)
        table_z = info["bag_pos"][2]
        hist = [(obs, info, None)]
        snaps = deque(maxlen=a.lead + 1)  # snapshot before the action at each recent step
        rec = EpisodeRecorder(obs, info)
        points, last_iv, grip_prev, random_done, grasped = [], -10, 1.0, False, False
        lift_levels, lift_done = [float(x) for x in a.lift_levels.split(",")], set()
        if a.point_rule == "lift":
            grip_prev = -1.0  # the hand starts open: the first close is a grasp
        results = []
        for t in range(a.max_steps):
            snaps.append((t, self.snapshot()))
            if a.main_policy == "nominal":
                act = np.asarray(self.pol.policy.act(obs), np.float32); iv = False
            else:
                act = self.pol.act(obs)
                iv = bool(self.pol.stats[-1].intervened)
            obs, _, _, _, info = env.step(act)
            rec.add(act, obs, info)
            hist.append((obs, info, act))
            lifted = hist[t][1]["bag_pos"][2] - table_z > a.lift_z  # bag state when the action at t was chosen
            pre_spill = not hist[t][1]["failure"]
            why = None
            if a.point_rule == "lift":
                bz = hist[t][1]["bag_pos"][2] - table_z
                if grip_prev < 0 and act[GRIPPER_DIM] > 0:
                    why = "grasp"
                else:
                    for lv in lift_levels:
                        if bz > lv and lv not in lift_done:
                            lift_done.add(lv); why = f"lift{int(round(lv * 100))}"; break
            elif a.point_rule == "approach":
                grasped = grasped or act[GRIPPER_DIM] > 0
                if not grasped and self.above_bag(hist[t][1]) and self.rng.random() < a.point_prob:
                    why = "approach"
            elif iv and t - last_iv > 3:
                why = "intervention"
            elif lifted and grip_prev > 0 and act[GRIPPER_DIM] < 0:
                why = "release"
            elif lifted and not random_done and self.rng.random() < 0.05:
                why, random_done = "random", True
            if iv:
                last_iv = t
            grip_prev = act[GRIPPER_DIM]
            gap_ok = not points or t - points[-1] > (1 if a.point_rule == "lift" else 3)
            if why and pre_spill and t >= 1 and len(points) < a.max_points and gap_ok:
                cur = self.snapshot()
                todo = [t] + ([t - a.lead] if why == "intervention" and t - a.lead >= 1 else [])
                if why == "approach":  # branch from the state before the action at t (as for the other rules)
                    todo = [t]
                for tb in todo:
                    sn = dict(snaps).get(tb)
                    if sn is None:
                        continue
                    if a.check_determinism and tb == t:
                        self.check(sn, act, hist[t + 1][0])
                    results.append(dict(seed=seed, t=tb, why=why if tb == t else "pre_intervention",
                                        bag_z=float(hist[tb][1]["bag_pos"][2] - table_z),
                                        **{f"spill_{k}": v for k, v in self.run_branches(tb, sn, hist, seed, table_z,
                                                                                         why).items()}))
                points.append(t)
                self.restore(cur)
        spilled = bool(info["failure"])
        for r in results:
            r["main_spilled"] = spilled
        st = self.pol.stats
        self.write(rec.finish(episode_idx=self.n_written, seed=int(seed), mode="main", noise=0.0,
                              success=bool(not spilled and info["bag_pos"][2] - table_z > 0.05), branch_t=-1,
                              branch_prefix=0, branch_why="", alpha=a.alpha, init=a.init,
                              intervention_rate=float(np.mean([x.intervened for x in st]))))
        return spilled, results

    def above_bag(self, info):
        """hand (IK target) above the bag: within its footprint + 4 cm, at most 20 cm above it"""
        env = self.env
        R = env.data.xmat[env.bag_body].reshape(3, 3)
        loc = R.T @ (env.target_pos - env.data.xpos[env.bag_body])
        w, l, h = env.bag_size
        return abs(loc[0]) < w / 2 + 0.04 and abs(loc[1]) < l / 2 + 0.04 and 0 < loc[2] < h / 2 + 0.20

    def check(self, snap, act, obs_next):
        """Restore the state before step t, replay the executed action, compare the frame with the main run's."""
        cur = self.snapshot()
        self.restore(snap)
        o, *_ = self.env.step(act)
        diff = np.abs(o["image"].astype(int) - obs_next["image"].astype(int)).max()
        print(f"    determinism check: max pixel diff after restore + replay = {diff}", flush=True)
        self.restore(cur)


def main():
    a = parse_args()
    c = Collector(a)
    print(f"branch collection: init {a.init}, alpha {a.alpha}, {a.episodes} episodes, rule {a.point_rule}, branches {c.kinds}", flush=True)
    t0, all_rows = time.time(), []
    for i in range(a.episodes):
        spilled, rows = c.run_episode(i)
        all_rows += rows
        print(f"[{i + 1}/{a.episodes}] main {'SPILL' if spilled else 'ok   '} branch points {len(rows)}: "
              + "  ".join(f"t{r['t']}({r['why'][:5]}) " + "".join("x" if r[f'spill_{k}'] else "." for k in c.kinds)
                          for r in rows) + f"  [{time.time() - t0:.0f}s, {c.n_written} episodes written]", flush=True)
    c.close_file()
    print("branch order: " + " ".join(c.kinds) + "   (x = spilled within the branch)")
    if all_rows:
        print("spill rate per branch type: " + "  ".join(f"{k} {np.mean([r[f'spill_{k}'] for r in all_rows]):.0%}"
                                                       for k in c.kinds))
        mixed = np.mean([0 < sum(r[f"spill_{k}"] for k in c.kinds) < len(c.kinds) for r in all_rows])
        print(f"branch points where the outcome depends on the action (some spill, some don't): {mixed:.0%} of {len(all_rows)}")
    with open(a.save_dir / "branch_points.json", "w") as f:
        json.dump(all_rows, f, indent=1)
    c.env.close()


if __name__ == "__main__":
    main()
