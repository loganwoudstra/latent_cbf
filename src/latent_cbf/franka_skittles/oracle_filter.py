"""Simulator-oracle sequence filter (2026-12-15): the sequence filter of seq_filter.py with a PERFECT model and the
privileged-state value. Each candidate is rolled out k steps in the MuJoCo simulator itself (state saved and restored,
no rendering), scored with the same discounted k-step fold
    G_k = V_priv(s_k);   G_j = (1 - g) l(s_j) + g min(l(s_j), G_{j+1})
where l(s) = -1 once candies have spilled, +1 before (true labels), and V_priv is the offline true-state V of
logs/priv_qv.py. An upper bound for the sequence-filter design: no world-model error, no image representation.
Uses privileged simulator state everywhere; a diagnostic, not a deployable filter.
"""
import copy

import mujoco
import numpy as np
import torch

from franka_skittles.safety_filter import FilterStats
from franka_skittles.seq_filter import GRIP, SequenceSafetyFilter


def quat_R(q):  # MuJoCo (w, x, y, z) -> (N, 3, 3)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def priv_feats(states, priv):
    """Same features as logs/priv_qv.py: proprio, bag pose, hand in the bag frame, bag y / z axes."""
    bp, bq = priv[:, :3], priv[:, 3:7]
    R = quat_R(bq / np.linalg.norm(bq, axis=1, keepdims=True))
    rel = np.einsum("nji,nj->ni", R, states[:, :3] - bp)
    return np.concatenate([states, bp, bq, rel, R[:, :, 1], R[:, :, 2]], 1).astype(np.float32)


class PrivV(torch.nn.Module):
    def __init__(self, D):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(D, 256), torch.nn.LayerNorm(256), torch.nn.ReLU(),
                                       torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256),
                                       torch.nn.ReLU(), torch.nn.Linear(256, 1))
        self.register_buffer("mu", torch.zeros(D)); self.register_buffer("sd", torch.ones(D))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd).squeeze(-1)


class OracleSequenceFilter(SequenceSafetyFilter):
    def __init__(self, env, v_ckpt, k=24, replan=4, alpha=0.5, eps=0.05, gamma=0.99, mode="cbf", lower=False,
                 release=True, device="cuda:0"):
        # no world model: set only what the candidate / decision code of SequenceSafetyFilter uses
        self.env, self.device = env, device
        self.k, self.replan, self.alpha, self.eps, self.gamma, self.mode = k, replan, alpha, eps, gamma, mode
        self.cands, self.steer_steps, self.shifts, self.fallback, self.sticky_tol = "data", (4, 8), (0.5, 1.0), "sticky", 0.02
        self.release, self.lower, self._lift_steps, self.cont = release, lower, 0, "none"
        sd = torch.load(v_ckpt, map_location=device)
        self.V = PrivV(sd["D"]).to(device); self.V.load_state_dict(sd["state_dict"]); self.V.eval()
        self.n_decisions, self.decision_time = 0, 0.0
        self.reset()

    def reset(self):
        self._plan, self._plan_i, self._is_nominal, self._prev_name = None, 0, True, None
        self._grip_now = -1.0
        self.last = FilterStats()

    def observe(self, obs):
        pass

    def _executed(self, a_env):
        self._grip_now = 1.0 if a_env[GRIP] > 0 else -1.0

    # ------------------------------------------------------------------ simulator rollouts
    def _sim_step(self, action):
        """FrankaSkittlesEnv.step without rendering; returns (state, privileged pose, spilled)."""
        env = self.env
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        env.target_pos = env.target_pos + action[:3] * env.max_pos_step
        rotvec = action[3:6] * env.max_rot_step; angle = np.linalg.norm(rotvec)
        if angle > 1e-9:
            dq, nq = np.zeros(4), np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, rotvec / angle, angle); mujoco.mju_mulQuat(nq, dq, env.target_quat)
            env.target_quat = nq / np.linalg.norm(nq)
        env.data.ctrl[7] = 0.0 if action[6] > 0 else 255.0
        for i in range(env.n_substeps):
            if i % 5 == 0:
                env.data.ctrl[:7] = env._ik_joint_targets(env.target_pos, env.target_quat)
            mujoco.mj_step(env.model, env.data)
        return self._state()

    def _state(self):
        env, d = self.env, self.env.data
        fw = d.qpos[env.model.jnt_qposadr[env.model.joint("finger_joint1").id]] * 2
        st = np.concatenate([d.site_xpos[env.tcp_site], env._site_quat(), [fw]]).astype(np.float32)
        pv = np.concatenate([d.xpos[env.bag_body], d.xquat[env.bag_body]]).astype(np.float32)
        return st, pv, env._get_info()["n_spilled"] > 0

    @torch.no_grad()
    def _score(self, cand_env, pi_from=None):
        env = self.env
        snap = dict(mj=copy.copy(env.data), tp=env.target_pos.copy(), tq=env.target_quat.copy())
        out = []
        for c in cand_env:
            mujoco.mj_copyData(env.data, env.model, snap["mj"]); env.target_pos, env.target_quat = snap["tp"].copy(), snap["tq"].copy()
            st, pv, sp = self._state(); fail = sp or env.failure; L = [-1.0 if fail else 1.0]
            for a in c:
                st, pv, sp = self._sim_step(a); fail = fail or sp; L.append(-1.0 if fail else 1.0)
            G = float(self.V(torch.as_tensor(priv_feats(st[None], pv[None]), device=self.device))[0])
            for j in range(len(c) - 1, -1, -1):
                G = (1 - self.gamma) * L[j] + self.gamma * min(L[j], G)
            out.append(G)
        mujoco.mj_copyData(env.data, env.model, snap["mj"]); env.target_pos, env.target_quat = snap["tp"], snap["tq"]
        return np.asarray(out, np.float32)
