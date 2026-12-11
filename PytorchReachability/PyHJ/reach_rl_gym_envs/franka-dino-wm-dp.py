"""
DINO-WM counterpart of franka-wm-dp.py: latent-space "environment" for HJ/DDPG training of the safety value.

reset(): pick a random frame t >= 2 of a random training trajectory, encode frames t-2..t with frozen DINOv2 (read
lazily from the h5 files) and start from that 3-frame history. With probability dp_prob the episode replays the first
`horizon` actions of the diffusion-policy chunk predicted at frame t (the rest by the actor), otherwise the actor acts.
Diverse actions (both off by default): with probability dp_shift_prob a replayed DP chunk is shifted by one random
constant offset (along the bag +-0.3..1 env units, and up / down +-0..0.6), and with probability data_act_prob (an
episode that does not replay the DP) the trajectory's own recorded actions from frame t are replayed.
step(a): one DINO-WM prediction; reward tanh(l(z') / scale); observation = dino_wm.hj_obs of the newest frame.
Actions are in world-model units, as in franka-wm-dp.py.
"""
from typing import Optional

import gymnasium as gym
import h5py
import numpy as np
import torch
from gymnasium import spaces


class Franka_DinoWM_DP_Env(gym.Env):
    def __init__(self, params):
        wm, enc, refs, config, dp, normalizer, scale = params
        from franka_skittles.dino_wm import hj_obs_dim
        self.wm, self.enc, self.refs, self.dp, self.normalizer, self.scale = wm, enc, refs, dp, normalizer, scale
        self.device = config.device
        self.render_mode = None
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(hj_obs_dim(wm),), dtype=np.float32)
        self.action_space = spaces.Box(low=-1, high=1, shape=(config.num_actions,), dtype=np.float32)
        self.horizon, self.dp_prob, self.no_gp = config.imag_episode_len, config.dp_prob, config.no_gp
        # round the actor's gripper output to the +-1 the robot executes (the world model only saw +-1 in its data)
        self.binarize_gripper = getattr(config, "binarize_gripper", False)
        self.dp_shift_prob = float(getattr(config, "dp_shift_prob", 0.0) or 0.0)
        self.data_act_prob = float(getattr(config, "data_act_prob", 0.0) or 0.0)
        self._files = {}

    def _group(self, ref):
        p, k = ref
        if p not in self._files:
            self._files[p] = h5py.File(p, "r")
        return self._files[p]["trajectories"][k]

    @staticmethod
    def _open_dir(q):
        """horizontal unit vector from the bag's closed end toward its open end (bag frame -y), from its quaternion"""
        w, x, y, z = q
        ya = np.array([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)])
        od = -ya; od[2] = 0
        return od / (np.linalg.norm(od) + 1e-9)

    def _dp_actions(self, front, wrist, state, shift=None):
        self.dp.reset()
        chunk = self.dp.predict_chunk({"image": front, "wrist_image": wrist, "state": state})[:self.horizon]
        if shift is not None:
            chunk = chunk.copy(); chunk[:, :3] += shift
        chunk = np.clip(chunk, -1, 1)
        chunk[:, 6] = np.where(chunk[:, 6] > 0, 1.0, -1.0)
        return list(self.normalizer.normalize(chunk)) + [None] * (self.horizon - len(chunk))

    def _obs(self):
        """HJ observation of the newest frame (= dino_wm.hj_obs) and its margin l, sharing the pooled feature."""
        from franka_skittles.dino_wm import hj_obs_and_margin
        o, l = hj_obs_and_margin(self.wm, self.tok[:, -1], self.prop[:, -1], self.prop[:, -2])
        return o[0].cpu().numpy().astype(np.float32), float(l[0])

    def reset(self, initial_state=None, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        g = self._group(self.refs[np.random.randint(len(self.refs))])
        L = g["observations"].shape[0]
        t = np.random.randint(2, L)
        front, wrist = g["observations"][t - 2:t + 1], g["wrist_observations"][t - 2:t + 1]
        states = g["states"][t - 2:t + 1].astype(np.float32)
        acts = self.normalizer.normalize(g["actions"][t - 2:t])  # actions taken at frames t-2, t-1
        with torch.no_grad():
            fk, wk = self.enc.h5_keys  # the world model's frames (may be a native higher-res render); DP: 128 px
            self.tok = self.enc(g[fk][t - 2:t + 1], g[wk][t - 2:t + 1])[None]                                       # (1,3,N_TOK,384)
            self.prop = self.wm.norm_prop(torch.as_tensor(states, device=self.device))[None]
        self.act = torch.as_tensor(acts, device=self.device, dtype=torch.float32)[None]  # (1,2,7)
        u = np.random.rand()
        if self.dp is not None and u < self.dp_prob:
            shift = None
            if np.random.rand() < self.dp_shift_prob:
                od = self._open_dir(g["privileged_states"][t, 3:7])
                shift = od * np.random.choice([-1, 1]) * np.random.uniform(0.3, 1.0) + np.array([0, 0, np.random.uniform(-0.6, 0.6)])
            self.action_buffer = self._dp_actions(front[-1], wrist[-1], states[-1], shift)
        elif u < self.dp_prob + self.data_act_prob and t < L - 1:
            rec = np.clip(g["actions"][t:t + self.horizon], -1, 1).astype(np.float32)
            rec[:, 6] = np.where(rec[:, 6] > 0, 1.0, -1.0)
            self.action_buffer = list(self.normalizer.normalize(rec)) + [None] * (self.horizon - len(rec))
        else:
            self.action_buffer = [None] * self.horizon
        return self._obs()[0], {"is_first": True, "is_terminal": False}

    def step(self, action):
        ac = self.action_buffer.pop(0)
        action = np.asarray(action if ac is None else ac, np.float32).reshape(-1)
        if self.binarize_gripper:
            action = action.copy(); action[6] = 1.0 if action[6] > 0 else -1.0
        a = torch.as_tensor(action, device=self.device)[None, None]
        H = self.wm.hist
        acts = torch.cat([self.act, a], 1)[:, -H:]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t, p = self.wm.step(self.tok[:, -H:], self.prop[:, -H:], acts)
        self.tok = torch.cat([self.tok, t[:, None].to(self.tok.dtype)], 1)[:, -H:]
        self.prop = torch.cat([self.prop, p[:, None].float()], 1)[:, -H:]
        self.act = acts[:, -(H - 1):]
        obs, l = self._obs()
        rew = float(np.tanh(l / self.scale))
        truncated = len(self.action_buffer) == 0
        return obs, rew, False, truncated, {"is_first": False, "is_terminal": False, "action": action}
