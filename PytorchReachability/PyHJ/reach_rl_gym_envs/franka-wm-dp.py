"""
Franka Skittles counterpart of dubins-wm-dp.py: an "environment" that rolls out the Dreamer world model in latent
space for HJ/DDPG training of the latent safety value.

reset(): sample a short window of real offline data, encode it with the RSSM posterior and start from its last
latent. With probability 0.5 the episode replays the first `horizon` actions of a diffusion-policy chunk predicted
from that window's last observation (so the critic learns Q under the nominal policy's actions, which are the ones
the filter will score); otherwise the actor's actions are executed.

All actions here are in world-model units (dreamer_data.ActionNormalizer: z-scored arm deltas, +-1 gripper).
Diffusion-policy actions are converted to them and may lie outside [-1, 1]; they are stored unclipped through
info["action"], which BehaviorCollector writes to the replay buffer in place of the actor action.
"""

from typing import Optional

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces


class Franka_WM_DP_Env(gym.Env):
    def __init__(self, params):
        if len(params) == 1:
            config = params[0]
        else:
            wm, past_data, config, dp, normalizer = params
            self.set_wm(wm, past_data, config, dp, normalizer)
        self.render_mode = None
        feat = config.dyn_stoch * (config.dyn_discrete or 1) + config.dyn_deter
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(feat,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1, high=1, shape=(config.num_actions,), dtype=np.float32)
        self.horizon = config.imag_episode_len
        self.dp_prob = config.dp_prob
        self.no_gp = config.no_gp
        self.margin_scale = float(getattr(config, "margin_scale", 1.0) or 1.0)  # reward tanh(l / scale); paper: 1

    def set_wm(self, wm, past_data, config, dp, normalizer):
        self.device = config.device
        self.wm = wm.to(self.device)
        self.data = past_data
        self.dp = dp
        self.normalizer = normalizer

    def _dp_actions(self, window):
        """First `horizon` actions of the nominal chunk at the window's last frame, in world-model units."""
        obs = {"image": window["image"][0, -1], "wrist_image": window["wrist_image"][0, -1],
               "state": window["obs_state"][0, -1]}
        self.dp.reset()
        chunk = self.dp.predict_chunk(obs)[:self.horizon]
        chunk = np.clip(chunk, -1, 1)  # as executed by FrankaDiffusionPolicy.act / the env
        chunk[:, 6] = np.where(chunk[:, 6] > 0, 1.0, -1.0)
        # horizons longer than the chunk (ac_chunk = 16): the actor takes over for the remaining steps
        return list(self.normalizer.normalize(chunk)) + [None] * (self.horizon - len(chunk))

    def reset(self, initial_state=None, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        window = next(self.data)
        if self.dp is not None and np.random.rand() < self.dp_prob:
            self.action_buffer = self._dp_actions(window)
        else:
            self.action_buffer = [None] * self.horizon
        with torch.no_grad():
            data = self.wm.preprocess(window)
            self.latent, _ = self.wm.dynamics.observe(self.wm.encoder(data), data["action"], data["is_first"])
        self.latent = {k: v[:, [-1]] for k, v in self.latent.items()}
        self.feat = self.wm.dynamics.get_feat(self.latent).detach().cpu().numpy()
        return np.copy(self.feat), {"is_first": True, "is_terminal": False}

    def step(self, action):
        ac = self.action_buffer.pop(0)
        action = np.asarray(action if ac is None else ac, np.float32).reshape(-1)
        init = {k: v[:, -1] for k, v in self.latent.items()}
        with torch.no_grad():
            self.latent = self.wm.dynamics.imagine_with_action(
                torch.as_tensor(action, device=self.device)[None, None], init)
        rew = self.safety_margin(self.latent)
        self.feat = self.wm.dynamics.get_feat(self.latent).detach().cpu().numpy()
        truncated = len(self.action_buffer) == 0
        info = {"is_first": False, "is_terminal": False, "action": action}
        return np.copy(self.feat), rew, False, truncated, info

    def safety_margin(self, state):
        """tanh(l(z)), negative if unsafe (paper: l = tanh(margin) to keep it bounded)."""
        with torch.no_grad():
            feat = self.wm.dynamics.get_feat(state)
            head = self.wm.heads["margin_nogp" if self.no_gp else "margin_gp"]
            return np.array(torch.tanh(head(feat) / self.margin_scale).cpu().numpy()).squeeze()
