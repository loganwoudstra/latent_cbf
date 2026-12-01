"""
Latent safety filters for the Franka Skittles diffusion policy (paper Sec. 5, Appendix 9.6-9.7).

The filter keeps a Dreamer posterior latent z_t up to date from the same observations the nominal policy sees,
then filters every executed nominal action a_nom:

  none  a* = a_nom
  log   a* = a_nom, but Q(z, a_nom) and V(z) are computed and recorded (to see what the filter would have seen)
  lr    least restrictive: a* = pi_safe(z) if Q(z, a_nom) < eps else a_nom
  cbf   LatentCBF (Eq. 10-11): sample ~7.6k actions around a_nom and pi_safe (Table 10), keep those with
        Q(z, a) - eps >= alpha (V(z) - eps), V(z) = Q(z, pi_safe(z)), and execute the one closest to a_nom.
        If none qualifies, execute pi_safe(z).

Q, V and pi_safe are the HJ-DDPG critic and actor trained by scripts/wm_ddpg.py --task franka. Everything happens in
world-model action units (dreamer_data.ActionNormalizer), including the distance to a_nom. Like the paper, the
filter is model-free: it never rolls the world model forward, it only scores (z, a) pairs with the critic.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from gymnasium import spaces

from configs import DreamerConfig
from franka_skittles.dreamer_data import GRIPPER_DIM, ActionNormalizer
from franka_skittles.world_model import build_wm, load_wm

ARM = list(range(6))  # x, y, z, wx, wy, wz
POS, ROT = [0, 1, 2], [3, 4, 5]


def load_hj_policy(path, feat_dim: int, act_dim: int, device: str):
    """DDPG actor/critic exactly as constructed in wm_ddpg.py, with weights from policy.pth."""
    from PyHJ.exploration import GaussianNoise
    from PyHJ.policy import avoid_DDPGPolicy_annealing as DDPGPolicy
    from PyHJ.utils.net.common import Net
    from PyHJ.utils.net.continuous import Actor, Critic

    c = DreamerConfig()
    critic = Critic(Net((feat_dim,), (act_dim,), hidden_sizes=c.critic_net, activation=torch.nn.ReLU, concat=True,
                        device=device), device=device).to(device)
    actor = Actor(Net((feat_dim,), hidden_sizes=c.control_net, activation=torch.nn.ReLU, device=device),
                  (act_dim,), max_action=1, device=device).to(device)
    policy = DDPGPolicy(critic, torch.optim.AdamW(critic.parameters()), tau=c.tau, gamma=c.gamma_pyhj,
                        exploration_noise=GaussianNoise(sigma=c.exploration_noise), reward_normalization=False,
                        estimation_step=c.n_step, action_space=spaces.Box(-1, 1, (act_dim,), np.float32),
                        actor=actor, actor_optim=torch.optim.AdamW(actor.parameters()), actor_gradient_steps=1)
    policy.load_state_dict(torch.load(path, map_location=device))
    policy.eval()
    return policy


def _interp(n, frm, to, static, dims):
    """n samples: `static` everywhere except `dims`, which go linearly from frm[dims] to to[dims]."""
    out = np.repeat(static[None], n, 0)
    w = np.linspace(0, 1, n)[:, None]
    out[:, dims] = (1 - w) * frm[dims] + w * to[dims]
    return out


def sample_actions(a_nom, a_safe, a_zero, n: int = 400) -> np.ndarray:
    """Table 10 of the paper (19 interpolation lines x n samples), plus a_nom and a_safe themselves.
    All inputs are in world-model units; a_zero is the no-motion action, and +-1 is mean +- std."""
    lo, hi = -np.ones_like(a_nom), np.ones_like(a_nom)
    lines = [
        (a_nom, a_safe, a_nom, ARM), (a_nom, a_safe, a_nom, POS), (a_nom, a_safe, a_nom, ROT),
        *[(a_nom, a_safe, a_nom, [d]) for d in POS],
        (a_nom, a_zero, a_nom, ARM), *[(a_nom, a_zero, a_nom, [d]) for d in POS],
        *[(a_safe, a_nom, a_safe, [d]) for d in POS],
        *[(a_safe, a_zero, a_safe, [d]) for d in POS],
        *[(lo, hi, a_nom, [d]) for d in POS],
    ]
    return np.concatenate([a_nom[None], a_safe[None]] + [_interp(n, *l) for l in lines]).astype(np.float32)


@dataclass
class FilterStats:
    q_nom: float = np.nan
    v: float = np.nan
    intervened: bool = False
    fallback: bool = False  # cbf: no sample satisfied the constraint
    n_valid: int = -1
    override: float = 0.0  # ||a* - a_nom|| in world-model units
    a_nom_env: Optional[np.ndarray] = None
    a_safe_env: Optional[np.ndarray] = None  # pi_safe(z) in env units (for analysing where the filter pushes)


def binarize_gripper(a: np.ndarray) -> np.ndarray:
    """Round the gripper dim to the +-1 the env actually executes (world-model units keep the gripper at +-1)."""
    a = np.array(a, np.float32, copy=True)
    a[..., GRIPPER_DIM] = np.where(a[..., GRIPPER_DIM] > 0, 1.0, -1.0)
    return a


class LatentSafetyFilter:
    # True: score a_nom, pi_safe and every CBF candidate with the gripper rounded to +-1, i.e. the action that is
    # executed. False (original behaviour): candidates keep pi_safe's continuous gripper value, which the critic
    # scores but the env rounds (e.g. -0.3 is scored as a slight opening and executed as fully open).
    binarize_gripper = False

    def __init__(self, rssm_ckpt, hj_policy, mode: str = "cbf", alpha: float = 0.85, eps: float = 0.05,
                 n_interp: int = 400, image_size: int = 128, device: str = "cuda:0"):
        assert mode in ("none", "log", "lr", "cbf"), mode
        self.mode, self.alpha, self.eps, self.n_interp, self.device = mode, alpha, eps, n_interp, device
        rssm_ckpt = Path(rssm_ckpt)
        self.normalizer = ActionNormalizer.load(rssm_ckpt.parent / "action_norm.json")
        act_dim = len(self.normalizer.mean)
        shapes = dict(image=np.zeros((1, image_size, image_size, 3), np.uint8),
                      wrist_image=np.zeros((1, image_size, image_size, 3), np.uint8),
                      obs_state=np.zeros((1, 8), np.float32), action=np.zeros((1, act_dim), np.float32))
        self.wm, cfg = build_wm(shapes, device)
        load_wm(self.wm, rssm_ckpt)
        feat_dim = cfg.dyn_stoch * (cfg.dyn_discrete or 1) + cfg.dyn_deter
        self.policy = load_hj_policy(hj_policy, feat_dim, act_dim, device) if mode != "none" else None
        self.a_zero = self.normalizer.normalize(np.zeros(act_dim, np.float32))
        self.reset()

    def reset(self):
        self._state, self._prev_action = None, None
        self.feat, self.last = None, FilterStats()

    @torch.no_grad()
    def observe(self, obs: Dict):
        """Update the posterior latent with o_t (call once per env step, before filter())."""
        data = {"image": obs["image"][None, None], "wrist_image": obs["wrist_image"][None, None],
                "obs_state": np.asarray(obs["state"], np.float32)[None, None],
                "is_first": np.array([[self._state is None]]), "is_terminal": np.zeros((1, 1), bool)}
        data = self.wm.preprocess(data)
        embed = self.wm.encoder(data)[:, 0]
        prev_a = None if self._prev_action is None else torch.as_tensor(self._prev_action, device=self.device)[None]
        self._state, _ = self.wm.dynamics.obs_step(self._state, prev_a, embed, data["is_first"][:, 0], sample=False)
        self.feat = self.wm.dynamics.get_feat(self._state)  # (1, feat)

    @torch.no_grad()
    def _q(self, actions: np.ndarray) -> np.ndarray:
        feat = self.feat.expand(len(actions), -1)
        return self.policy.critic_old(feat, torch.as_tensor(actions, device=self.device)).squeeze(-1).cpu().numpy()

    @torch.no_grad()
    def _pi_safe(self) -> np.ndarray:
        return self.policy.actor_old(self.feat)[0][0].cpu().numpy().astype(np.float32)

    def value(self) -> float:
        return float(self._q(self._pi_safe()[None])[0])

    def margin(self, head: str = "margin_gp") -> float:
        with torch.no_grad():
            return float(self.wm.heads[head](self.feat).squeeze())

    def filter(self, a_nom_env: np.ndarray) -> np.ndarray:
        """Filter one nominal env action; returns the env action to execute. Call observe() first."""
        a_nom = self.normalizer.normalize(a_nom_env)
        st = FilterStats()
        st.a_nom_env = np.asarray(a_nom_env, np.float32)
        if self.mode == "none":
            a = a_nom
        else:
            a_safe = self._pi_safe()
            st.a_safe_env = np.clip(self.normalizer.denormalize(a_safe), -1, 1).astype(np.float32)
            if self.binarize_gripper:
                a_nom, a_safe = binarize_gripper(a_nom), binarize_gripper(a_safe)
            q = self._q(np.stack([a_nom, a_safe]))
            st.q_nom, st.v = float(q[0]), float(q[1])
            if self.mode == "log":
                a = a_nom
            elif self.mode == "lr":
                st.intervened = st.q_nom < self.eps
                a = a_safe if st.intervened else a_nom
            else:
                if st.q_nom - self.eps >= self.alpha * (st.v - self.eps):
                    a = a_nom  # nominal already satisfies the constraint: skip sampling
                    st.n_valid = -1
                else:
                    samples = sample_actions(a_nom, a_safe, self.a_zero, self.n_interp)
                    if self.binarize_gripper:
                        samples = binarize_gripper(samples)
                    ok = self._q(samples) - self.eps >= self.alpha * (st.v - self.eps)
                    st.n_valid = int(ok.sum())
                    if st.n_valid:
                        valid = samples[ok]
                        a = valid[np.argmin(np.linalg.norm(valid - a_nom, axis=1))]
                    else:
                        a, st.fallback = a_safe, True
                    st.intervened = True
        st.override = float(np.linalg.norm(a - a_nom))
        self.last = st
        if not st.intervened:
            # pass the nominal action through exactly (a normalise/denormalise round trip changes the last bits,
            # which is enough for the sim to diverge from the unfiltered run with the same seed)
            self._prev_action = a_nom
            return np.asarray(a_nom_env, np.float32)
        a_env = np.clip(self.normalizer.denormalize(a), -1, 1)
        a_env[GRIPPER_DIM] = 1.0 if a_env[GRIPPER_DIM] > 0 else -1.0
        # the world model is conditioned on the action actually executed
        self._prev_action = self.normalizer.normalize(a_env)
        return a_env.astype(np.float32)


class DinoSafetyFilter(LatentSafetyFilter):
    """Same filters (none / log / lr / cbf) on the DINO-WM latent: z_t = dino_wm.hj_obs of the current frame's DINOv2
    tokens and the proprio at t and t-1. Like the Dreamer filter it never rolls the world model forward."""

    def __init__(self, dino_wm_dir, hj_policy, mode: str = "cbf", alpha: float = 0.85, eps: float = 0.05,
                 n_interp: int = 400, device: str = "cuda:0"):
        from franka_skittles.dino_wm import hj_obs_dim, load_dino_wm, make_encoder
        assert mode in ("none", "log", "lr", "cbf"), mode
        self.mode, self.alpha, self.eps, self.n_interp, self.device = mode, alpha, eps, n_interp, device
        self.normalizer = ActionNormalizer.load(Path(dino_wm_dir) / "action_norm.json")
        act_dim = len(self.normalizer.mean)
        self.wm, self.scale = load_dino_wm(dino_wm_dir, device)
        self.enc = make_encoder(self.wm, device)
        self.policy = load_hj_policy(hj_policy, hj_obs_dim(self.wm), act_dim, device) if mode != "none" else None
        self.a_zero = self.normalizer.normalize(np.zeros(act_dim, np.float32))
        self.reset()

    def reset(self):
        super().reset()
        self._prev_prop, self._tok, self._prop = None, None, None

    @torch.no_grad()
    def observe(self, obs: Dict):
        from franka_skittles.dino_wm import hj_obs
        fk, wk = self.enc.obs_keys
        self._tok = self.enc(obs[fk][None], obs[wk][None])
        self._prop = self.wm.norm_prop(torch.as_tensor(np.asarray(obs["state"], np.float32), device=self.device))[None]
        prev = self._prop if self._prev_prop is None else self._prev_prop
        self.feat = hj_obs(self.wm, self._tok, self._prop, prev)
        self._prev_prop = self._prop

    def margin(self, head: str = None) -> float:
        with torch.no_grad():
            return float(self.wm.margin(self._tok, self._prop))


class FilteredPolicy:
    """Wraps FrankaDiffusionPolicy (or anything with act/reset) so eval scripts can use it unchanged."""

    def __init__(self, policy, safety_filter: LatentSafetyFilter):
        self.policy, self.filter = policy, safety_filter
        self.checkpoint, self.exec_horizon = policy.checkpoint, policy.exec_horizon
        self.stats = []

    @property
    def n_queries(self):
        return self.policy.n_queries

    def reset(self):
        self.policy.reset()
        self.filter.reset()
        self.stats = []

    def act(self, obs) -> np.ndarray:
        a_nom = self.policy.act(obs)
        # the filter must not consume the global torch RNG, which the nominal policy's diffusion sampling uses:
        # otherwise the same seed gives different nominal noise with and without the filter
        devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            self.filter.observe(obs)
            a = self.filter.filter(a_nom)
        self.stats.append(self.filter.last)
        return a
