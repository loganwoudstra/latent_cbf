"""Sequence (k-step) safety filter on the DINO-WM latent.

Instead of scoring single actions with the HJ critic Q(z, a), every `replan` env steps the filter imagines a small set
of candidate k-step action sequences through the world model and scores each with the k-step discounted avoid backup
(the one-step HJ backup of Fisac et al. 2019 applied k times along the sequence):

    G_k = terminal(z_k)                                   A: margin l~(z_k)     B: learned state value V(o_k)
    G_j = (1 - gamma) l~(z_j) + gamma min(l~(z_j), G_{j+1}),   j = k-1 .. 0,    l~ = tanh(l / scale)

S(sigma) = G_0. The best score S* = max_sigma S(sigma) plays the role of V(z) in the paper's CBF condition, and a
candidate is admissible if  S(sigma) - eps >= alpha (S* - eps).  The admissible candidate closest to the nominal
(over the steps to be executed) is executed until the next decision; if the nominal is admissible it is executed
unchanged. Candidates (env units, gripper +-1): the nominal chunk; the nominal with a constant +-0.5 / +-1 offset
along world x or y (steering along the bag); hold (no motion, nominal gripper); the nominal motion with the gripper
kept open (delay the grasp).

The nominal chunk is queried from the diffusion policy at the same env steps as without a filter (every
exec_horizon steps), so filtered and unfiltered runs share their diffusion noise and match while the filter does not
intervene. Deviation from the paper (per-action CBF on Q): recorded in logs/paper_deviations.md.
"""
from collections import deque
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from franka_skittles.dreamer_data import ActionNormalizer
from franka_skittles.safety_filter import FilterStats

GRIP = 6


class _MLP(nn.Module):  # same layout as scripts/franka_v_train.py (VNet)
    def __init__(self, i, o, h=512, n=3):
        super().__init__()
        L = [nn.LayerNorm(i)]; d = i
        for _ in range(n): L += [nn.Linear(d, h), nn.ReLU()]; d = h
        L.append(nn.Linear(d, o)); self.net = nn.Sequential(*L)

    def forward(self, x):
        return self.net(x.float())


class _VNet(_MLP):
    def __init__(self, D):
        super().__init__(D, 1)

    def forward(self, o):
        return super().forward(o).squeeze(-1)


class SequenceSafetyFilter:
    def __init__(self, dino_wm_dir, value_ckpt=None, k: int = 24, replan: int = 4, alpha: float = 0.85,
                 eps: float = 0.05, gamma: float = 0.995, shifts=(0.5, 1.0), cands: str = "data", steer_steps=(4, 8),
                 fallback: str = "sticky", sticky_tol: float = 0.02, mode: str = "cbf", release: bool = True,
                 lower: bool = False, q_ckpt=None, cont: str = "none", backups=("hold", "release", "pi", "nominal"), hj_policy=None,
                 device: str = "cuda:0"):
        from franka_skittles.dino_wm import hj_obs_and_margin, hj_obs_dim, load_dino_wm, make_encoder
        self._obs_fn = hj_obs_and_margin
        self.mode, self.release = mode, release
        self.cands, self.steer_steps, self.fallback, self.sticky_tol = cands, tuple(steer_steps), fallback, sticky_tol
        self.k, self.replan, self.alpha, self.eps, self.gamma, self.shifts, self.device = k, replan, alpha, eps, gamma, shifts, device
        self.normalizer = ActionNormalizer.load(Path(dino_wm_dir) / "action_norm.json")
        self.a_mean = torch.as_tensor(self.normalizer.mean, device=device)
        self.a_std = torch.as_tensor(self.normalizer.std, device=device)
        self.wm, scale = load_dino_wm(dino_wm_dir, device); self.wm.eval(); self.scale = scale or 1.0
        self.enc = make_encoder(self.wm, device)
        self.V = None
        if value_ckpt and str(value_ckpt).endswith("policy.pth"):
            # Baseline terminal: the paper's state value induced by the HJ critic, Q(o, pi_safe(o)) (binarised gripper).
            from franka_skittles.safety_filter import load_hj_policy
            pol = load_hj_policy(str(value_ckpt), hj_obs_dim(self.wm), 7, device)
            def _qpi(o):
                a = pol.actor_old(o)[0]
                a = torch.cat([a[..., :6], torch.where(a[..., 6:7] > 0, 1.0, -1.0)], -1)
                return pol.critic_old(o, a).squeeze(-1)
            self.V = _qpi
        elif value_ckpt and "state_dict" in torch.load(value_ckpt, map_location="cpu"):
            # offline IQL V (logs/img_iql.py): PrivV layout (MLP + input standardisation) on the HJ observation
            from franka_skittles.oracle_filter import PrivV
            ck = torch.load(value_ckpt, map_location=device)
            self.V = PrivV(ck["D"]).to(device); self.V.load_state_dict(ck["state_dict"]); self.V.eval()
        elif value_ckpt:
            self.V = _VNet(hj_obs_dim(self.wm)).to(device)
            sd = torch.load(value_ckpt, map_location=device)["V"]
            self.V.load_state_dict(sd); self.V.eval()
        # Continuation. "none": each candidate is a fixed open-loop k-step sequence (commit to all of it).
        # "backup": only the first `replan` steps (what is executed before the next decision) vary between candidates;
        # steps replan..k-1 follow a backup continuation, and a candidate's score is the max over backups, i.e. a
        # k-step estimate of "take this prefix, then act safely" (backup-CBF / gatekeeper style). Backups: hold (no
        # motion, gripper as at the end of the prefix), release (no motion, gripper open), pi (HJ actor pi_safe in
        # closed loop on imagined states), nominal (the rest of the nominal chunk, padded with its last action).
        self.cont, self.backups = cont, tuple(backups)
        self.lower, self._lift_steps = lower, 0
        # q_ckpt: per-step filter with an offline IQL Q(o, a) (logs/img_iql.py): a candidate's score is Q(o_now, a_0)
        # on the current real observation, no world-model rollout (k and the terminal value are unused)
        self.Qnet = None
        if q_ckpt:
            from franka_skittles.oracle_filter import PrivV
            ck = torch.load(q_ckpt, map_location=device); D = ck["D"]
            q = PrivV(D).to(device)
            q.net[0] = torch.nn.Linear(D + 7, 256).to(device)  # Q net: [standardised o, raw action]
            q.load_state_dict(ck["state_dict"]); q.eval()
            self.Qnet = lambda o, a: q.net(torch.cat([(o - q.mu) / q.sd, a], 1)).squeeze(-1)  # _lift_steps: steps of full-speed descent to put the bag down
        self.pi = None
        if cont == "backup":
            if self.cands == "data": self.steer_steps = (replan,)  # longer steering differs only after the prefix
            if "pi" in self.backups:
                assert hj_policy, "backup 'pi' needs hj_policy"
                from franka_skittles.safety_filter import load_hj_policy
                self.pi = load_hj_policy(str(hj_policy), hj_obs_dim(self.wm), 7, device)
        self.n_decisions, self.decision_time = 0, 0.0  # over all episodes
        self.reset()

    # ------------------------------------------------------------------ state tracking
    def reset(self):
        H = self.wm.hist
        self._tok, self._prop = deque(maxlen=H), deque(maxlen=H)
        self._act = deque(maxlen=H - 1)
        self._plan, self._plan_i, self._is_nominal, self._prev_name = None, 0, True, None
        self._grip_now = -1.0
        self.last = FilterStats()

    @torch.no_grad()
    def observe(self, obs: Dict):
        fk, wk = self.enc.obs_keys
        tok = self.enc(obs[fk][None], obs[wk][None])[0].to(torch.bfloat16)
        prop = self.wm.norm_prop(torch.as_tensor(np.asarray(obs["state"], np.float32), device=self.device))
        if not self._tok:  # episode start: repeat the first frame, zero (normalised) previous actions
            for _ in range(self.wm.hist): self._tok.append(tok); self._prop.append(prop)
            z = torch.as_tensor(self.normalizer.normalize(np.zeros(7, np.float32)), device=self.device)
            for _ in range(self.wm.hist - 1): self._act.append(z)
        else:
            self._tok.append(tok); self._prop.append(prop)

    def _executed(self, a_env):
        self._grip_now = 1.0 if a_env[GRIP] > 0 else -1.0
        self._act.append(torch.as_tensor(self.normalizer.normalize(a_env), device=self.device, dtype=torch.float32))

    def margin(self) -> float:
        with torch.no_grad():
            return float(self._obs_fn(self.wm, self._tok[-1][None], self._prop[-1][None], self._prop[-2][None])[1])

    # ------------------------------------------------------------------ scoring
    def _candidates(self, nom, open_dir=None, grasped=False):
        """nom: (k, 7) env-unit nominal sequence -> (C, k, 7) env-unit candidates and their names.
        cands="data" (default): only actions like the WM's training data. Before the first grasp: the nominal with its
        component along the bag (horizontal, toward the open end = open_dir) replaced by c in {+-0.5, +-1} for the
        first n in {4, 8} steps, then the nominal (as the counterfactual branches in franka_cf256 were made). After the
        first grasp: nominal, hold (no motion, gripper closed), release (no motion, gripper open).
        cands="xy": the first version (constant world x / y offsets for all k steps, hold, gripper open)."""
        C, names = [nom], ["nominal"]
        if self.cands == "xy":
            for d, ax in ((0, "x"), (1, "y")):
                for s in self.shifts:
                    for sg in (1.0, -1.0):
                        c = nom.copy(); c[:, d] = np.clip(c[:, d] + sg * s, -1, 1); C.append(c); names.append(f"{ax}{sg * s:+g}")
            h = nom.copy(); h[:, :6] = 0; C.append(h); names.append("hold")
            o = nom.copy(); o[:, GRIP] = 1.0; C.append(o); names.append("grip_open")
        elif not grasped:
            od = np.asarray(open_dir, np.float32)
            for n in self.steer_steps:
                for c in (0.5, 1.0, -0.5, -1.0):
                    x = nom.copy()
                    x[:n, :3] += (c - x[:n, :3] @ od)[:, None] * od[None]
                    x[:n, :3] = np.clip(x[:n, :3], -1, 1); C.append(x); names.append(f"{'open' if c > 0 else 'closed'}{abs(c):g}_n{n}")
        else:
            h = np.zeros_like(nom); h[:, GRIP] = self._grip_now; C.append(h); names.append("hold")  # gripper as it is
            if self.release:
                r = np.zeros_like(nom); r[:, GRIP] = -1.0; C.append(r); names.append("release")
            if self.lower and self._lift_steps > 0:
                # set it down: move straight down (gripper closed) until the bag is back at table height, then open
                n = min(self._lift_steps, len(nom))
                d = np.zeros_like(nom); d[:n, 2] = -1.0; d[:n, GRIP] = 1.0; d[n:, GRIP] = -1.0
                C.append(d); names.append("lower_release")
        C = np.stack(C).astype(np.float32); C[..., GRIP] = np.where(C[..., GRIP] > 0, 1.0, -1.0)
        return C, names

    @torch.no_grad()
    def _pi_act(self, o):
        """pi_safe(o) as a normalised WM action: denormalise, clip to the env range, binarise the gripper, renormalise."""
        a = self.pi.actor_old(o.float())[0].float() * self.a_std + self.a_mean
        a = a.clamp(-1, 1); a = torch.cat([a[:, :GRIP], torch.where(a[:, GRIP:] > 0, 1.0, -1.0)], 1)
        return (a - self.a_mean) / self.a_std

    @torch.no_grad()
    def _score(self, cand_env, pi_from=None):
        if self.Qnet is not None:
            o, _ = self._obs_fn(self.wm, self._tok[-1][None], self._prop[-1][None], self._prop[-2][None])
            a0 = torch.as_tensor(cand_env[:, 0], device=self.device, dtype=torch.float32)
            return self.Qnet(o.float().expand(len(a0), -1), a0).float().cpu().numpy()  # [o, raw env action] (img_iql.py)
        Cn, k = cand_env.shape[0], cand_env.shape[1]
        a = (torch.as_tensor(cand_env, device=self.device) - self.a_mean) / self.a_std  # (C, k, 7) normalised
        tok = torch.stack(list(self._tok))[None].expand(Cn, -1, -1, -1).contiguous()
        prop = torch.stack(list(self._prop))[None].expand(Cn, -1, -1).contiguous()
        act = torch.stack(list(self._act))[None].expand(Cn, -1, -1).contiguous()
        H = self.wm.hist; Ls = []
        o, l0 = self._obs_fn(self.wm, tok[:, -1], prop[:, -1], prop[:, -2]); Ls.append(torch.tanh(l0.float() / self.scale))
        for j in range(k):
            aj = a[:, j:j + 1] if pi_from is None or j < pi_from else self._pi_act(o)[:, None]
            acts = torch.cat([act, aj], 1)[:, -H:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t, p = self.wm.step(tok[:, -H:], prop[:, -H:], acts)
            tok = torch.cat([tok, t[:, None].to(tok.dtype)], 1)[:, -H:]
            prop = torch.cat([prop, p[:, None].float()], 1)[:, -H:]; act = acts[:, -(H - 1):]
            o, l = self._obs_fn(self.wm, tok[:, -1], prop[:, -1], prop[:, -2]); Ls.append(torch.tanh(l.float() / self.scale))
        G = self.V(o.float()).float() if self.V is not None else Ls[-1]
        g = self.gamma
        for j in range(k - 1, -1, -1):
            G = (1 - g) * Ls[j] + g * torch.minimum(Ls[j], G)
        return G.cpu().numpy()

    # ------------------------------------------------------------------ decision
    def decide(self, nom_seq, open_dir=None, grasped=False):
        """nom_seq: remaining nominal actions (n >= 1, 7) in env units, from the current chunk. Returns the plan."""
        import time
        t0 = time.time()
        n = len(nom_seq)
        nom = nom_seq[:self.k] if n >= self.k else np.concatenate([nom_seq, np.repeat(nom_seq[-1:], self.k - n, 0)])
        C, names = self._candidates(np.asarray(nom, np.float32), open_dir, grasped)
        S = self._score(C) if self.cont == "none" else self._score_backup(C)
        s_star = float(S.max())
        # cbf: admissible if S - eps >= alpha (S* - eps). lr (least restrictive): admissible if S >= eps, so the
        # nominal runs unless its own k-step score predicts failure
        thr = self.eps + self.alpha * (s_star - self.eps) if self.mode == "cbf" else self.eps
        ok = S >= thr
        st = FilterStats(); st.q_nom, st.v = float(S[0]), s_star
        if ok[0]:
            i = 0
        elif ok.any():
            R = self.replan
            d = np.linalg.norm((C[:, :R] - C[0:1, :R]).reshape(len(C), -1), axis=1); d[~ok] = np.inf
            i = int(np.argmin(d)); st.intervened = True
        else:
            # no candidate passes. "best": the best-scoring candidate (switches between near-equal candidates from one
            # decision to the next). "sticky": keep the previous choice while it scores within sticky_tol of the best
            i = int(np.argmax(S)); st.intervened = st.fallback = True
            if self.fallback == "sticky" and self._prev_name in names:
                j = names.index(self._prev_name)
                if S[j] >= s_star - self.sticky_tol: i = j
            st.intervened = i != 0
        st.n_valid = int(ok.sum()); st.choice = names[i]
        self._plan, self._plan_i, self._is_nominal, self._prev_name = C[i], 0, (i == 0), names[i]
        self.n_decisions += 1; self.decision_time += time.time() - t0
        self._dec = st
        return st


def _score_backup_impl(self, C):
    """C: (Cn, k, 7) env-unit candidates; only C[:, :replan] is used. Returns max over backups of the k-step fold."""
    m, k, Cn = self.replan, self.k, C.shape[0]
    pre = C[:, :m]; seqs = []
    for b in self.backups:
        if b == "pi": continue
        tail = np.repeat(pre[:, -1:], k - m, 1).copy()
        if b == "hold": tail[..., :GRIP] = 0
        elif b == "release": tail[..., :GRIP] = 0; tail[..., GRIP] = -1.0
        elif b == "nominal": tail = np.repeat(C[0:1, m:], Cn, 0)
        seqs.append(np.concatenate([pre, tail], 1))
    S = []
    if seqs:
        S.append(self._score(np.concatenate(seqs, 0)).reshape(len(seqs), Cn))
    if "pi" in self.backups:
        S.append(self._score(C, pi_from=m)[None])
    return np.concatenate(S, 0).max(0)


SequenceSafetyFilter._score_backup = _score_backup_impl


class SeqFilteredPolicy:
    """Wraps FrankaDiffusionPolicy: queries its chunk at the same steps as unfiltered (every exec_horizon), and lets
    the sequence filter re-decide every `replan` steps on the remaining nominal actions of that chunk."""

    def __init__(self, policy, sf: SequenceSafetyFilter):
        self.policy, self.filter = policy, sf
        self.checkpoint, self.exec_horizon = policy.checkpoint, policy.exec_horizon
        self.stats = []

    @property
    def n_queries(self):
        return self.policy.n_queries

    def reset(self):
        self.policy.reset(); self.filter.reset(); self.stats = []
        self._chunk, self._ci, self._t, self._grasped = None, 0, 0, False

    def act(self, obs) -> np.ndarray:
        p = self.policy
        if self._chunk is None or self._ci >= p.exec_horizon:
            self._chunk = np.clip(p.predict_chunk(obs), -1, 1).astype(np.float32); self._ci = 0; p.n_queries += 1
        elif p.img_chunk > 1:
            p._prep_images(obs)
        a_nom = self._chunk[self._ci].copy(); a_nom[GRIP] = 1.0 if a_nom[GRIP] > 0 else -1.0
        devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            self.filter.observe(obs)
            f = self.filter
            if self._t % f.replan == 0:
                env = getattr(p, "env", None); od = None
                if env is not None and f.lower:  # bag height above its start (simulator state; candidate generation only)
                    if self._t == 0: self._table_z = float(env.data.xpos[env.bag_body][2])
                    h = float(env.data.xpos[env.bag_body][2]) - self._table_z
                    f._lift_steps = int(np.ceil(h / env.max_pos_step)) if h > 0.01 else 0
                if env is not None:  # bag long axis toward the open end (simulator state; candidate generation only)
                    R = env.data.xmat[env.bag_body].reshape(3, 3); od = -R[:, 1].copy(); od[2] = 0
                    od = od / (np.linalg.norm(od) + 1e-9)
                f.decide(self._chunk[self._ci:], od, self._grasped)
            st = FilterStats(); d = f._dec
            st.q_nom, st.v, st.n_valid, st.fallback = d.q_nom, d.v, d.n_valid, d.fallback
            st.a_nom_env = a_nom
            if f._is_nominal:
                a = a_nom
            else:
                a = f._plan[min(f._plan_i, len(f._plan) - 1)].copy(); st.intervened = True
            f._plan_i += 1
            st.override = float(np.linalg.norm(a - a_nom)); st.a_safe_env = a
            f._executed(a)
            self._grasped = self._grasped or a[GRIP] > 0
        self._ci += 1; self._t += 1
        self.stats.append(st); f.last = st
        return a.astype(np.float32)
