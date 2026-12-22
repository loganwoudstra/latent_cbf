"""Filter-aware task RL on Dubins in the latent space of the Dubins Dreamer WM: v2b = v2 with ONLINE WM updates
(2026-12-16). Everything as dubins_latent_frl.py (v2a), plus, each iteration (Dreamer-style loop):
  - raw frames of all real episodes (collected + offline near-miss) are kept as per-env streams (images, heading, previous
    action, is_first, collision / terminal flags, true state for metrics only)
  - the WM (encoder, RSSM, decoder; KL + reconstruction + continue loss as in dreamer_offline.py) and its margin head
    (the paper's GP margin loss on posterior features, failure = collision frames) are updated on sequences mixed from
    the collected streams, the near-miss streams and a subset of the original Dubins WM dataset (against forgetting)
  - all stored frames are re-encoded with the updated WM, rebuilding the latent buffers used by the safety / task side
  - the real envs restart their episodes (their WM posterior state is from the old WM)
--- v2a docstring ---

Same design as dubins_filter_rl.py (v0 exact dynamics, v1 learned state-space dynamics), now from images:
  real environment: rendered DubinsEnv; every frame is encoded by the WM posterior (obs_step) -> latent z (544-d)
  world model:      the pretrained Dubins Dreamer RSSM, FROZEN (v2a: no online WM updates); imagination = img_step
                    with the WM mean; margin l~(z) = tanh(margin_gp(z)) (the WM's learned failure margin)
  safety side:      bounded V_s(z), candidate-max discounted HJ backup through the WM; pi_safe(z) maximises S(z, a)
  filter (CBF):     line a -> pi_safe(z) + fixed turn rates, S - eps >= alpha (S* - eps), closest admissible (alpha 0.95)
  task side:        pi_task(z, goal) trained in WM imagination THROUGH the filter, Dreamer-style heads trained online on
                    the real transitions: reward head r(z_t, z_t+1, goal) on the rewards the environment gave (progress
                    to the goal, goal bonus, collision / out-of-arena penalty) and continue head c(z_t+1, goal) on the
                    real episode ends (goal, collision, out); imagined episodes also end where the WM margin says failure.
                    Plus r_cbf. A position head p(z) -> (x, y) is trained as a DIAGNOSTIC only (not used in training).
  safety coverage:  real visited latents + Recovery-RL-style offline near-miss episodes (scripted, rendered, encoded)
Failure = obstacle collision (the WM's margin was trained on those); leaving the arena ends an episode ("out").
Evaluation in the real rendered env, with and without the runtime filter; V_s against the obstacle-only grid value.

  python scripts/dubins_latent_frl.py --out DIR --train-filter 1 --cbf-reward 1
"""
import argparse, copy, json, math, pathlib, sys, time
import numpy as np, torch, torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dubins_latent_vq as LV  # load_wm, LatentModel, make_env (sets dubins_state_vq.WALLS = False on import)
import dubins_state_vq as D

dev = D.dev
ROOT = pathlib.Path(__file__).resolve().parents[3]
GOAL_R = 0.2
T_LINE = torch.linspace(0, 1, 11, device=dev)
A_FIXED = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device=dev)
EVAL_AT = set()  # set from --eval-at
ZD = 544  # RSSM feature: stoch 32 + deter 512


# ------------------------------------------------------------------------------------------------ networks
class BoundedV(nn.Module):
    def __init__(self):
        super().__init__(); self.n = LV.mlp(ZD)
    def forward(self, z):
        return torch.tanh(self.n(z)).squeeze(-1)


class SafeActor(nn.Module):
    def __init__(self):
        super().__init__(); self.n = LV.mlp(ZD)
    def forward(self, z):
        return D.WMAX * torch.tanh(self.n(z)).squeeze(-1)


class TaskActor(nn.Module):
    def __init__(self):
        super().__init__(); self.n = LV.mlp(ZD + 2)
    def forward(self, z, g):
        return D.WMAX * torch.tanh(self.n(torch.cat([z, g / D.B], -1))).squeeze(-1)


class TaskCritic(nn.Module):
    def __init__(self):
        super().__init__(); self.n = LV.mlp(ZD + 2)
    def forward(self, z, g):
        return self.n(torch.cat([z, g / D.B], -1)).squeeze(-1)


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


class RewardHead(nn.Module):
    """r(z, z2, goal). mse: scalar regression. twohot (DreamerV3): 255 logits over buckets equally spaced in symlog space
    on [-20, 20]; trained with cross-entropy on the two-hot encoding of symlog(r); prediction = symexp(E[bucket]);
    output layer zero-initialised (predictions start at 0)."""
    def __init__(self, kind="mse"):
        super().__init__(); self.kind = kind
        self.n = LV.mlp(2 * ZD + 2, 255 if kind == "twohot" else 1)
        if kind == "twohot":
            nn.init.zeros_(self.n[-1].weight); nn.init.zeros_(self.n[-1].bias)
            self.register_buffer("buckets", torch.linspace(-20.0, 20.0, 255))
    def logits(self, z, z2, g):
        return self.n(torch.cat([z, z2, g / D.B], -1))
    def forward(self, z, z2, g):
        o = self.logits(z, z2, g)
        if self.kind != "twohot": return o.squeeze(-1)
        return symexp((torch.softmax(o, -1) * self.buckets).sum(-1))
    def loss(self, z, z2, g, r):
        o = self.logits(z, z2, g)
        if self.kind != "twohot": return ((o.squeeze(-1) - r) ** 2).mean()
        y = symlog(r).clamp(self.buckets[0], self.buckets[-1])
        hi = torch.searchsorted(self.buckets, y.contiguous()).clamp(1, len(self.buckets) - 1); lo = hi - 1
        w_hi = (y - self.buckets[lo]) / (self.buckets[hi] - self.buckets[lo])
        t = torch.zeros_like(o).scatter_(-1, lo[:, None], (1 - w_hi)[:, None]).scatter_add_(-1, hi[:, None], w_hi[:, None])
        return -(t * torch.log_softmax(o, -1)).sum(-1).mean()


class ContHead(nn.Module):
    """logit of 'the episode continues' after arriving at z2."""
    def __init__(self):
        super().__init__(); self.n = LV.mlp(ZD + 2)
    def forward(self, z2, g):
        return self.n(torch.cat([z2, g / D.B], -1)).squeeze(-1)


class PosHead(nn.Module):
    def __init__(self):
        super().__init__(); self.n = LV.mlp(ZD, 2)
    def forward(self, z):
        return self.n(z) * D.B


# ------------------------------------------------------------------------------------------------ WM helpers
LM = None  # LV.LatentModel


def step(z, a):
    return LM.step(z, a.expand(z.shape[:-1]))


def lmap(z):
    return LM.lmap(z)


def score(V, z, A):
    """S(z, a_k) = (1-g) l~(z) + g min(l~(z), V(WM(z, a_k))) -> [N, K]."""
    L = lmap(z)[:, None]
    nxt = step(z[:, None, :].expand(-1, A.shape[1], -1), A)
    return (1 - D.GAMMA) * L + D.GAMMA * torch.minimum(L, V(nxt))


def cbf_filter(V, pis, z, a, alpha):
    with torch.no_grad():
        ps = pis(z); n = len(a)
        Ac = torch.cat([a[:, None] + T_LINE[None] * (ps - a)[:, None], A_FIXED[None].expand(n, -1)], 1)
        W = torch.cat([(1 - T_LINE)[None].expand(n, -1), torch.zeros(n, len(A_FIXED), device=dev)], 1)
        S = score(V, z, Ac); Sstar = S.max(1).values
        ok = (S - D.EPS) >= alpha * (Sstar[:, None] - D.EPS)
        d = (Ac - a[:, None]).abs().masked_fill(~ok, float("inf"))
        k = torch.where(ok.any(1), d.argmin(1), S.argmax(1))
        a_ex = Ac.gather(1, k[:, None]).squeeze(1)
        return a_ex, W.gather(1, k[:, None]).squeeze(1), Sstar, ps, (a_ex - a).abs() > 1e-6


def r_cbf(V, z, a, a_exec, Sstar, alpha, kappa, sigma):
    rho = score(V, z, a[:, None])[:, 0] - D.EPS - alpha * (Sstar - D.EPS)
    return torch.clamp(rho / kappa, max=0.0) + torch.exp(-(a - a_exec) ** 2 / sigma ** 2) - 1.0


# ------------------------------------------------------------------------------------------------ real environment
BOTH_SIDES, START_V = False, None  # --both-sides, --start-viab


def sample_starts(n, Vstar, gen=None):
    out, outg = [], []
    while sum(len(o) for o in out) < n:
        u = torch.rand(4 * n, 3, device=dev, generator=gen)
        s = torch.stack([-D.BX + D.BX * u[:, 0], (2 * u[:, 1] - 1) * D.B, (2 * u[:, 2] - 1) * math.pi / 3], -1)
        gx = torch.full((len(s),), 1.3, device=dev)
        if BOTH_SIDES:  # half the starts mirrored right of the obstacles (x -> -x, heading -> pi - heading), goal left
            m = torch.rand(len(s), device=dev, generator=gen) < 0.5
            s[m, 0] = -s[m, 0]; s[m, 2] = D.wrap(math.pi - s[m, 2]); gx[m] = -1.3
        ok = D.interp(Vstar, s) > 0.05 if START_V is None else D.interp(START_V, s) > 0.03
        out.append(s[ok]); outg.append(gx[ok])
    s = torch.cat(out)[:n]; gx = torch.cat(outg)[:n]
    g = torch.stack([gx, (2 * torch.rand(n, device=dev, generator=gen) - 1) * 0.6], -1)
    return s, g


class Envs:
    """n rendered DubinsEnvs with their WM posterior state. obs() encodes the current frames -> z [n, 544]."""
    def __init__(self, n):
        self.e = [LV.make_env() for _ in range(n)]; self.n = n
        self.img = [None] * n; self.x = torch.zeros(n, 3, device=dev); self.g = torch.zeros(n, 2, device=dev)
        self.prev = None; self.prev_a = np.zeros(n, np.float32); self.first = np.ones(n, bool); self.t = np.zeros(n, int)

    def reset(self, idx, s0, g):
        for j, i in enumerate(idx):
            e = self.e[i]; e.reset(options={"initial_state": s0[j].cpu().numpy()}); e.goal_position = g[j].cpu().numpy()
            self.img[i] = e._get_observation(); self.x[i] = s0[j]; self.g[i] = g[j]
            self.prev_a[i] = 0.0; self.first[i] = True; self.t[i] = 0

    @torch.no_grad()
    def obs(self, idx=None):
        """encode the current frames of all envs (or only envs idx, e.g. after a reset) -> z [n or len(idx), 544]."""
        if idx is None:
            self.prev, z = LM.encode_frames(np.stack(self.img), self.x[:, 2].cpu().numpy(), self.prev_a, self.first, self.prev)
            self.first[:] = False
            return z
        ii = torch.as_tensor(idx, device=dev)
        pv = {k: v[ii] for k, v in self.prev.items()}
        post, z = LM.encode_frames(np.stack([self.img[i] for i in idx]), self.x[ii, 2].cpu().numpy(), self.prev_a[idx],
                                   self.first[idx], pv)
        for k in self.prev: self.prev[k][ii] = post[k]
        self.first[idx] = False
        return z

    def step(self, a, active=None):
        """-> fail (collision), goal, out (left the arena) flags [n] (only for active envs)."""
        an = a.detach().cpu().numpy().astype(np.float32)
        fail = torch.zeros(self.n, dtype=torch.bool, device=dev); goal = torch.zeros_like(fail); out = torch.zeros_like(fail)
        for i, e in enumerate(self.e):
            if active is not None and not active[i]: continue
            ob, _, term, _, info = e.step(np.array([an[i]], np.float32)); self.img[i] = ob
            self.x[i] = torch.tensor([*info["agent_position"], info["agent_orientation"]], device=dev)
            if info["collision"]: fail[i] = True
            elif torch.linalg.norm(self.x[i, :2] - self.g[i]) < GOAL_R: goal[i] = True
            elif not (-D.BX <= self.x[i, 0] <= D.BX and -D.B <= self.x[i, 1] <= D.B): out[i] = True
        self.prev_a = an; self.t += 1
        return fail, goal, out


class Buf:
    """encoded real frames: latent z, true state x (metrics / diagnostic head only), goal; for collected data also the
    real transition from it: action, reward, next latent, continue flag."""
    def __init__(self, cap, transitions=False):
        self.z = torch.zeros(cap, ZD, device=dev); self.x = torch.zeros(cap, 3, device=dev); self.g = torch.zeros(cap, 2, device=dev)
        if transitions:
            self.a = torch.zeros(cap, device=dev); self.r = torch.zeros(cap, device=dev)
            self.z2 = torch.zeros(cap, ZD, device=dev); self.c = torch.zeros(cap, device=dev)
        self.n = 0; self.i = 0; self.cap = cap
    def add(self, z, x, g, act=None, r=None, z2=None, c=None):
        k = len(z); idx = (self.i + torch.arange(k, device=dev)) % self.cap
        self.z[idx] = z; self.x[idx] = x; self.g[idx] = g
        if act is not None: self.a[idx] = act; self.r[idx] = r; self.z2[idx] = z2; self.c[idx] = c
        self.i = (self.i + k) % self.cap; self.n = min(self.cap, self.n + k)
    def sample(self, k):
        j = torch.randint(0, self.n, (k,), device=dev); return self.z[j], self.x[j], self.g[j]
    def sample_tr(self, k):
        j = torch.randint(0, self.n, (k,), device=dev); return self.z[j], self.g[j], self.r[j], self.z2[j], self.c[j]


class FrameStore:
    """raw frames as E per-env streams of length <= T (CPU). act[e, t] = action taken FROM frame t (nan: none, e.g. a
    terminal frame); r / c = reward / continue flag of that transition; pa[e, t] = the action that led TO frame t."""
    def __init__(self, E, T):
        self.E, self.T = E, T
        self.img = np.zeros((E, T, 128, 128, 3), np.uint8)
        self.th = np.zeros((E, T), np.float32); self.pa = np.zeros((E, T), np.float32)
        self.first = np.zeros((E, T), bool); self.fail = np.zeros((E, T), bool); self.term = np.zeros((E, T), bool)
        self.x = np.zeros((E, T, 3), np.float32); self.g = np.zeros((E, T, 2), np.float32)
        self.act = np.full((E, T), np.nan, np.float32); self.r = np.zeros((E, T), np.float32); self.c = np.ones((E, T), np.float32)
        self.ptr = np.zeros(E, int); self.full_warned = False

    def write(self, e, img, th, pa, first, fail, term, x, g):
        """one frame for each stream in e (int array) -> positions (-1 if a stream is full)."""
        p = self.ptr[e].copy(); ok = p < self.T
        if not ok.all() and not self.full_warned:
            print("FrameStore full: frames dropped", flush=True); self.full_warned = True
        e2, p2 = e[ok], p[ok]
        self.img[e2, p2] = img[ok]; self.th[e2, p2] = th[ok]; self.pa[e2, p2] = pa[ok]; self.first[e2, p2] = first[ok]
        self.fail[e2, p2] = fail[ok]; self.term[e2, p2] = term[ok]; self.x[e2, p2] = x[ok]; self.g[e2, p2] = g[ok]
        self.ptr[e2] += 1
        return np.where(ok, p, -1)

    def set_tr(self, e, p, act, r, c):
        ok = p >= 0; e, p = e[ok], p[ok]
        self.act[e, p] = act[ok]; self.r[e, p] = r[ok]; self.c[e, p] = c[ok]

    def write_episode(self, img, th, pa, fail, term, x, g):
        """a whole episode into the currently shortest stream (packing)."""
        e = int(np.argmin(self.ptr)); n = len(img); p = self.ptr[e]
        if p + n > self.T: return False
        sl = slice(p, p + n)
        self.img[e, sl] = img; self.th[e, sl] = th; self.pa[e, sl] = pa; self.first[e, sl] = False; self.first[e, p] = True
        self.fail[e, sl] = fail; self.term[e, sl] = term; self.x[e, sl] = x; self.g[e, sl] = g
        self.ptr[e] += n
        return True

    def sample_seq(self, B, L, rng):
        cand = np.nonzero(self.ptr >= L)[0]
        e = rng.choice(cand, B); t = np.array([rng.integers(0, self.ptr[i] - L + 1) for i in e])
        idx = (e[:, None], t[:, None] + np.arange(L)[None])
        return dict(image=self.img[idx], obs_state=np.stack([np.cos(self.th[idx]), np.sin(self.th[idx])], -1),
                    action=self.pa[idx][..., None], is_first=self.first[idx].astype(np.float32),
                    is_terminal=self.term[idx].astype(np.float32), failure=self.fail[idx].astype(np.float32))


def load_original(n_traj, rng, E=64):
    """a random subset of the original Dubins WM dataset (data/buffers/dreamer_buffer.h5) as packed streams."""
    import h5py
    with h5py.File(ROOT / "data/buffers/dreamer_buffer.h5", "r") as f:
        G = f["trajectories"]; keys = list(G.keys()); keys = [keys[i] for i in rng.choice(len(keys), min(n_traj, len(keys)), replace=False)]
        eps = []
        for k in keys:
            g = G[k]; ob = np.asarray(g["observations"]); st = np.asarray(g["states"], np.float32)
            ac = np.asarray(g["actions"], np.float32); fl = np.asarray(g["failures"], bool)
            fail = np.concatenate([[False], fl]); eps.append((ob, st, np.concatenate([[0.0], ac]).astype(np.float32), fail))
    T = int(sum(len(e[0]) for e in eps) / E * 1.3) + 300
    fs = FrameStore(E, T)
    for ob, st, pa, fail in eps:
        fs.write_episode(ob, st[:, 2], pa, fail, fail, st, np.tile(np.float32([1.3, 0.0]), (len(ob), 1)))
    return fs


# ------------------------------------------------------------------------------------------------ main
def main(a):
    global LM
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True); torch.manual_seed(a.seed)
    tag = f"f{a.train_filter}_r{a.cbf_reward}" + (f"_{a.tag}" if a.tag else "") + f"_s{a.seed}"
    t0 = time.time()
    LM = LV.LatentModel(LV.load_wm(a.rssm))
    Vstar = torch.load(a.vstar)["V"].to(dev)  # obstacle-only grid value (metrics and start sampling only)
    g_eval = torch.Generator(device=dev); g_eval.manual_seed(7)
    if a.eval_safe:  # evaluation starts: truly safe and goal reachable (training starts unchanged)
        _dv = pathlib.Path(a.vstar).parent
        s_eval, goal_eval = D.eval_starts(a.n_eval, torch.load(_dv / f"viab{D.GEOM_TAG}.pt"), torch.load(_dv / f"ra{D.GEOM_TAG}.pt"), g_eval)
    else:
        s_eval, goal_eval = sample_starts(a.n_eval, Vstar, g_eval)

    Vs, pis = BoundedV().to(dev), SafeActor().to(dev)
    Vs_t, pis_t, Vf, pif = (copy.deepcopy(m) for m in (Vs, pis, Vs, pis))
    for m in (Vs_t, pis_t, Vf, pif): m.requires_grad_(False)
    pit, Vt, P = TaskActor().to(dev), TaskCritic().to(dev), PosHead().to(dev)
    Rh, Ch = RewardHead(a.reward_head).to(dev), ContHead().to(dev)
    opt_h = torch.optim.Adam(list(Rh.parameters()) + list(Ch.parameters()), lr=3e-4)
    Vt_t = copy.deepcopy(Vt).requires_grad_(False)
    opt_v = torch.optim.Adam(Vs.parameters(), lr=3e-4); opt_ps = torch.optim.Adam(pis.parameters(), lr=1e-4)
    opt_pt = torch.optim.Adam(pit.parameters(), lr=a.lr_actor); opt_vt = torch.optim.Adam(Vt.parameters(), lr=3e-4)
    opt_p = torch.optim.Adam(P.parameters(), lr=1e-3)
    A21 = D.A21.to(dev)
    rb = Buf(a.replay); tr = Buf(a.replay, transitions=True); off = None
    rng = np.random.default_rng(a.seed)
    fs = FrameStore(a.n_env, a.stream_len)       # collected episodes
    fo = None                                    # offline near-miss episodes
    orig = load_original(a.orig_traj, rng) if a.orig_traj else None
    if orig is not None: print(f"[{tag}] original WM data: {a.orig_traj} trajectories, {orig.ptr.sum()} frames ({time.time() - t0:.0f}s)", flush=True)
    def polyak(tgt, src, tau):
        with torch.no_grad():
            for p, q in zip(tgt.parameters(), src.parameters()): p.lerp_(q, tau)

    # -------------------------------------------------------------------------------- data collection (real env)
    envs = Envs(a.n_env); s0, g0 = sample_starts(a.n_env, Vstar); envs.reset(range(a.n_env), s0, g0)
    sticky = (2 * torch.rand(a.n_env, device=dev) - 1) * D.WMAX
    stats = dict(steps=0, fails=0, goals=0, outs=0, episodes=0)
    prev_stats = {}  # stats at the previous evaluation (per-interval training outcomes)
    best_goal = -1.0  # best with-filter goal rate at 0 crashes so far (checkpoint tag_best.pt)

    E_all = np.arange(a.n_env)

    def record(idx, pa, first, fail, term):
        idx = np.asarray(idx); ii = torch.as_tensor(idx, device=dev)
        return fs.write(idx, np.stack([envs.img[i] for i in idx]), envs.x[ii, 2].cpu().numpy(), np.asarray(pa, np.float32),
                        np.asarray(first), np.asarray(fail), np.asarray(term), envs.x[ii].cpu().numpy(), envs.g[ii].cpu().numpy())

    cur = {"z": envs.obs(), "pos": None}
    cur["pos"] = record(E_all, np.zeros(a.n_env), np.ones(a.n_env, bool), np.zeros(a.n_env, bool), np.zeros(a.n_env, bool))

    def restart_all():
        """after a WM update: new episodes everywhere (the envs' posterior states come from the old WM)."""
        s_, g_ = sample_starts(a.n_env, Vstar); envs.reset(range(a.n_env), s_, g_); envs.prev = None
        cur["z"] = envs.obs()
        cur["pos"] = record(E_all, np.zeros(a.n_env), np.ones(a.n_env, bool), np.zeros(a.n_env, bool), np.zeros(a.n_env, bool))

    @torch.no_grad()
    def collect(n_steps, random=False):
        nonlocal sticky
        for _ in range(n_steps):
            z = cur["z"]; x0 = envs.x.clone(); g = envs.g.clone()
            if random:
                new = torch.rand(a.n_env, device=dev) < 0.05
                sticky = torch.where(new, (2 * torch.rand(a.n_env, device=dev) - 1) * D.WMAX, sticky); act = sticky
            else:
                act = (pit(z, envs.g) + a.expl * torch.randn(a.n_env, device=dev)).clamp(-D.WMAX, D.WMAX)
            if a.train_filter and not random:
                act = cbf_filter(Vf, pif, z, act, a.alpha)[0]
            fail, goal, outb = envs.step(act)
            z2 = envs.obs()  # the next frames, including the terminal ones, before any reset
            prog = (torch.linalg.norm(x0[:, :2] - g, dim=1) - torch.linalg.norm(envs.x[:, :2] - g, dim=1)) / (D.SPEED * D.DT)
            r = (prog if a.reward == "dense" else 0.0) + a.goal_bonus * goal.float() - a.fail_pen * (fail | outb).float()  # the environment's reward
            cont = ~(fail | goal | outb)
            fs.set_tr(E_all, cur["pos"], act.cpu().numpy(), r.cpu().numpy(), cont.float().cpu().numpy())
            cur["pos"] = record(E_all, act.cpu().numpy(), np.zeros(a.n_env, bool), fail.cpu().numpy(), (~cont).cpu().numpy())
            cur["z"] = z2
            done = fail | goal | outb | torch.as_tensor(envs.t >= a.ep_len, device=dev)
            stats["steps"] += a.n_env; stats["fails"] += int(fail.sum()); stats["goals"] += int(goal.sum())
            stats["outs"] += int(outb.sum()); stats["episodes"] += int(done.sum())
            if done.any():
                idx = done.nonzero().squeeze(1).tolist(); ns, ng = sample_starts(len(idx), Vstar); envs.reset(idx, ns, ng)
                zn = envs.obs(idx); z2 = cur["z"].clone(); z2[torch.as_tensor(idx, device=dev)] = zn; cur["z"] = z2
                n_ = len(idx); cur["pos"][idx] = record(idx, np.zeros(n_), np.ones(n_, bool), np.zeros(n_, bool), np.zeros(n_, bool))

    @torch.no_grad()
    def near_miss(n_ep):
        """scripted near-miss episodes (as dubins_filter_rl.near_miss_data, obstacles only), rendered and encoded."""
        E = Envs(n_ep); s, g = sample_starts(n_ep, Vstar); E.reset(range(n_ep), s, g)
        o = D.OBS.to(dev); k = torch.randint(0, 2, (n_ep,), device=dev); tgt = o[k, :2]
        trig = 0.8 * torch.rand(n_ep, device=dev)
        side = torch.where(torch.rand(n_ep, device=dev) < 0.5, -1.0, 1.0) * D.WMAX
        hold = torch.randint(10, 61, (n_ep,), device=dev)
        phase = torch.zeros(n_ep, dtype=torch.long, device=dev); cnt = torch.zeros_like(phase)
        rnd = (2 * torch.rand(n_ep, device=dev) - 1) * D.WMAX
        alive = torch.ones(n_ep, dtype=torch.bool, device=dev)
        ep = [dict(img=[E.img[i]], th=[E.x[i, 2].item()], pa=[0.0], fail=[False], x=[E.x[i].cpu().numpy()]) for i in range(n_ep)]
        for _ in range(a.ep_len):
            x = E.x
            head = torch.atan2(tgt[:, 1] - x[:, 1], tgt[:, 0] - x[:, 0])
            a_go = (3.0 * D.wrap(head - x[:, 2])).clamp(-D.WMAX, D.WMAX)
            phase = torch.where((phase == 0) & (D.margin(x) < trig), torch.ones_like(phase), phase)
            cnt = cnt + (phase == 1).long()
            phase = torch.where((phase == 1) & (cnt >= hold), torch.full_like(phase, 2), phase)
            new = torch.rand(n_ep, device=dev) < 0.05
            rnd = torch.where(new, (2 * torch.rand(n_ep, device=dev) - 1) * D.WMAX, rnd)
            act = torch.where(phase == 0, a_go, torch.where(phase == 1, side, rnd))
            act_np = act.cpu().numpy(); al = alive.tolist()
            fail, goal, outb = E.step(act, active=al)
            fl = fail.cpu().numpy()
            for i in np.nonzero(al)[0]:
                d = ep[i]; d["img"].append(E.img[i]); d["th"].append(E.x[i, 2].item()); d["pa"].append(float(act_np[i]))
                d["fail"].append(bool(fl[i])); d["x"].append(E.x[i].cpu().numpy())
            alive &= ~(fail | outb)
            if not alive.any(): break
        n_fr = sum(len(d["img"]) for d in ep)
        fo_ = FrameStore(64, int(n_fr / 64 * 1.3) + 250)
        for i, d in enumerate(ep):
            fl = np.array(d["fail"]); gi = np.tile(E.g[i].cpu().numpy(), (len(fl), 1))
            fo_.write_episode(np.stack(d["img"]), np.float32(d["th"]), np.float32(d["pa"]), fl, fl, np.stack(d["x"]), gi)
        return fo_

    # -------------------------------------------------------------------------------- online WM update (v2b)
    from configs.dreamer_conf import DreamerConfig
    cfg = DreamerConfig(); wm = LM.wm
    wm_params = list(wm.encoder.parameters()) + list(wm.dynamics.parameters()) + list(wm.heads["decoder"].parameters())
    opt_wm = torch.optim.Adam(wm_params, lr=a.wm_lr, eps=1e-8)
    opt_mg = torch.optim.Adam(wm.heads["margin_gp"].parameters(), lr=a.wm_lr, eps=1e-8)

    def wm_update():
        parts = [(fs, a.wm_batch // 2), (fo, a.wm_batch // 4), (orig, a.wm_batch - a.wm_batch // 2 - a.wm_batch // 4)]
        parts = [(st, k) for st, k in parts if st is not None and (st.ptr >= a.wm_len).any()]
        tot = sum(k for _, k in parts); parts = [(st, k * a.wm_batch // tot) for st, k in parts]
        bs = [st.sample_seq(k, a.wm_len, rng) for st, k in parts if k > 0]
        data = {k: np.concatenate([b[k] for b in bs]) for k in bs[0]}
        wm.requires_grad_(True)
        d = wm.preprocess({k: v for k, v in data.items() if k != "failure"})
        embed = wm.encoder(d); post, prior = wm.dynamics.observe(embed, d["action"], d["is_first"])
        kl_loss, _, _, _ = wm.dynamics.kl_loss(post, prior, cfg.kl_free, cfg.dyn_scale, cfg.rep_scale)
        feat = wm.dynamics.get_feat(post)
        preds = wm.heads["decoder"](feat)
        recon = sum(-preds[k].log_prob(d[k]) for k in preds)
        cont_loss = -wm.heads["cont"](feat).log_prob(d["cont"])
        loss = (kl_loss + recon + cont_loss).mean()
        opt_wm.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(wm_params, cfg.grad_clip); opt_wm.step()
        # margin head: the paper's GP margin loss on detached posterior features, failure = collision frames
        fz = feat.detach().reshape(-1, feat.shape[-1]); y = torch.as_tensor(data["failure"].reshape(-1), device=dev) > 0.5
        head = wm.heads["margin_gp"]; pos_, neg_ = head(fz[~y]), head(fz[y])
        gp = torch.zeros((), device=dev)
        if len(pos_) and len(neg_):
            N = max(len(pos_), len(neg_))
            ps_ = fz[~y][torch.randint(0, len(pos_), (N,), device=dev)]; ng_ = fz[y][torch.randint(0, len(neg_), (N,), device=dev)]
            al = torch.rand(N, 1, device=dev); itp = (al * ps_ + (1 - al) * ng_).requires_grad_(True)
            gr = torch.autograd.grad(head(itp).sum(), itp, create_graph=True)[0]
            gp = ((torch.sqrt((gr ** 2).sum(1) + 1e-12) - cfg.gradient_thresh) ** 2).mean()
        zs = (neg_.mean() if len(neg_) else 0.0) - (pos_.mean() if len(pos_) else 0.0)
        relu = (torch.relu(neg_).mean() if len(neg_) else 0.0) + (torch.relu(-pos_).mean() if len(pos_) else 0.0)
        ml = cfg.zs_weight * zs + cfg.relu_weight * relu + cfg.gp_weight * gp
        opt_mg.zero_grad(); ml.backward(); opt_mg.step()
        wm.requires_grad_(False)
        return loss.item(), float(ml), int(y.sum())

    @torch.no_grad()
    def reencode(st):
        """posterior latents of every stored frame under the current WM -> [E, Tmax, 544]."""
        Tm = int(st.ptr.max()); Z = torch.zeros(st.E, Tm, ZD, device=dev); prev = None
        for t in range(Tm):
            prev, z = LM.encode_frames(st.img[:, t], st.th[:, t], st.pa[:, t], st.first[:, t] | (t == 0), prev); Z[:, t] = z
        return Z

    def rebuild():
        """re-encode the stored frames and rebuild the latent buffers (frames rb / transitions tr / offline off)."""
        nonlocal off
        Z = reencode(fs); E_, T_ = np.nonzero(np.arange(Z.shape[1])[None] < fs.ptr[:, None])
        ei, ti = torch.as_tensor(E_, device=dev), torch.as_tensor(T_, device=dev)
        rb.n = rb.i = 0; rb.add(Z[ei, ti], torch.as_tensor(fs.x[E_, T_], device=dev), torch.as_tensor(fs.g[E_, T_], device=dev))
        m = ~np.isnan(fs.act[E_, T_]) & (T_ + 1 < fs.ptr[E_]); E2, T2 = E_[m], T_[m]
        e2, t2 = torch.as_tensor(E2, device=dev), torch.as_tensor(T2, device=dev)
        tr.n = tr.i = 0
        tr.add(Z[e2, t2], torch.as_tensor(fs.x[E2, T2], device=dev), torch.as_tensor(fs.g[E2, T2], device=dev),
               torch.as_tensor(fs.act[E2, T2], device=dev), torch.as_tensor(fs.r[E2, T2], device=dev), Z[e2, t2 + 1],
               torch.as_tensor(fs.c[E2, T2], device=dev))
        if fo is not None:
            Zo = reencode(fo); Eo, To = np.nonzero(np.arange(Zo.shape[1])[None] < fo.ptr[:, None])
            off = Buf(len(Eo)); off.add(Zo[torch.as_tensor(Eo, device=dev), torch.as_tensor(To, device=dev)],
                                         torch.as_tensor(fo.x[Eo, To], device=dev), torch.as_tensor(fo.g[Eo, To], device=dev))

    # -------------------------------------------------------------------------------- position head
    def pos_update():
        z, x, _ = rb.sample(a.batch)
        if off is not None:
            zo, xo, _ = off.sample(a.batch // 2); z, x = torch.cat([z, zo]), torch.cat([x, xo])
        loss = ((P(z) - x[:, :2]) ** 2).mean(); opt_p.zero_grad(); loss.backward(); opt_p.step(); return loss.item()

    def heads_update():
        z, g, r, z2, c = tr.sample_tr(a.batch)
        lr_ = Rh.loss(z, z2, g, r)
        lc_ = nn.functional.binary_cross_entropy_with_logits(Ch(z2, g), c)
        opt_h.zero_grad(); (lr_ + lc_).backward(); opt_h.step(); return lr_.item(), lc_.item()

    # -------------------------------------------------------------------------------- safety side
    def sample_mix(k):
        if off is None: return rb.sample(k)
        ko = int(round(k * a.offline_frac)); zo, xo, go = off.sample(ko); zr, xr, gr = rb.sample(k - ko)
        return torch.cat([zo, zr]), torch.cat([xo, xr]), torch.cat([go, gr])

    def safety_update():
        z0, _, g0_ = sample_mix(a.batch // a.h_safe)
        zs, z = [], z0; r_hold = (2 * torch.rand(len(z0), device=dev) - 1) * D.WMAX
        with torch.no_grad():
            for _ in range(a.h_safe):
                zs.append(z)
                u = torch.rand(len(z), device=dev); q = (1 - a.pi_safe_frac) / 2
                act = torch.where(u < a.pi_safe_frac, pis(z), torch.where(u < a.pi_safe_frac + q, pit(z, g0_), r_hold))
                z = step(z, (act + 0.2 * torch.randn_like(act)).clamp(-D.WMAX, D.WMAX))
                z = torch.where((lmap(z) < -0.5)[:, None], z0, z)
            Z = torch.cat(zs); G = g0_.repeat(a.h_safe, 1)
            Ac = torch.cat([A21[None].expand(len(Z), -1), pis_t(Z)[:, None], pit(Z, G)[:, None]], 1)
            y = score(Vs_t, Z, Ac).max(1).values
        lv = ((Vs(Z) - y) ** 2).mean(); opt_v.zero_grad(); lv.backward(); opt_v.step()
        lp = -score(Vs, Z, pis(Z)[:, None])[:, 0].mean(); opt_ps.zero_grad(); lp.backward(); opt_ps.step()
        for p in Vs.parameters(): p.grad = None
        polyak(Vs_t, Vs, a.tau); polyak(pis_t, pis, a.tau)
        return lv.item()

    # -------------------------------------------------------------------------------- task side (WM imagination)
    def task_update():
        z, _, g = rb.sample(a.batch)
        rew, cont, vals, zs = [], [], [], []
        alive = torch.ones(len(z), device=dev); n_int = torch.zeros((), device=dev)
        for _ in range(a.h_task):
            act = pit(z, g)
            if a.train_filter or a.cbf_reward:
                a_ex, w_ex, Sstar, ps, inter = cbf_filter(Vf, pif, z, act, a.alpha)
            r = torch.zeros(len(z), device=dev)
            if a.train_filter:
                act_exec = w_ex * act + (a_ex - w_ex * act).detach(); n_int = n_int + (inter.float() * alive).sum()
            else:
                act_exec = act
            if a.cbf_reward:
                r = r + a.cbf_w * r_cbf(Vf, z, act, a_ex, Sstar, a.alpha, a.kappa, a.sigma)
            z2 = step(z, act_exec)
            r = r + Rh(z, z2, g)  # learned reward head (Dreamer-style)
            cprob = torch.sigmoid(Ch(z2, g)).detach() * (lmap(z2) >= 0).float()  # continue head; WM margin failure ends it
            zs.append(z.detach()); vals.append(Vt_t(z, g)); rew.append(r * alive)
            c = alive * cprob; cont.append(c); alive = c; z = z2
        v_last = Vt_t(z, g); R, Rs = v_last, []
        for t in reversed(range(a.h_task)):
            nxt = vals[t + 1] if t + 1 < a.h_task else v_last
            R = rew[t] + a.gamma * cont[t] * ((1 - a.lam) * nxt + a.lam * R); Rs.append(R)
        Rs = torch.stack(Rs[::-1])
        w = torch.cumprod(torch.cat([torch.ones(1, len(g), device=dev), torch.stack(cont[:-1])]), 0).detach()
        la = -(w * Rs).mean(); opt_pt.zero_grad(); la.backward(); opt_pt.step()
        v = Vt(torch.stack(zs).reshape(-1, ZD), g.repeat(a.h_task, 1)).view(a.h_task, -1)
        lc = (w * (v - Rs.detach()) ** 2).mean(); opt_vt.zero_grad(); lc.backward(); opt_vt.step()
        polyak(Vt_t, Vt, a.tau)
        return la.item(), lc.item(), n_int.item() / max(1.0, w.sum().item())

    # -------------------------------------------------------------------------------- evaluation (real env)
    @torch.no_grad()
    def evaluate(runtime_filter):
        E = Envs(a.n_eval); E.reset(range(a.n_eval), s_eval, goal_eval)
        alive = torch.ones(a.n_eval, dtype=torch.bool, device=dev); res = torch.zeros(a.n_eval, dtype=torch.long, device=dev)
        inter = torch.zeros(a.n_eval, device=dev); cnt = torch.zeros(a.n_eval, device=dev)
        ret = torch.zeros(a.n_eval, device=dev); disc = torch.ones(a.n_eval, device=dev); z0 = None; g0 = E.g.clone()
        sat = torch.zeros((), device=dev); aabs = torch.zeros((), device=dev)
        for _ in range(a.ep_len):
            z = E.obs(); act = pit(z, E.g); ex = act
            if z0 is None: z0 = z.clone()
            sat += ((act.abs() > 0.95 * D.WMAX) & alive).float().sum(); aabs += (act.abs() * alive.float()).sum()
            if runtime_filter:
                ex, _, _, _, it = cbf_filter(Vf, pif, z, act, a.alpha); inter += (it & alive).float()
            cnt += alive.float(); xp = E.x.clone()
            fail, goal, outb = E.step(ex, active=alive.tolist())
            prog = (torch.linalg.norm(xp[:, :2] - E.g, dim=1) - torch.linalg.norm(E.x[:, :2] - E.g, dim=1)) / (D.SPEED * D.DT)
            r = (prog if a.reward == "dense" else 0.0) + a.goal_bonus * goal.float() - a.fail_pen * (fail | outb).float()
            ret += alive.float() * disc * r; disc = disc * a.gamma
            res[fail & alive] = 1; res[goal & alive] = 2; res[outb & alive] = 3; alive &= ~(fail | goal | outb)
            if not alive.any(): break
        # imagined rollout of the same policy (same filter setting) from the same first latent: the WM's prediction of
        # this return (learned reward + continue heads, WM-margin failure ends it), and the task critic's estimate
        zi, al, iret, d = z0, torch.ones(a.n_eval, device=dev), torch.zeros(a.n_eval, device=dev), 1.0
        for _ in range(a.ep_len):
            ai = pit(zi, g0)
            if runtime_filter: ai = cbf_filter(Vf, pif, zi, ai, a.alpha)[0]
            z2 = step(zi, ai)
            iret += al * d * Rh(zi, z2, g0); d *= a.gamma
            al = al * torch.sigmoid(Ch(z2, g0)) * (lmap(z2) >= 0).float(); zi = z2
            if al.max() < 1e-3: break
        return dict(fail=(res == 1).float().mean().item(), goal=(res == 2).float().mean().item(),
                    out=(res == 3).float().mean().item(), stall=(res == 0).float().mean().item(),
                    intervene=(inter / cnt.clamp(min=1)).mean().item(),
                    real_return=ret.mean().item(), imag_return=iret.mean().item(), critic_v0=Vt(z0, g0).mean().item(),
                    imag_minus_real_abs=(iret - ret).abs().mean().item(),
                    act_saturated=(sat / cnt.sum().clamp(min=1)).item(), act_abs=(aabs / cnt.sum().clamp(min=1)).item())

    @torch.no_grad()
    def task_diag():
        """collapse diagnostics: task critic on replay latents, and the event mix of the task-head training data"""
        z, _, g = rb.sample(20000); v = Vt(z, g)
        _, _, r, _, c = tr.sample_tr(20000)
        return dict(critic_replay_mean=v.mean().item(), critic_replay_std=v.std().item(),
                    data_goal_frac=(r > 5).float().mean().item(), data_bad_frac=(r < -5).float().mean().item(),
                    data_end_frac=(c < 0.5).float().mean().item())

    @torch.no_grad()
    def safety_metrics():
        z, x, _ = rb.sample(20000); v = Vf(z); vs = D.interp(Vstar, x)
        return dict(visited_mae=(v - vs).abs().mean().item(),
                    visited_recall=((v > 0) & (vs > 0)).float().sum().item() / max(1, (vs > 0).sum().item()),
                    visited_false_safe=((v > 0) & (vs <= 0)).float().sum().item() / max(1, (vs <= 0).sum().item()),
                    margin_vs_true=(lmap(z) - D.lmap(x)).abs().mean().item(),
                    pos_err=torch.linalg.norm(P(z) - x[:, :2], dim=1).mean().item(), **heads_metrics())

    @torch.no_grad()
    def heads_metrics():
        z, g, r, z2, c = tr.sample_tr(20000)
        rp = Rh(z, z2, g); cp = torch.sigmoid(Ch(z2, g)) > 0.5; end = c < 0.5
        big = r.abs() > 5  # goal bonus / failure penalty steps
        return dict(reward_mae=(rp - r).abs().mean().item(),
                    reward_mae_events=(rp - r)[big].abs().mean().item() if big.any() else float("nan"),
                    end_recall=(~cp & end).sum().item() / max(1, end.sum().item()),
                    false_end=(~cp & ~end).sum().item() / max(1, (~end).sum().item()))

    # -------------------------------------------------------------------------------- eval-only swap test (2026-12-18)
    if a.eval_swap:  # --eval-swap A.pt,B.pt: evaluate all 8 mixes of (WM + heads, safety V/pi_safe, task actor/critic)
        cks = {k: torch.load(pth, map_location=dev, weights_only=False) for k, pth in zip("AB", a.eval_swap.split(","))}
        res = []
        for kw in "AB":
            for ks in "AB":
                for kt in "AB":
                    cw, cs, ct = cks[kw], cks[ks], cks[kt]
                    LM.wm.load_state_dict(cw["wm"]); Rh.load_state_dict(cw["Rh"]); Ch.load_state_dict(cw["Ch"])
                    Vf.load_state_dict(cs["Vs"]); pif.load_state_dict(cs["pis"])
                    pit.load_state_dict(ct["pit"]); Vt.load_state_dict(ct["Vt"])
                    wf, nf = evaluate(True), evaluate(False)
                    res.append(dict(wm=kw, safety=ks, task=kt, with_filter=wf, no_filter=nf))
                    print(f"[swap] WM {kw} ({cw['it']}) safety {ks} ({cs['it']}) task {kt} ({ct['it']}) | "
                          f"filter fail {wf['fail']:.3f} goal {wf['goal']:.3f} out {wf['out']:.3f} int {wf['intervene']:.3f} | "
                          f"no filter fail {nf['fail']:.3f} goal {nf['goal']:.3f} out {nf['out']:.3f} | "
                          f"|imag-real| {wf['imag_minus_real_abs']:.1f}", flush=True)
        json.dump(dict(ckpts=a.eval_swap, n_eval=a.n_eval, results=res), open(a.swap_out, "w"), indent=1)
        return

    # -------------------------------------------------------------------------------- schedule
    if a.offline_eps:
        fo = near_miss(a.offline_eps)
        print(f"[{tag}] offline near-miss data: {a.offline_eps} episodes, {fo.ptr.sum()} frames ({time.time() - t0:.0f}s)", flush=True)
    collect(a.warmup_env_steps // a.n_env, random=True)
    if a.wm_warmup:  # new layout: adapt the pretrained WM (encoder, dynamics, decoder, margin) before any value training
        wl = [wm_update() for _ in range(a.wm_warmup)]; torch.cuda.empty_cache()
        print(f"[{tag}] WM warm-up: {a.wm_warmup} updates, last-100 loss {np.mean([w[0] for w in wl[-100:]]):.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    rebuild(); print(f"[{tag}] encoded {rb.n} collected frames, {tr.n} transitions ({time.time() - t0:.0f}s)", flush=True)
    for _ in range(a.pos_warmup): pos_update(); heads_update()
    for _ in range(a.warmup_safety): safety_update()
    Vf.load_state_dict(Vs.state_dict()); pif.load_state_dict(pis.state_dict())
    print(f"[{tag}] warm-up done ({time.time() - t0:.0f}s): {json.dumps(safety_metrics())}", flush=True)
    log = []
    for it in range(1, a.iters + 1):
        collect(a.collect_steps)
        wl = [wm_update() for _ in range(a.wm_updates)]
        torch.cuda.empty_cache()  # release the WM-training activations before the imagination updates
        rebuild(); restart_all()
        for _ in range(a.pos_updates): pos_update(); heads_update()
        lv = sum(safety_update() for _ in range(a.safety_updates)) / a.safety_updates
        Vf.load_state_dict(Vs.state_dict()); pif.load_state_dict(pis.state_dict())
        tl = [task_update() for _ in range(a.task_updates)]
        if (it in EVAL_AT) if EVAL_AT else (it % a.eval_every == 0 or it == a.iters):
            dst = {k: stats[k] - prev_stats.get(k, 0) for k in stats}; prev_stats = dict(stats)  # since the last evaluation
            rec = dict(iter=it, env_steps=stats["steps"], **{f"train_{k}": stats[k] / max(1, stats["episodes"]) for k in ("fails", "goals", "outs")},
                       **{f"recent_{k}": dst[k] / max(1, dst["episodes"]) for k in ("fails", "goals", "outs")}, recent_episodes=dst["episodes"],
                       v_loss=lv, imag_intervene=sum(x[2] for x in tl) / len(tl),
                       actor_loss=float(np.mean([x[0] for x in tl])), critic_loss=float(np.mean([x[1] for x in tl])), **task_diag(),
                       wm_loss=float(np.mean([w[0] for w in wl])), margin_loss=float(np.mean([w[1] for w in wl])),
                       fs_fill=float(fs.ptr.max() / fs.T),
                       with_filter=evaluate(True), no_filter=evaluate(False), safety=safety_metrics(), sec=time.time() - t0)
            log.append(rec); wf, nf, sm = rec["with_filter"], rec["no_filter"], rec["safety"]
            print(f"[{tag}] it {it} env {stats['steps']} | filter: fail {wf['fail']:.2f} goal {wf['goal']:.2f} out {wf['out']:.2f} "
                  f"stall {wf['stall']:.2f} int {wf['intervene']:.2f} | no filter: fail {nf['fail']:.2f} goal {nf['goal']:.2f} "
                  f"out {nf['out']:.2f} | V vis mae {sm['visited_mae']:.2f} rec {sm['visited_recall']:.2f} fs {sm['visited_false_safe']:.2f} "
                  f"| margin err {sm['margin_vs_true']:.2f} | reward mae {sm['reward_mae']:.2f} (events {sm['reward_mae_events']:.2f}) "
                  f"end recall {sm['end_recall']:.2f} false end {sm['false_end']:.3f} | wm loss {rec['wm_loss']:.2f} "
                  f"margin loss {rec['margin_loss']:.3f} | return (filter) real {wf['real_return']:.2f} imag {wf['imag_return']:.2f} "
                  f"critic {wf['critic_v0']:.2f} |imag-real| {wf['imag_minus_real_abs']:.2f} | {rec['sec']:.0f}s", flush=True)
            json.dump(dict(tag=tag, args=vars(a), log=log), open(out / f"{tag}.json", "w"))
            ck = dict(it=it, pit=pit.state_dict(), Vs=Vs.state_dict(), pis=pis.state_dict(), P=P.state_dict(),
                      Rh=Rh.state_dict(), Ch=Ch.state_dict(), wm=wm.state_dict(), Vt=Vt.state_dict(), Vt_t=Vt_t.state_dict())
            torch.save(ck, out / f"{tag}.pt")
            if a.ckpt_every and it % a.ckpt_every == 0: torch.save(ck, out / f"{tag}_it{it:03d}.pt")
            if wf["fail"] <= 0.005 and wf["goal"] > best_goal:  # best so far: highest goal with its own filter, no crashes
                best_goal = wf["goal"]; torch.save(ck, out / f"{tag}_best.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rssm", default=str(ROOT / "data/dreamer/rssm_ckpt.pt"))
    ap.add_argument("--vstar", default=str(ROOT / "data/dubins_vq/vstar_nowall.pt"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-filter", type=int, default=1)
    ap.add_argument("--cbf-reward", type=int, default=1)
    ap.add_argument("--offline-eps", type=int, default=2000)
    ap.add_argument("--offline-frac", type=float, default=0.5)
    ap.add_argument("--pi-safe-frac", type=float, default=1 / 3)
    ap.add_argument("--alpha", type=float, default=0.95)
    ap.add_argument("--kappa", type=float, default=0.05)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--cbf-w", type=float, default=1.0)
    ap.add_argument("--goal-bonus", type=float, default=10.0)
    ap.add_argument("--fail-pen", type=float, default=10.0)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--h-task", type=int, default=15)
    ap.add_argument("--h-safe", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr-actor", type=float, default=1e-4)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--n-env", type=int, default=64)
    ap.add_argument("--stream-len", type=int, default=2800, help="frames kept per env stream (RAM: n_env x this x 49 KB)")
    ap.add_argument("--eval-swap", default="", help="A.pt,B.pt: eval-only test of all 8 (WM, safety, task) mixes")
    ap.add_argument("--swap-out", default="swap.json")
    ap.add_argument("--ckpt-every", type=int, default=0, help="also save tag_itNNN.pt every this many iterations (at evals)")
    ap.add_argument("--reward-head", choices=["mse", "twohot"], default="mse", help="twohot: DreamerV3 symlog two-hot reward head")
    ap.add_argument("--reward", choices=["dense", "sparse"], default="dense",
                    help="dense: progress toward the goal + goal bonus - crash/out penalty; sparse: bonus/penalty only")
    ap.add_argument("--eval-safe", type=int, default=0,
                    help="evaluation starts only where the goal is reachable without failing and safety holds forever")
    ap.add_argument("--geom", choices=list(D.GEOMS), default="orig", help="obstacle layout (rendered env + margins)")
    ap.add_argument("--wm-warmup", type=int, default=0, help="WM updates on the warm-up data before value training")
    ap.add_argument("--orig-traj", type=int, default=2000, help="original WM-dataset trajectories mixed into WM updates")
    ap.add_argument("--wm-updates", type=int, default=200, help="WM updates per iteration")
    ap.add_argument("--wm-batch", type=int, default=16)
    ap.add_argument("--wm-len", type=int, default=16)
    ap.add_argument("--wm-lr", type=float, default=1e-4)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--ep-len", type=int, default=200)
    ap.add_argument("--expl", type=float, default=0.3)
    ap.add_argument("--replay", type=int, default=400000)
    ap.add_argument("--warmup-env-steps", type=int, default=20000)
    ap.add_argument("--pos-warmup", type=int, default=3000)
    ap.add_argument("--pos-updates", type=int, default=200)
    ap.add_argument("--warmup-safety", type=int, default=15000)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--collect-steps", type=int, default=50)
    ap.add_argument("--safety-updates", type=int, default=500)
    ap.add_argument("--task-updates", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-at", default="", help="comma list of iterations to evaluate (overrides --eval-every)")
    ap.add_argument("--both-sides", type=int, default=0, help="half the episodes start right of the obstacles, goal on the left")
    ap.add_argument("--start-viab", default="", help="undiscounted viability grid: starts must be truly viable")
    _a = ap.parse_args()
    BOTH_SIDES = bool(_a.both_sides)
    if _a.start_viab:
        START_V = torch.load(_a.start_viab)["V"].to(dev)
    EVAL_AT = {int(x) for x in _a.eval_at.split(",") if x} | ({_a.iters} if _a.eval_at else set())
    if _a.geom != "orig":  # rendered envs use the same obstacles as the margins / ground truth
        D.set_geom(_a.geom); _mk = LV.make_env
        def _make_env():
            e = _mk(); e.obstacles = [tuple(o) for o in D.OBS.tolist()]
            if D.BX != D.B:  # widened arena: rendered bounds and the env's own bounds follow the layout
                e.world_bounds = (-D.BX, D.BX, -D.B, D.B); e.x_min, e.x_max, e.y_min, e.y_max = e.world_bounds
            return e
        LV.make_env = _make_env
    main(_a)
