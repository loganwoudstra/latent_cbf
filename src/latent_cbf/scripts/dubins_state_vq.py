"""State-space V-vs-Q study on the Dubins gap task (2026-12-12).

Question: for CBF safety filtering, is a separately trained state-value function V(x), used at run time as
V(f(x, a)) through the dynamics, a better action score than the action-value Q(x, a)? Here the true dynamics
are used (no world model), so the only difference is how the safety value is represented and learned, and
the exact discounted HJ value can be computed on a grid as ground truth.

Setup (matches the Dubins env / configs.environment defaults):
  state (x, y, theta), speed 1, dt 0.05, RK4, action = turn rate in [-2, 2]
  failure margin l(x) = min(distance to the two obstacles (0.25, +-0.65, r 0.5), distance to the +-1.5 walls)
  reward in the backup: l~(x) = tanh(l(x) / 0.15), so the value is flat away from danger (as the paper's tanh margin)
  discounted safety Bellman (as in the paper): V(x) = (1-g) l~(x) + g min(l~(x), max_a V(f(x, a)))

Methods (same MLP size, optimiser, batch, uniformly sampled states; Q methods also sample a ~ U[-2, 2]):
  q_ddpg   Q(x,a) + actor pi(x), target Q'(x', pi'(x'))                      (the paper's HJ-DDPG, state space)
  q_max    Q(x,a), target max over 21 actions of Q'(x', a')                  (Q without an actor)
  v_max    V(x),   target max over 21 actions of V'(f(x, a))                 (separate V, no actor)
  v_actor  V(x) + actor pi(x) trained through the dynamics, target V'(f(x, pi'(x)))   (separate V and pi_safe)
At evaluation every method scores the 41 filter candidates a_k at state x:
  Q methods: S(x, a) = Q(x, a)      V methods: S(x, a) = (1-g) l(x) + g min(l(x), V(f(x, a)))
  oracle:    the same with the grid value V*.   The state value used by the filter is max_k S(x, a_k).

Metrics (vs the oracle): value error, safe-set recall / false-safe rate, per-state action ranking (Spearman
over the 41 candidates, pairwise accuracy), overlap of the CBF admissible set, and closed-loop filtering of a
goal-seeking nominal controller (failure / goal / stall, deviation from nominal, intervention / fallback rate).

  python scripts/dubins_state_vq.py gt   --out DIR
  python scripts/dubins_state_vq.py train --out DIR --method q_ddpg --seed 0
  python scripts/dubins_state_vq.py summary --out DIR
"""
import argparse, json, math, pathlib, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

dev = __import__("os").environ.get("DUBINS_DEV", "cuda")
SPEED, DT, WMAX, B = 1.0, 0.05, 2.0, 1.5
OBS = torch.tensor([[0.25, 0.65, 0.5], [0.25, -0.65, 0.5]])
# 2026-12-17 "gap": the two obstacles reach the walls (no way around) and leave one 0.4-wide gap at y = 0, less than
# the turning diameter (1.0), so the car must line up before entering it. GEOM_TAG goes into ground-truth file names.
GEOMS = {"orig": [[0.25, 0.65, 0.5], [0.25, -0.65, 0.5]], "gap": [[0.25, 0.85, 0.65], [0.25, -0.85, 0.65]],
         "gap2": [[0.25, 1.1, 0.9], [0.25, -1.1, 0.9]],  # gap2: circles overlap the walls (no thin wedge)
         "gapsym": [[0.0, 0.85, 0.65], [0.0, -0.85, 0.65]],  # gap layout centred on x = 0: same room (0.85) past either exit
         "gapwide": [[0.0, 0.85, 0.65], [0.0, -0.85, 0.65]],  # gapsym in an arena widened to x in [-2, 2]: 1.35 room each side
         # 2026-12-23 "snake": x in [-3, 3]; three gates (columns of r=0.25 circles) at x = -1.5, 0, 1.5, each with one
         # 0.7-wide opening against the wall, alternating top / bottom / top: reaching the far side needs deliberate
         # S-turns (turning radius 0.5), so random driving should rarely get past the first gate. Starts x in [-3, -2].
         "snake": [[-1.5, -1.5, 0.25], [-1.5, -1.1, 0.25], [-1.5, -0.7, 0.25], [-1.5, -0.3, 0.25], [-1.5, 0.1, 0.25], [-1.5, 0.55, 0.25], [0.0, 1.5, 0.25], [0.0, 1.1, 0.25], [0.0, 0.7, 0.25], [0.0, 0.3, 0.25], [0.0, -0.1, 0.25], [0.0, -0.55, 0.25], [1.5, -1.5, 0.25], [1.5, -1.1, 0.25], [1.5, -0.7, 0.25], [1.5, -0.3, 0.25], [1.5, 0.1, 0.25], [1.5, 0.55, 0.25]]}
GEOM_BX = {"gapwide": 2.0, "snake": 3.0}  # x half-width per layout (default B); y stays [-B, B]
GEOM_START_X = {"snake": (-3.0, -2.0)}  # start-region x band per layout (default: the left half, (-BX, 0))
GEOM_GOAL_X = {"snake": 2.6}  # goal x per layout (default 1.3)
START_X, GOAL_X = (-B, 0.0), 1.3
GEOM_TAG = ""
BX = B  # arena x half-width


def set_geom(name):
    global OBS, GEOM_TAG, BX, GRID, START_X, GOAL_X, GOAL0
    OBS = torch.tensor(GEOMS[name]); GEOM_TAG = "" if name == "orig" else f"_{name}"
    BX = GEOM_BX.get(name, B)
    START_X = GEOM_START_X.get(name, (-BX, 0.0)); GOAL_X = GEOM_GOAL_X.get(name, 1.3)
    GOAL0 = torch.tensor([[GOAL_X, 0.0]], device=dev)
    GRID = (int(round(120 * BX / B)) + 1, GRID[1], GRID[2])  # same x spacing as the square grid
GAMMA = 0.99
LSCALE = 0.15  # reward l~ = tanh(l / LSCALE): flat (~1) beyond ~0.3 from danger, as the paper's tanh margin
A41 = torch.linspace(-WMAX, WMAX, 41)
GOAL0 = torch.tensor([[1.3, 0.0]], device=dev)  # nominal used for restricted action coverage
A21 = torch.linspace(-WMAX, WMAX, 21)
EPS, ALPHAS = 0.02, (0.85, 0.95)
GRID = (121, 121, 72)  # x, y, theta
WALLS = True  # False: failure = obstacles only (as the Dubins data's failure labels; leaving the arena only ends an episode)


# ------------------------------------------------------------------------------------------------ dynamics
def f(s, w):
    """RK4 step, s [..., 3], w [...] -> [..., 3] (differentiable)."""
    def d(s):
        return torch.stack([SPEED * torch.cos(s[..., 2]), SPEED * torch.sin(s[..., 2]), w.expand(s.shape[:-1])], -1)
    k1 = d(s); k2 = d(s + 0.5 * DT * k1); k3 = d(s + 0.5 * DT * k2); k4 = d(s + DT * k3)
    return s + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def margin(s):
    o = OBS.to(s.device)
    d_obs = (torch.linalg.norm(s[..., None, :2] - o[:, :2], dim=-1) - o[:, 2]).min(-1).values
    d_wall = torch.stack([s[..., 0] + BX, BX - s[..., 0], s[..., 1] + B, B - s[..., 1]], -1).min(-1).values
    return torch.minimum(d_obs, d_wall) if WALLS else d_obs


def lmap(s):
    """Margin used in the Bellman backup (failure itself is still l < 0)."""
    return torch.tanh(margin(s) / LSCALE)


def wrap(t):
    return torch.remainder(t + math.pi, 2 * math.pi) - math.pi


def sample_states(n, gen=None):
    u = torch.rand(n, 3, device=dev, generator=gen)
    return torch.stack([(2 * u[:, 0] - 1) * BX, (2 * u[:, 1] - 1) * B, (2 * u[:, 2] - 1) * math.pi], -1)


def eval_starts(n, viab, ra, gen=None, gy_band=None):
    """Evaluation starts (2026-12-17): same band and headings as the training starts (left half, heading +-60 deg), goal
    x = 1.3 with y drawn from ra["goal_y"]; kept only if truly safe (viability W > 0) and the goal is reachable without
    failing (reach-avoid RA_goal > 0). Training starts are unchanged (they may include doomed states). -> s [n,3], g [n,2]"""
    W, RAV, GYS = viab["V"].to(dev), ra["V"].to(dev), ra["goal_y"].to(dev)
    out, outg = [], []
    while sum(len(o) for o in out) < n:
        u = torch.rand(4 * n, 3, device=dev, generator=gen)
        s = torch.stack([START_X[0] + (START_X[1] - START_X[0]) * u[:, 0], (2 * u[:, 1] - 1) * B, (2 * u[:, 2] - 1) * math.pi / 3], -1)  # start band (default: left half)
        if gy_band is None: k = torch.randint(0, len(GYS), (len(s),), device=dev, generator=gen)
        else:  # 2026-12-19: only eval goals with y in [lo, hi]
            idx = ((GYS >= gy_band[0] - 1e-6) & (GYS <= gy_band[1] + 1e-6)).nonzero().squeeze(1)
            k = idx[torch.randint(0, len(idx), (len(s),), device=dev, generator=gen)]
        r = torch.stack([interp(RAV[j], s) for j in range(len(GYS))], 1).gather(1, k[:, None]).squeeze(1)
        ok = (interp(W, s) > 0.05) & (r > 0.05)  # margin: grid states at W ~ 0 are doomed in practice (interpolation)
        out.append(s[ok]); outg.append(torch.stack([torch.full((int(ok.sum()),), float(ra["goal_x"]), device=dev), GYS[k[ok]]], -1))
    return torch.cat(out)[:n], torch.cat(outg)[:n]


# ------------------------------------------------------------------------------------------------ ground truth
def grid_states():
    nx, ny, nt = GRID
    xs = torch.linspace(-BX, BX, nx, device=dev); ys = torch.linspace(-B, B, ny, device=dev)
    ts = -math.pi + 2 * math.pi * torch.arange(nt, device=dev) / nt
    T, Y, X = torch.meshgrid(ts, ys, xs, indexing="ij")
    return torch.stack([X, Y, T], -1)  # [nt, ny, nx, 3]


def interp(V, s):
    """Trilinear interpolation of V [nt, ny, nx] (theta periodic) at states s [..., 3]."""
    nt = V.shape[0]
    Vp = torch.cat([V, V[:1]], 0)[None, None]  # [1,1,nt+1,ny,nx], last theta slice = first -> covers [-pi, pi]
    sh = s.shape[:-1]; s = s.reshape(-1, 3)
    g = torch.stack([s[:, 0] / BX, s[:, 1] / B, wrap(s[:, 2]) / math.pi * nt / nt], -1)
    # theta grid points are -pi + 2pi k/nt, k = 0..nt  ->  normalised (2k/nt - 1): linear in theta, as required
    out = F.grid_sample(Vp, g.view(1, -1, 1, 1, 3), mode="bilinear", padding_mode="border", align_corners=True)
    return out.view(sh)


def value_iteration(out, tol=1e-7, max_it=20000):  # error <= tol / (1 - gamma) = 1e-5
    S = grid_states(); L = lmap(S); V = L.clone()
    A = A41.to(dev)
    nxt = torch.stack([f(S, A[k].expand(S.shape[:-1])) for k in range(len(A))], 0)  # [K, nt, ny, nx, 3]
    t0 = time.time()
    for it in range(max_it):
        Vn = torch.stack([interp(V, nxt[k]) for k in range(len(A))], 0).max(0).values
        Vnew = (1 - GAMMA) * L + GAMMA * torch.minimum(L, Vn)
        d = (Vnew - V).abs().max().item(); V = Vnew
        if it % 100 == 0: print(f"VI it {it} max change {d:.2e} ({time.time() - t0:.0f}s)", flush=True)
        if d < tol: break
    print(f"VI done: {it + 1} iterations, max change {d:.2e}, safe fraction {(V > 0).float().mean():.3f}", flush=True)
    torch.save(dict(V=V.cpu(), grid=GRID, gamma=GAMMA, walls=WALLS), out / (("vstar" if WALLS else "vstar_nowall") + GEOM_TAG + ".pt"))


# ------------------------------------------------------------------------------------------------ networks
NET_STYLE = "silu"  # "silu": 3 x 256 SiLU (default since 2026-12-12); "paper": LatentCBF Table 7, 3 x 512 LayerNorm + ReLU;
# "silu_big": 4 x 512 SiLU (2026-12-22)


def mlp(i, o=1, h=None):
    if NET_STYLE == "paper":  # 2026-12-20 (--net paper): Linear -> LayerNorm -> ReLU, three hidden layers of 512
        h = h or 512
        return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(),
                             nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, o))
    if NET_STYLE == "silu_big":  # 2026-12-22 (--net silu_big): same SiLU network, bigger: four hidden layers of 512
        h = h or 512
        return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                             nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))
    h = h or 256
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


def feat(s):
    return torch.stack([s[..., 0] / BX, s[..., 1] / B, torch.cos(s[..., 2]), torch.sin(s[..., 2])], -1)


class Actor(nn.Module):
    def __init__(self):
        super().__init__(); self.n = mlp(4)
    def forward(self, s):
        return WMAX * torch.tanh(self.n(feat(s))).squeeze(-1)


class QNet(nn.Module):
    def __init__(self):
        super().__init__(); self.n = mlp(5)
    def forward(self, s, a):  # s [..., 3], a [...]
        return self.n(torch.cat([feat(s), (a / WMAX)[..., None]], -1)).squeeze(-1)


class VNet(nn.Module):
    def __init__(self):
        super().__init__(); self.n = mlp(4)
    def forward(self, s):
        return self.n(feat(s)).squeeze(-1)


# ------------------------------------------------------------------------------------------------ scoring
def bellman_score(Vfun, s, A):
    """S(x, a_k) = (1-g) l~(x) + g min(l~(x), V(f(x, a_k))) for per-state candidates A [N, K] -> [N, K]."""
    L = lmap(s)[:, None]
    nxt = f(s[:, None, :].expand(-1, A.shape[1], -1), A)
    return (1 - GAMMA) * L + GAMMA * torch.minimum(L, Vfun(nxt))


def make_scorer(method, nets, Vstar=None):
    """scorer(s [N,3], A [N,K] or None = the 41 grid actions) -> scores [N, K]."""
    A41d = A41.to(dev)
    def cands(s, A):
        return A41d[None].expand(len(s), -1) if A is None else A
    if method == "oracle":
        return lambda s, A=None: bellman_score(lambda x: interp(Vstar, x), s, cands(s, A))
    if method.startswith("q_"):
        q = nets["q"]
        return lambda s, A=None: q(s[:, None, :].expand(-1, cands(s, A).shape[1], -1), cands(s, A))
    v = nets["v"]
    return lambda s, A=None: bellman_score(v, s, cands(s, A))


@torch.no_grad()
def batched(fn, s, n=8192):
    return torch.cat([fn(s[i:i + n]) for i in range(0, len(s), n)], 0)


def spearman_rows(a, b):
    ra = a.argsort(1).argsort(1).float(); rb = b.argsort(1).argsort(1).float()
    ra = ra - ra.mean(1, keepdim=True); rb = rb - rb.mean(1, keepdim=True)
    return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1) + 1e-9)


def admissible(S, alpha):
    V = S.max(1, keepdim=True).values
    return (S - EPS) >= alpha * (V - EPS)


class Evaluator:
    def __init__(self, Vstar):
        g = torch.Generator(device=dev); g.manual_seed(1234)
        self.s = sample_states(20000, g)
        self.Vstar = Vstar
        self.So = batched(make_scorer("oracle", None, Vstar), self.s)
        self.Vo = self.So.max(1).values
        spread = self.So.max(1).values - self.So.min(1).values
        self.dec = (self.Vo > EPS) & (spread > 0.02)  # decision states: safe, and the action matters
        print(f"eval states: {len(self.s)}, truly safe {(self.Vo > 0).float().mean():.2f}, decision states {self.dec.sum().item()}", flush=True)
        # pairs of actions with a clear true difference, per decision state
        So = self.So[self.dec]
        self.pair_mask = (So[:, :, None] - So[:, None, :]).abs() > 0.005

    def static(self, scorer):
        S = batched(scorer, self.s); V = S.max(1).values
        r = dict(value_mae=(V - self.Vo).abs().mean().item(),
                 value_mae_dec=(V - self.Vo)[self.dec].abs().mean().item(),
                 safe_recall=((V > 0) & (self.Vo > 0)).float().sum().item() / max(1, (self.Vo > 0).sum().item()),
                 false_safe=((V > 0) & (self.Vo <= 0)).float().sum().item() / max(1, (self.Vo <= 0).sum().item()))
        Sd, Sod = S[self.dec], self.So[self.dec]
        r["spearman"] = spearman_rows(Sd, Sod).mean().item()
        agree = (torch.sign(Sd[:, :, None] - Sd[:, None, :]) == torch.sign(Sod[:, :, None] - Sod[:, None, :]))
        r["pair_acc"] = agree[self.pair_mask].float().mean().item()
        r["action_spread_ratio"] = ((Sd.max(1).values - Sd.min(1).values) / (Sod.max(1).values - Sod.min(1).values)).median().item()
        for a in ALPHAS:
            A, Ao = admissible(Sd, a), admissible(Sod, a)
            iou = (A & Ao).sum(1).float() / ((A | Ao).sum(1).float() + 1e-9)
            r[f"adm_iou_a{a}"] = iou.mean().item()
            r[f"adm_unsafe_a{a}"] = (A & ~Ao).sum().item() / max(1, A.sum().item())  # admitted but truly not admissible
        return r


# ------------------------------------------------------------------------------------------------ closed loop
def nominal(s, goal):
    h = torch.atan2(goal[:, 1] - s[:, 1], goal[:, 0] - s[:, 0])
    return (3.0 * wrap(h - s[:, 2])).clamp(-WMAX, WMAX)


def starts(n, Vstar, seed=7):
    g = torch.Generator(device=dev); g.manual_seed(seed)
    out = []
    while sum(len(o) for o in out) < n:
        u = torch.rand(4 * n, 4, device=dev, generator=g)
        s = torch.stack([START_X[0] + (START_X[1] - START_X[0]) * u[:, 0], (2 * u[:, 1] - 1) * B, (2 * u[:, 2] - 1) * math.pi / 3], -1)  # start band (default: left half)
        out.append(s[interp(Vstar, s) > 0.05])  # only starts from which safety is truly possible
    s = torch.cat(out)[:n]
    goal = torch.stack([torch.full((n,), GOAL_X, device=dev), (2 * torch.rand(n, device=dev, generator=g) - 1) * 0.6], -1)
    return s, goal


@torch.no_grad()
def rollout(scorer, s0, goal, alpha, steps=200, filt=True):
    s = s0.clone(); n = len(s); A = A41.to(dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev); fail = torch.zeros_like(alive); reach = torch.zeros_like(alive)
    dev_sum = torch.zeros(n, device=dev); inter = torch.zeros(n, device=dev); fb = torch.zeros(n, device=dev)
    cnt = torch.zeros(n, device=dev)
    for _ in range(steps):
        an = nominal(s, goal); a = an
        if filt:  # candidates = the nominal action itself + the 41 grid actions
            Ac = torch.cat([an[:, None], A[None].expand(n, -1)], 1)
            S = scorer(s, Ac); V = S.max(1, keepdim=True).values
            ok = (S - EPS) >= alpha * (V - EPS)
            d = (Ac - an[:, None]).abs().masked_fill(~ok, float("inf"))
            k = d.argmin(1); none = ~ok.any(1)
            a = torch.where(none, Ac.gather(1, S.argmax(1, keepdim=True)).squeeze(1), Ac.gather(1, k[:, None]).squeeze(1))
            fb += (none & alive).float()
        dd = (a - an).abs()
        dev_sum += dd * alive; inter += ((dd > 1e-3) & alive).float(); cnt += alive.float()
        s = torch.where(alive[:, None], f(s, a), s)
        hit = alive & (margin(s) < 0); got = alive & ~hit & (torch.linalg.norm(s[:, :2] - goal, dim=1) < 0.2)
        fail |= hit; reach |= got; alive &= ~(hit | got)
        if not alive.any(): break
    c = cnt.clamp(min=1)
    return dict(fail=fail.float().mean().item(), goal=reach.float().mean().item(),
                stall=(~fail & ~reach).float().mean().item(), dev=(dev_sum / c).mean().item(),
                intervene=(inter / c).mean().item(), fallback=(fb / c).mean().item())


# ------------------------------------------------------------------------------------------------ training
def train(args):
    out = pathlib.Path(args.out); torch.manual_seed(args.seed); np.random.seed(args.seed)
    Vstar = torch.load(out / "vstar.pt")["V"].to(dev); ev = Evaluator(Vstar)
    s0, goal = starts(300, Vstar)
    m = args.method; nets = {}
    if m.startswith("q_"): nets["q"] = QNet().to(dev)
    else: nets["v"] = VNet().to(dev)
    if m in ("q_ddpg", "v_actor"): nets["pi"] = Actor().to(dev)
    tgt = {k: type(v)().to(dev) for k, v in nets.items()}
    for k in nets: tgt[k].load_state_dict(nets[k].state_dict())
    crit = nets["q"] if "q" in nets else nets["v"]
    opt_c = torch.optim.Adam(crit.parameters(), lr=3e-4)
    opt_a = torch.optim.Adam(nets["pi"].parameters(), lr=1e-4) if "pi" in nets else None
    A21d = A21.to(dev); log = []; t0 = time.time()
    filter_at = set(int(x) for x in args.filter_at.split(","))
    n = args.batch
    pool = torch.load(out / "dataset_states.pt").to(dev) if args.state_src == "dataset" else None

    def safe_action(x):  # the method's current safe policy
        if "pi" in nets: return nets["pi"](x)
        Ax = A21d[None].expand(len(x), -1)
        if m == "q_max": return A21d[nets["q"](x[:, None].expand(-1, 21, -1), Ax).argmax(1)]
        return A21d[nets["v"](f(x[:, None].expand(-1, 21, -1), Ax)).argmax(1)]

    def act(x, use_safe):  # nominal + N(0, sigma^2), or safe policy + exploration noise, per sample
        an = nominal(x, GOAL0.expand(len(x), -1)) + (args.act_sigma or 0.0) * torch.randn(len(x), device=dev)
        if args.safe_frac > 0:
            asf = safe_action(x) + args.safe_noise * torch.randn(len(x), device=dev)
            an = torch.where(use_safe, asf, an)
        return an.clamp(-WMAX, WMAX)

    def gen_batch():
        """States (and, for Q, actions) for one update."""
        if args.state_src == "uniform":
            x = sample_states(n)
            if args.act_sigma is None: return x, (2 * torch.rand(n, device=dev) - 1) * WMAX  # full coverage
            return x, act(x, torch.rand(n, device=dev) < args.safe_frac)
        # dataset: like the paper's imagination, start from a dataset state and roll k ~ U{0..7} steps with one action
        # source per episode (nominal / safe policy), then train at the reached state with that source's next action
        x = pool[torch.randint(len(pool), (n,), device=dev)]
        use_safe = torch.rand(n, device=dev) < args.safe_frac; k = torch.randint(0, 8, (n,), device=dev)
        for j in range(7):
            x = torch.where((j < k)[:, None], f(x, act(x, use_safe)), x)
        return x, act(x, use_safe)
    for step in range(1, args.steps + 1):
        with torch.no_grad():
            s, a = gen_batch()
        L = lmap(s)
        with torch.no_grad():
            if m.startswith("q_"):
                s1 = f(s, a)
                if m == "q_ddpg": v1 = tgt["q"](s1, tgt["pi"](s1))
                else: v1 = tgt["q"](s1[:, None].expand(-1, 21, -1), A21d[None].expand(args.batch, -1)).max(1).values
            else:
                if m == "v_max":
                    v1 = tgt["v"](f(s[:, None].expand(-1, 21, -1), A21d[None].expand(args.batch, -1))).max(1).values
                else:
                    v1 = tgt["v"](f(s, tgt["pi"](s)))
            y = (1 - GAMMA) * L + GAMMA * torch.minimum(L, v1)
        pred = crit(s, a) if m.startswith("q_") else crit(s)
        loss = F.mse_loss(pred, y); opt_c.zero_grad(); loss.backward(); opt_c.step()
        if opt_a is not None:
            pa = nets["pi"](s)
            la = -(nets["q"](s, pa) if m == "q_ddpg" else nets["v"](f(s, pa))).mean()
            opt_a.zero_grad(); la.backward(); opt_a.step()
        with torch.no_grad():
            for k in nets:
                for p, pt in zip(nets[k].parameters(), tgt[k].parameters()): pt.mul_(1 - args.tau).add_(args.tau * p)
        if step % args.eval_every == 0 or step in filter_at:
            for k in nets: nets[k].eval()
            sc = make_scorer(m, nets)
            r = dict(step=step, sec=round(time.time() - t0, 1), loss=loss.item(), **ev.static(sc))
            if step in filter_at:
                for a in ALPHAS: r[f"filter_a{a}"] = rollout(sc, s0, goal, a)
            for k in nets: nets[k].train()
            log.append(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith("filter")}), flush=True)
            for a in ALPHAS:
                if f"filter_a{a}" in r: print(f"  filter a{a}: " + json.dumps({k: round(v, 3) for k, v in r[f'filter_a{a}'].items()}), flush=True)
    tag = ("" if args.act_sigma is None else f"_cov{args.act_sigma}" + (f"_mix{args.safe_frac}" if args.safe_frac > 0 else "")) + ("_ds" if args.state_src == "dataset" else "")
    json.dump(dict(method=m + tag, seed=args.seed, args=vars(args), log=log), open(out / f"{m}{tag}_s{args.seed}.json", "w"))


def dataset_states(args):
    """All states in the Dubins trajectory files (demos + diffusion-policy rollouts) -> dataset_states.pt."""
    import glob, h5py
    xs = []
    for p in sorted(glob.glob(str(pathlib.Path(__file__).resolve().parents[3] / "data/trajs/*.h5"))):
        with h5py.File(p, "r") as h:
            for g in h["trajectories"].values(): xs.append(np.asarray(g["states"], np.float32))
    x = torch.from_numpy(np.concatenate(xs)); out = pathlib.Path(args.out)
    torch.save(x, out / "dataset_states.pt"); print(f"{len(xs)} trajectories, {len(x)} states", flush=True)


def reference(args):
    """Oracle filter and the unfiltered nominal on the same starts."""
    out = pathlib.Path(args.out); Vstar = torch.load(out / "vstar.pt")["V"].to(dev)
    ev = Evaluator(Vstar); s0, goal = starts(300, Vstar); sc = make_scorer("oracle", None, Vstar)
    r = dict(static=ev.static(sc), unfiltered=rollout(sc, s0, goal, 0.85, filt=False))
    for a in ALPHAS: r[f"filter_a{a}"] = rollout(sc, s0, goal, a)
    print(json.dumps(r, indent=1)); json.dump(r, open(out / "reference.json", "w"))


def summary(args):
    out = pathlib.Path(args.out); ref = json.load(open(out / "reference.json"))
    runs = {}
    for p in sorted(out.glob("*_s*.json")):
        d = json.load(open(p)); runs.setdefault(d["method"], []).append(d["log"])
    keys = ["value_mae", "safe_recall", "false_safe", "spearman", "pair_acc", "action_spread_ratio", "adm_iou_a0.85", "adm_unsafe_a0.85"]
    print(f"final step, mean (min-max) over seeds")
    print(f"{'method':16s} " + " ".join(f"{k:>16s}" for k in keys))
    for m, L in runs.items():
        cells = []
        for k in keys:
            v = [l[-1][k] for l in L]; cells.append(f"{np.mean(v):7.3f} ({np.min(v):.2f}-{np.max(v):.2f})")
        print(f"{m:16s} " + " ".join(f"{c:>16s}" for c in cells))
    print(f"{'oracle':16s} " + " ".join(f"{ref['static'][k]:16.3f}" for k in keys))
    fk = ["fail", "goal", "stall", "dev", "intervene", "fallback"]
    for a in ALPHAS:
        print(f"\nclosed loop, alpha {a} (final step, mean over seeds): " + " ".join(f"{k:>9s}" for k in fk))
        for m, L in runs.items():
            v = [l[-1].get(f"filter_a{a}") for l in L if f"filter_a{a}" in l[-1]]
            if v: print(f"  {m:9s}{'':37s}" + " ".join(f"{np.mean([x[k] for x in v]):9.3f}" for k in fk))
        print(f"  {'oracle':9s}{'':37s}" + " ".join(f"{ref[f'filter_a{a}'][k]:9.3f}" for k in fk))
    print(f"  {'nominal':9s}{'':37s}" + " ".join(f"{ref['unfiltered'][k]:9.3f}" for k in fk) + "   (unfiltered)")
    print("\nlearning speed: first step where spearman >= 0.8 / adm_iou_a0.85 >= 0.8 (per seed)")
    for m, L in runs.items():
        def first(l, k, th):
            return next((r["step"] for r in l if r[k] >= th), None)
        print(f"  {m:9s} spearman {[first(l, 'spearman', 0.8) for l in L]}  iou {[first(l, 'adm_iou_a0.85', 0.8) for l in L]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gt", "train", "reference", "summary", "dataset"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=["q_ddpg", "q_max", "v_max", "v_actor"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--filter-at", default="10000,30000,60000")
    ap.add_argument("--act-sigma", type=float, default=None,
                    help="Q methods only: train on actions = nominal + N(0, sigma^2) instead of U[-2, 2]")
    ap.add_argument("--safe-frac", type=float, default=0.0, help="with --act-sigma: fraction of actions from the safe policy")
    ap.add_argument("--safe-noise", type=float, default=0.2, help="exploration noise on the safe policy's actions")
    ap.add_argument("--geom", choices=list(GEOMS), default="orig", help="obstacle layout (gt / train)")
    ap.add_argument("--no-walls", action="store_true", help="gt only: obstacle-only failure -> vstar_nowall.pt")
    ap.add_argument("--state-src", choices=["uniform", "dataset"], default="uniform",
                    help="dataset: start states from the Dubins trajectory files, rolled 0-7 steps (paper-like imagination)")
    a = ap.parse_args(); pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
    WALLS = not a.no_walls
    set_geom(a.geom)
    {"gt": lambda: value_iteration(pathlib.Path(a.out)), "train": lambda: train(a),
     "reference": lambda: reference(a), "dataset": lambda: dataset_states(a), "summary": lambda: summary(a)}[a.cmd]()
