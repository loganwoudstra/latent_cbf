"""Filter-aware task RL on Dubins, state space (2026-12-15/16).
  v0 (--model true):    the exact dynamics f are the "world model".
  v1 (--model learned): an MLP dynamics model f^ trained online on the real transitions (replay + offline data)
                        replaces f everywhere except the real environment: safety backup and rollouts, pi_safe's
                        gradient, the filter's one-step scores (also at evaluation), and the task imagination.

Learns two things together (design agreed 2026-12-15, see logs/paper_deviations.md):
  safety side (independent of the task policy):
    V_s(x)      separate state value, candidate-max discounted HJ avoid backup through the dynamics
    S(x, a)   = (1-g) l~(x) + g min(l~(x), V_s(f(x, a)))          (one-step safety score = Q_s)
    pi_safe(x)  maximises S(x, pi_safe(x)) (gradient through the dynamics)
  filter (CBF, same everywhere: real collection, imagination, evaluation):
    candidates a_i = a + t_i (pi_safe(x) - a), t in {0, .1, .., 1}, plus fixed turn rates; S* = max_i S(x, a_i)
    admissible: S(x, a_i) - eps >= alpha (S* - eps); execute the admissible one closest to a, else the best (alpha 0.95)
  task side (trained THROUGH the filter, in imagination):
    a = pi_task(x, goal); a_exec = (1 - t*) a + t* pi_safe(x)  (t* fixed -> gradient (1 - t*) to a)
    reward = progress to goal + goal bonus - failure penalty + r_cbf (CBF-RL, Yang et al. 2025, arXiv 2510.14959):
    r_cbf  = min(rho / kappa, 0) + exp(-|a - a_exec|^2 / sigma^2) - 1,   rho = S(x, a) - eps - alpha (S* - eps)
    lambda-returns over H imagined steps, actor gradient through the dynamics (Dreamer-style), task critic V_t.
  schedule: warm-up (random data, safety only), then iterations of
    collect real episodes (pi_task + noise -> filter -> env) -> safety phase -> refresh filter copy -> task phase.

Variants (--train-filter / --cbf-reward): none/none, filter only, reward only, dual (filter + r_cbf).
Every policy is evaluated with and without the runtime filter; the safety side against the grid value V*.

  python scripts/dubins_filter_rl.py --out DIR --train-filter 1 --cbf-reward 1 --seed 0
"""
import argparse, copy, json, math, pathlib, sys, time
import torch, torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dubins_state_vq as D  # dynamics f, margin, lmap, grid interpolation, nets, oracle evaluator

dev = D.dev
GOAL_R = 0.2
T_LINE = torch.linspace(0, 1, 11, device=dev)
A_FIXED = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device=dev)  # extra candidates beyond the line (turn rates)


# ------------------------------------------------------------------------------------------------ task networks
def tfeat(s, g):
    return torch.cat([D.feat(s), g / D.B], -1)


class TaskActor(nn.Module):
    def __init__(self):
        super().__init__(); self.n = D.mlp(6)
    def forward(self, s, g):
        return D.WMAX * torch.tanh(self.n(tfeat(s, g))).squeeze(-1)


class StochAdv(nn.Module):
    """--stoch-adv (2026-12-22): stochastic adversary, tanh-squashed Gaussian over the turn rate. forward samples an action;
    sample_logp also returns its log-probability (for the policy gradient)."""
    def __init__(self):
        super().__init__(); self.n = D.mlp(6, 2)
    def dist(self, s, g):
        o = self.n(tfeat(s, g)); return o[..., 0], o[..., 1].clamp(-5.0, 1.0)
    def sample_logp(self, s, g, noise=None):
        mu, ls = self.dist(s, g); u = mu + ls.exp() * (torch.randn_like(mu) if noise is None else noise)
        logp = (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi)
                - torch.log(D.WMAX * (1 - torch.tanh(u) ** 2) + 1e-6))
        return D.WMAX * torch.tanh(u), logp
    def forward(self, s, g, noise=None):
        with torch.no_grad(): return self.sample_logp(s, g, noise)[0]


def pink_noise(n, T, device):
    """--adv-pink (2026-12-22): n unit-variance pink (1/f power) sequences of length T (Eberhard et al., ICLR 2023)."""
    f = torch.fft.rfft(torch.randn(n, T, device=device))
    fr = torch.fft.rfftfreq(T, device=device); sc = torch.zeros_like(fr); sc[1:] = fr[1:] ** -0.5
    x = torch.fft.irfft(f * sc, n=T)
    return (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp(min=1e-6)


class TaskCritic(nn.Module):
    def __init__(self):
        super().__init__(); self.n = D.mlp(6)
    def forward(self, s, g):
        return self.n(tfeat(s, g)).squeeze(-1)


class CappedV(nn.Module):
    """--cap-v (2026-12-20): min(V(x), l~(x)). The true safety value never exceeds the margin, so the cap only removes
    provably wrong optimism (it never moves V away from V*)."""
    def __init__(self, inner):
        super().__init__(); self.inner = inner
    def forward(self, s):
        return torch.minimum(self.inner(s), D.lmap(s))


MARGIN_INIT_BIAS = -4.0  # --margin-init-bias: start of the margin correction, c = softplus(bias) (-4: c ~ 0.02; 0: c ~ 0.69)


class MarginV(D.VNet):
    """--v-param margin (2026-12-20): V(x) = l~(x) - c(x), c = softplus(MLP) >= 0. The true safety value never exceeds
    the margin, so this structure only excludes impossible (optimistic) outputs; the network learns the non-negative
    'dynamics correction' c. The last layer starts at bias -4 (c ~ 0.02), so V starts at the margin, not below it."""
    def __init__(self):
        super().__init__()
        last = [m for m in self.n.modules() if isinstance(m, nn.Linear)][-1]
        with torch.no_grad():
            last.weight.mul_(0.1); last.bias.fill_(MARGIN_INIT_BIAS)

    def forward(self, s):
        return D.lmap(s) - torch.nn.functional.softplus(self.n(D.feat(s)).squeeze(-1))


class MarginTaskCritic(TaskCritic):
    """--adv-v-param margin (2026-12-20): the adversary's critic as V_adv(x) = l~(x) - softplus(net) (its true value is also
    <= the margin); same structure and near-margin start (last-layer bias -4) as MarginV."""
    def __init__(self):
        super().__init__()
        last = [m for m in self.n.modules() if isinstance(m, nn.Linear)][-1]
        with torch.no_grad():
            last.weight.mul_(0.1); last.bias.fill_(MARGIN_INIT_BIAS)

    def forward(self, s, g):
        return D.lmap(s) - torch.nn.functional.softplus(self.n(tfeat(s, g)).squeeze(-1))


class BoundedV(D.VNet):
    """V_s with output in [-1, 1] (the true discounted value of the tanh margin lies there): stops values at rarely
    visited states from drifting below -1 and dragging the min-backup down."""
    def forward(self, s):
        return torch.tanh(super().forward(s))


class Dyn(nn.Module):
    """f^(s, a) = s + DT * net(feat(s), a / WMAX) (position and heading increments)."""
    def __init__(self):
        super().__init__(); self.n = D.mlp(5, 3)
    def forward(self, s, a):
        a = a.expand(s.shape[:-1])
        return s + D.DT * self.n(torch.cat([D.feat(s), (a / D.WMAX)[..., None]], -1))


MODEL = None  # None: exact dynamics (v0); a Dyn: learned dynamics (v1)
EVAL_AT = set()
BOTH_SIDES = False  # set from --both-sides
ALL_HEADINGS = False  # --start-heading all: start headings uniform on the circle (default: +-60 deg around the goal direction)  # set from --eval-at
GOAL_Y = (-0.6, 0.6)  # --goal-band lo,hi: goal y range (training and eval), 2026-12-19
START_V = None  # --start-viab: starts must be truly viable (undiscounted safe set), not just discounted V* > 0.05


def fx(s, a):
    return D.f(s, a) if MODEL is None else MODEL(s, a)


# ------------------------------------------------------------------------------------------------ environment
def mirror_starts(s, gen=None):
    """BOTH_SIDES: mirror a random half of left-half starts to the right half (x -> -x, heading -> pi - heading), so
    episodes cross the obstacles in both directions and both sides of a narrow passage get visited. -> s, goal x"""
    gx = torch.full((len(s),), D.GOAL_X, device=s.device)
    if BOTH_SIDES:
        m = torch.rand(len(s), device=s.device, generator=gen) < 0.5
        s = s.clone(); s[m, 0] = -s[m, 0]; s[m, 2] = D.wrap(math.pi - s[m, 2]); gx[m] = -D.GOAL_X
    return s, gx


def reset(n, Vstar, gen=None):
    """Random starts on the left half (from which safety is truly possible), goal on the right (BOTH_SIDES: half the
    starts mirrored to the right half with the goal on the left)."""
    out, outg = [], []
    while sum(len(o) for o in out) < n:
        u = torch.rand(4 * n, 3, device=dev, generator=gen)
        s = torch.stack([D.START_X[0] + (D.START_X[1] - D.START_X[0]) * u[:, 0], (2 * u[:, 1] - 1) * D.B, (2 * u[:, 2] - 1) * math.pi / (1 if ALL_HEADINGS else 3)], -1)
        s, gx = mirror_starts(s, gen)
        ok = D.interp(Vstar, s) > 0.05 if START_V is None else D.interp(START_V, s) > 0.03
        out.append(s[ok]); outg.append(gx[ok])
    s = torch.cat(out)[:n]; gx = torch.cat(outg)[:n]
    g = torch.stack([gx, GOAL_Y[0] + (GOAL_Y[1] - GOAL_Y[0]) * torch.rand(n, device=dev, generator=gen)], -1)
    return s, g


def reset_goals(n, X=None):
    """Goals for sampled states X: on the right, or (BOTH_SIDES) on the side opposite X."""
    gx = torch.full((n,), D.GOAL_X, device=dev)
    if BOTH_SIDES and X is not None:
        gx = torch.where(X[:, 0] < 0, D.GOAL_X, -D.GOAL_X)
    return torch.stack([gx, GOAL_Y[0] + (GOAL_Y[1] - GOAL_Y[0]) * torch.rand(n, device=dev)], -1)


def step_outcome(s, s2, g):
    """progress reward in [-1, 1], failure and goal flags."""
    prog = (torch.linalg.norm(s[:, :2] - g, dim=1) - torch.linalg.norm(s2[:, :2] - g, dim=1)) / (D.SPEED * D.DT)
    fail = D.margin(s2) < 0
    reach = ~fail & (torch.linalg.norm(s2[:, :2] - g, dim=1) < GOAL_R)
    return prog, fail, reach


# ------------------------------------------------------------------------------------------------ filter
ABSORB = False  # --absorbing 1 (2026-12-20): a failed next state is final, valued at its own margin l~(x'), not V(x')


def score(V, s, A):
    """S(x, a_k) = (1-g) l~(x) + g min(l~(x), B(f(x, a_k))) through the model fx -> [N, K].
    B = V, or with ABSORB: B(x') = l~(x') where x' is a failure (l~ < 0), else V(x') (as the adversary's critic)."""
    L = D.lmap(s)[:, None]
    nxt = fx(s[:, None, :].expand(-1, A.shape[1], -1), A)
    Vn = V(nxt)
    if ABSORB:
        Ln = D.lmap(nxt); Vn = torch.where(Ln < 0, Ln, Vn)
    return (1 - D.GAMMA) * L + D.GAMMA * torch.minimum(L, Vn)


def cbf_filter(V, pis, s, a, alpha):
    """Candidates: the line a -> pi_safe(x) (11 points) + fixed turn rates. Execute the admissible candidate closest to
    a, else the best. -> a_exec, w = d a_exec / d a (1 - t on the line, 0 for a fixed action), S*, intervened.
    No gradients."""
    with torch.no_grad():
        ps = pis(s); n = len(a)
        Ac = torch.cat([a[:, None] + T_LINE[None] * (ps - a)[:, None], A_FIXED[None].expand(n, -1)], 1)
        W = torch.cat([(1 - T_LINE)[None].expand(n, -1), torch.zeros(n, len(A_FIXED), device=dev)], 1)
        S = score(V, s, Ac); Sstar = S.max(1).values
        ok = (S - D.EPS) >= alpha * (Sstar[:, None] - D.EPS)
        d = (Ac - a[:, None]).abs().masked_fill(~ok, float("inf"))
        k = torch.where(ok.any(1), d.argmin(1), S.argmax(1))
        a_ex = Ac.gather(1, k[:, None]).squeeze(1)
        return a_ex, W.gather(1, k[:, None]).squeeze(1), Sstar, ps, (a_ex - a).abs() > 1e-6


def r_cbf(V, s, a, a_exec, Sstar, alpha, kappa, sigma):
    """CBF-RL penalty; differentiable in a (V's parameters are not trained by this)."""
    rho = score(V, s, a[:, None])[:, 0] - D.EPS - alpha * (Sstar - D.EPS)
    return torch.clamp(rho / kappa, max=0.0) + torch.exp(-(a - a_exec) ** 2 / sigma ** 2) - 1.0


# ------------------------------------------------------------------------------------------------ replay
class Replay:
    """states + goals, and the real transition taken from each state (action, next state)."""
    def __init__(self, cap):
        self.s = torch.zeros(cap, 3, device=dev); self.g = torch.zeros(cap, 2, device=dev)
        self.a = torch.zeros(cap, device=dev); self.s2 = torch.zeros(cap, 3, device=dev)
        self.n = 0; self.i = 0; self.cap = cap
    def add(self, s, g, act, s2):
        k = len(s); idx = (self.i + torch.arange(k, device=dev)) % self.cap
        self.s[idx] = s; self.g[idx] = g; self.a[idx] = act; self.s2[idx] = s2
        self.i = (self.i + k) % self.cap; self.n = min(self.cap, self.n + k)
    def sample(self, k):
        j = torch.randint(0, self.n, (k,), device=dev); return self.s[j], self.g[j]
    def sample_tr(self, k):
        j = torch.randint(0, self.n, (k,), device=dev); return self.s[j], self.a[j], self.s2[j]


# ------------------------------------------------------------------------------------------------ offline data
@torch.no_grad()
def near_miss_data(n_ep, Vstar, ep_len=200, gen=None):
    """Recovery-RL-style offline pre-training data (scripted, no value function used): drive toward a random point on
    an obstacle or wall; at a random distance from it (0 - 0.8) turn hard to a random side for 10 - 60 steps, then
    hold random turn rates. Some episodes escape, some crash: the data contains near-misses, escapes and violations.
    -> transitions (s, goal, a, s') of each episode up to and including the step into its first failure."""
    s, _ = reset(n_ep, Vstar, gen)
    o = D.OBS.to(dev)
    k = torch.randint(0, 6, (n_ep,), device=dev, generator=gen)  # 0,1: obstacles; 2-5: walls
    tgt = torch.zeros(n_ep, 2, device=dev)
    tgt[k < 2] = o[k[k < 2], :2]
    u = 2 * torch.rand(n_ep, device=dev, generator=gen) - 1
    for w, (x, y) in enumerate([(D.BX, None), (-D.BX, None), (None, D.B), (None, -D.B)]):
        m = k == w + 2
        tgt[m, 0] = x if x is not None else u[m] * D.BX; tgt[m, 1] = y if y is not None else u[m] * D.B
    trig = 0.8 * torch.rand(n_ep, device=dev, generator=gen)
    side = torch.where(torch.rand(n_ep, device=dev, generator=gen) < 0.5, -1.0, 1.0) * D.WMAX
    hold = torch.randint(10, 61, (n_ep,), device=dev, generator=gen)
    phase = torch.zeros(n_ep, dtype=torch.long, device=dev); cnt = torch.zeros(n_ep, dtype=torch.long, device=dev)
    rnd = (2 * torch.rand(n_ep, device=dev, generator=gen) - 1) * D.WMAX
    alive = torch.ones(n_ep, dtype=torch.bool, device=dev); out, oa, o2 = [], [], []
    for _ in range(ep_len):
        head = torch.atan2(tgt[:, 1] - s[:, 1], tgt[:, 0] - s[:, 0])
        a_go = (3.0 * D.wrap(head - s[:, 2])).clamp(-D.WMAX, D.WMAX)
        phase = torch.where((phase == 0) & (D.margin(s) < trig), torch.ones_like(phase), phase)
        cnt = cnt + (phase == 1).long()
        phase = torch.where((phase == 1) & (cnt >= hold), torch.full_like(phase, 2), phase)
        new = torch.rand(n_ep, device=dev, generator=gen) < 0.05
        rnd = torch.where(new, (2 * torch.rand(n_ep, device=dev, generator=gen) - 1) * D.WMAX, rnd)
        act = torch.where(phase == 0, a_go, torch.where(phase == 1, side, rnd))
        s2 = D.f(s, act)
        out.append(s[alive]); oa.append(act[alive]); o2.append(s2[alive])  # transitions up to and into the failure
        alive &= ~(D.margin(s2) < 0); s = s2
        if not alive.any(): break
    X = torch.cat(out)
    return X, reset_goals(len(X), X), torch.cat(oa), torch.cat(o2)


# ------------------------------------------------------------------------------------------------ main
def main(a):
    global MODEL
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    tag = f"f{a.train_filter}_r{a.cbf_reward}" + (f"_{a.tag}" if a.tag else "") + f"_s{a.seed}"
    if a.model == "learned":
        MODEL = Dyn().to(dev); opt_m = torch.optim.Adam(MODEL.parameters(), lr=1e-3)
    Vstar = torch.load(pathlib.Path(a.vstar))["V"].to(dev)
    ev = D.Evaluator(Vstar)
    g_eval = torch.Generator(device=dev); g_eval.manual_seed(7)
    if a.eval_safe:  # evaluation starts: truly safe and goal reachable (training starts unchanged)
        _dv = pathlib.Path(a.vstar).parent
        s_eval, goal_eval = D.eval_starts(300, torch.load(_dv / f"viab{D.GEOM_TAG}.pt"), torch.load(_dv / f"ra{D.GEOM_TAG}.pt"), g_eval, GOAL_Y)
    else:
        s_eval, goal_eval = reset(300, Vstar, g_eval)

    Vs, pis = (MarginV() if a.v_param == "margin" else BoundedV() if a.v_bound else D.VNet()).to(dev), D.Actor().to(dev)
    Vs_t, pis_t = copy.deepcopy(Vs), copy.deepcopy(pis)       # targets for the safety backup
    Vf, pif = copy.deepcopy(Vs), copy.deepcopy(pis)           # filter copy used by collection / task / eval
    for m in (Vs_t, pis_t, Vf, pif):
        m.requires_grad_(False)
    pit, Vt = TaskActor().to(dev), TaskCritic().to(dev); Vt_t = copy.deepcopy(Vt).requires_grad_(False)
    opt_v = torch.optim.Adam(Vs.parameters(), lr=3e-4); opt_ps = torch.optim.Adam(pis.parameters(), lr=1e-4)
    opt_pt = torch.optim.Adam(pit.parameters(), lr=a.lr_actor); opt_vt = torch.optim.Adam(Vt.parameters(), lr=3e-4)
    A21 = D.A21.to(dev)
    if a.greedy_safe:  # 2026-12-21: pi_safe = argmax over the 21 turn rates of V_safe's one-step score (no trained actor)
        class GreedySafe(nn.Module):
            def __init__(self, getV):
                super().__init__(); self.getV = getV  # a getter, not a submodule (keeps V out of parameters / polyak)
            def forward(self, s):
                return A21[score(self.getV(), s, A21[None].expand(len(s), -1)).argmax(1)]
        pis, pis_t, pif = GreedySafe(lambda: Vs), GreedySafe(lambda: Vs_t), GreedySafe(lambda: Vf)
        opt_ps = None
    rb = Replay(a.replay)
    adv_rb = Replay(a.adv_replay) if (a.adv_rounds or a.bust_collects) else None  # adversary / control data (2026-12-19)
    off = None
    crash_rb = Replay(a.crash_cap) if a.crash_frac > 0 else None
    # --reset-pool trace / trace_ens (2026-12-26): the last --crash-k real states before each observed crash (reset candidates)
    trace_rb = Replay(a.trace_cap) if a.reset_pool in ("trace", "trace_ens") else None  # --crash-frac (2026-12-22): states shortly before real crashes
    if a.offline_eps:
        Xo, Go, Ao, X2o = near_miss_data(a.offline_eps, Vstar); off = Replay(len(Xo)); off.add(Xo, Go, Ao, X2o)
        vo = D.interp(Vstar, Xo)
        print(f"[{tag}] offline near-miss data: {a.offline_eps} episodes, {len(Xo)} transitions, "
              f"{(D.margin(X2o) < 0).sum().item()} into failure, truly safe {(vo > 0).float().mean():.2f}", flush=True)

    def sample_states_mix(k):
        """safety training states: a share from the offline data (kept forever, as Recovery RL's D_offline)."""
        parts = []
        if crash_rb is not None and crash_rb.n > 0:  # fixed share from the last --crash-k states before observed crashes
            kc = int(round(k * a.crash_frac)); parts.append(crash_rb.sample(kc)); k -= kc
        if adv_rb is not None and adv_rb.n > 0 and a.adv_frac > 0:  # share from the adversary / control data
            ka = int(round(k * a.adv_frac)); parts.append(adv_rb.sample(ka)); k -= ka
        if off is None: parts.append(rb.sample(k))
        else:
            ko = int(round(k * a.offline_frac)); parts += [off.sample(ko), rb.sample(k - ko)]
        return torch.cat([p_[0] for p_ in parts]), torch.cat([p_[1] for p_ in parts])

    # -------------------------------------------------------------------------------- dynamics model (v1)
    def model_update():
        k = a.batch
        if off is not None:
            ko = int(round(k * a.offline_frac)); x1, a1, y1 = off.sample_tr(ko); x2, a2, y2 = rb.sample_tr(k - ko)
            x, u, y = torch.cat([x1, x2]), torch.cat([a1, a2]), torch.cat([y1, y2])
        else:
            x, u, y = rb.sample_tr(k)
        d = (MODEL(x, u) - y) / D.DT; d = torch.cat([d[:, :2], D.wrap(d[:, 2:] * D.DT) / D.DT], 1)
        loss = (d ** 2).mean()
        opt_m.zero_grad(); loss.backward(); opt_m.step()
        return loss.item()

    @torch.no_grad()
    def model_metrics():
        """one-step error on visited transitions; 15-step open-loop position error of the task policy's actions
        (unfiltered) from the evaluation starts; failure detection: does the model say 'crash' when reality does."""
        if MODEL is None: return {}
        x, u, y = rb.sample_tr(20000)
        one = torch.linalg.norm(MODEL(x, u)[:, :2] - y[:, :2], dim=1)
        st, sm = s_eval.clone(), s_eval.clone(); err = []
        for _ in range(15):
            act = pit(st, goal_eval); st = D.f(st, act); sm = MODEL(sm, act)
            err.append(torch.linalg.norm(st[:, :2] - sm[:, :2], dim=1))
        x2 = MODEL(x, u); real_fail = D.margin(y) < 0; mod_fail = D.margin(x2) < 0
        return dict(one_step_pos_err=one.mean().item(), open15_pos_err=err[-1].mean().item(),
                    open8_pos_err=err[7].mean().item(),
                    fail_recall=(real_fail & mod_fail).sum().item() / max(1, real_fail.sum().item()),
                    false_fail=(~real_fail & mod_fail).sum().item() / max(1, (~real_fail).sum().item()))

    def polyak(tgt, src, tau):
        with torch.no_grad():
            for p, q in zip(tgt.parameters(), src.parameters()): p.lerp_(q, tau)

    # -------------------------------------------------------------------------------- real collection
    env_s, env_g = reset(a.n_env, Vstar); env_t = torch.zeros(a.n_env, device=dev); env_pf = torch.full((a.n_env,), -1.0, device=dev)
    stats = dict(steps=0, fails=0, goals=0, episodes=0)

    sticky_act = (2 * torch.rand(a.n_env, device=dev) - 1) * D.WMAX

    NOM_DP = {"on": False}  # the nominal is a diffusion policy (stochastic itself: no exploration noise)

    def post_fail(fail, pf):
        """--post-fail-steps K (2026-12-22): after a crash keep recording while the state is still failed, up to K steps
        (labelled failure states in the ordinary replay buffer); the crash counts once. pf: steps left (-1: not in a
        post-crash segment). -> (episode ends now, new crash, updated pf)."""
        in_pf = pf >= 0; new_fail = fail & ~in_pf
        if a.post_fail_steps <= 0: return new_fail, new_fail, pf
        pf = torch.where(in_pf, pf - 1, pf)
        pf = torch.where(new_fail, torch.full_like(pf, float(a.post_fail_steps)), pf)
        return in_pf & ((pf < 0) | ~fail), new_fail, pf

    @torch.no_grad()
    def collect(n_steps, random=False):
        nonlocal env_s, env_g, env_t, sticky_act, env_pf
        for _ in range(n_steps):
            if random and a.sticky:  # exploratory data: hold a random turn rate, resample with prob 0.05 per step
                new = torch.rand(a.n_env, device=dev) < 0.05
                sticky_act = torch.where(new, (2 * torch.rand(a.n_env, device=dev) - 1) * D.WMAX, sticky_act)
                act = sticky_act
            elif random:
                act = (2 * torch.rand(a.n_env, device=dev) - 1) * D.WMAX
            else:
                act = (pit(env_s, env_g) + (0.0 if NOM_DP["on"] else a.expl) * torch.randn(a.n_env, device=dev)).clamp(-D.WMAX, D.WMAX)
            if a.train_filter:
                act = cbf_filter(Vf, pif, env_s, act, a.alpha)[0]
            s2 = D.f(env_s, act)  # the real environment
            _, fail, reach = step_outcome(env_s, s2, env_g)
            rb.add(env_s, env_g, act, s2)
            term, fail, env_pf = post_fail(fail, env_pf); reach = reach & (env_pf < 0)
            env_t += 1
            if a.goal_continue:  # reaching the goal does not end the episode: new goal on the other side, keep driving
                done = term | (env_t >= a.ep_len)
                rg = reach & ~done
                if rg.any():
                    env_g = env_g.clone(); env_g[rg, 0] = -env_g[rg, 0]
                    env_g[rg, 1] = GOAL_Y[0] + (GOAL_Y[1] - GOAL_Y[0]) * torch.rand(int(rg.sum()), device=dev)
            else:
                done = term | reach | (env_t >= a.ep_len)
            stats["steps"] += a.n_env; stats["fails"] += int(fail.sum()); stats["goals"] += int(reach.sum())
            stats["episodes"] += int(done.sum())
            if done.any():
                ns, ng = reset(int(done.sum()), Vstar)
                s2 = s2.clone(); s2[done] = ns; env_g = env_g.clone(); env_g[done] = ng; env_t[done] = 0; env_pf[done] = -1
            env_s = s2

    # -------------------------------------------------------------------------------- safety update
    ROLL = {"pol": None}  # --no-nominal: the non-pi_safe half of V's rollouts (None: sticky random; else the adversary)
    A_ROLL = {}
    # --reset-pool (2026-12-26): real episodes restart, with prob --reset-frac, from a pool of replay states refreshed every
    # iteration (scored by: rarity / critic disagreement / failure traces / failure traces + V_safe-ensemble sign uncertainty)
    POOL = {"s": None, "g": None, "src": {}}
    RST = {"pool": 0, "start": 0, "deep": 0}  # resets since the last evaluation: from the pool / start band; pool resets past x = 0
    ENS = {"nets": None, "opt": None}
    if a.reset_pool == "trace_ens":  # K small margin-parameterized V heads regressing V_safe's own backup targets (bootstrap halves)
        ENS["nets"] = [nn.Sequential(nn.Linear(4, a.ens_hidden), nn.SiLU(), nn.Linear(a.ens_hidden, a.ens_hidden), nn.SiLU(),
                                     nn.Linear(a.ens_hidden, 1)).to(dev) for _ in range(a.ens_k)]
        ENS["opt"] = torch.optim.Adam([q for m_ in ENS["nets"] for q in m_.parameters()], lr=3e-4)

    def ens_pred(x):
        f_ = torch.stack([x[:, 0], x[:, 1], torch.cos(x[:, 2]), torch.sin(x[:, 2])], 1)
        return torch.stack([D.lmap(x) - torch.nn.functional.softplus(m_(f_)[:, 0]) for m_ in ENS["nets"]])  # [K, n]

    def ens_step(X, y):
        P_ = ens_pred(X); msk = (torch.rand_like(P_) < 0.5).float()
        l_ = (((P_ - y[None]) ** 2) * msk).sum() / msk.sum().clamp(min=1)
        ENS["opt"].zero_grad(); l_.backward(); ENS["opt"].step()

    @torch.no_grad()
    def ens_weight(x):
        """high where the heads straddle 0 (sign of V_safe uncertain): exp(-|mean| / std)."""
        P_ = ens_pred(x); return torch.exp(-P_.mean(0).abs() / (P_.std(0) + 1e-4))

    RAR = {"n": 0, "deep": 0, "failed": 0}  # --rarity-frac: rarity-picked starts since the last evaluation (past x = BX/2; failed)
    FLAG = {"want": 0, "got": 0, "it": 0}  # --flag-frac: flagged starts wanted / found since the last evaluation; current iteration

    def flag_share():
        """--flag-frac, faded by --flag-fade a,b (2026-12-24): full share until a*conc_iters, linear to 0 at b*conc_iters."""
        if not a.flag_fade: return a.flag_frac
        fa, fb = (float(v) for v in a.flag_fade.split(","))
        t = FLAG["it"] / max(1, a.conc_iters)
        return a.flag_frac * min(1.0, max(0.0, (fb - t) / max(1e-9, fb - fa)))

    UNEAR = {"pool": None, "thr": None, "keep": None}

    @torch.no_grad()
    def unear_refresh():
        """--uniform-near-q (2026-12-27 location-vs-volume test): pool of uniform states kept only if their k-NN novelty vs
        replay is <= the q-quantile of replay states' own novelty, i.e. uniform spread restricted to the explored region."""
        if rb.n == 0: return
        nov_refresh()
        ref_nov = novelty(rb.s[torch.randint(0, rb.n, (8192,), device=dev)])
        thr = torch.quantile(ref_nov, a.uniform_near_q).item(); keep, tried = [], 0
        while sum(len(k) for k in keep) < a.unear_pool and tried < 50 * a.unear_pool:
            c = D.sample_states(65536); tried += len(c); keep.append(c[novelty(c) <= thr])
        P = torch.cat(keep)[:a.unear_pool]
        UNEAR.update(pool=P, thr=thr, keep=len(P) / max(1, tried))

    def uni_states(k):
        if a.uniform_near_q <= 0: return D.sample_states(k)
        if UNEAR["pool"] is None: unear_refresh()
        P = UNEAR["pool"]
        if P is None or len(P) == 0: return D.sample_states(k)
        return P[torch.randint(0, len(P), (k,), device=dev)]

    CEX = {"s": None, "attacks": 0, "crash_rate": None}

    @torch.no_grad()
    def oracle_attack():
        """--oracle-cex-frac (2026-12-27, ORACLE / ANALYSIS ONLY: uses the true value V*). Greedy attack on the current filter
        with the true dynamics: from --oracle-starts training starts, each step tries 21 turn rates, filters each, and takes
        the one whose filtered next state has the lowest V*. For every crashed episode, its last --oracle-k states before
        the crash (the approach to the point of no return) go into a counterexample buffer (newest first, --oracle-cap)."""
        n = a.oracle_starts; s, _ = reset(n, Vstar); props = torch.linspace(-D.WMAX, D.WMAX, 21, device=dev)
        alive = torch.ones(n, dtype=torch.bool, device=dev); hist = s[:, None].repeat(1, a.oracle_k, 1); got = []
        for _ in range(a.oracle_horizon):
            best_v = torch.full((n,), float("inf"), device=dev); best_x = s.clone()
            for k in range(21):
                ex = cbf_filter(Vf, pif, s, props[k].expand(n), a.alpha)[0]
                x2 = D.f(s, ex); v2 = D.interp(Vstar, x2); better = v2 < best_v
                best_v = torch.where(better, v2, best_v); best_x = torch.where(better[:, None], x2, best_x)
            hist = torch.cat([hist[:, 1:], s[:, None]], 1)
            s = torch.where(alive[:, None], best_x, s)
            crash = alive & (D.margin(s) < 0)
            if crash.any(): got.append(hist[crash].reshape(-1, 3))
            alive = alive & ~crash
            if not alive.any(): break
        CEX["attacks"] += 1; CEX["crash_rate"] = 1 - alive.float().mean().item()
        if got:
            new = torch.cat(got); new = new[D.margin(new) > 0]
            CEX["s"] = new if CEX["s"] is None else torch.cat([new, CEX["s"]])[:a.oracle_cap]

    def safety_update():
        if a.safety_states == "uniform":  # upper-bound coverage: states uniform over the arena
            X = D.sample_states(a.batch); G = reset_goals(a.batch, X)
            return safety_step(X, G)
        X, G = rollout_states()
        if a.uniform_frac > 0:  # 2026-12-22: a fixed share of V_safe's training states uniform over the arena (coverage)
            k = int(round(len(X) * a.uniform_frac)); Xu = uni_states(k)
            X = torch.cat([Xu, X[k:]]); G = torch.cat([reset_goals(k, Xu), G[k:]])
        if a.oracle_cex_frac > 0 and CEX["s"] is not None and len(CEX["s"]):  # oracle counterexamples, after the uniform share
            k0 = int(round(len(X) * a.uniform_frac)); kc = int(round(len(X) * a.oracle_cex_frac))
            Xc = CEX["s"][torch.randint(0, len(CEX["s"]), (kc,), device=dev)]
            X = torch.cat([X[:k0], Xc, X[k0 + kc:]]); G = torch.cat([G[:k0], reset_goals(kc, Xc), G[k0 + kc:]])
        return safety_step(X, G)

    @torch.no_grad()
    def train_state_mix():
        """2026-12-25 analysis (uses V*): composition of V's actual training states, as safety_update draws them (rollouts, plus
        --uniform-frac states). doomed_band: alive but V* in (-0.3, 0] (where false-safe errors live); near: |V*| < 0.1 alive."""
        X = []
        for _ in range(4):
            Xr = rollout_states()[0]
            if a.uniform_frac > 0:
                k = int(round(len(Xr) * a.uniform_frac)); Xr = torch.cat([uni_states(k), Xr[k:]])
            X.append(Xr)
        X = torch.cat(X); v = D.interp(Vstar, X); alive = D.margin(X) > 0
        return dict(crashed=(~alive).float().mean().item(), doomed_band=(alive & (v <= 0) & (v > -0.3)).float().mean().item(),
                    near=(alive & (v.abs() < 0.1)).float().mean().item(), past_mid=(X[:, 0] > 0).float().mean().item(),
                    doomed_band_past_mid=(alive & (v <= 0) & (v > -0.3) & (X[:, 0] > 0)).float().mean().item())

    def rollout_states():
        """V's training states: h_safe-step rollouts from sampled data states, actions mixed (see below). -> X, G"""
        s0, g0 = sample_states_mix(a.batch // a.h_safe)
        if a.flag_frac > 0 and "Va" in A_ROLL:  # --flag-frac (2026-12-23): a share of starts where V_adv expects to win
            kf = int(round(len(s0) * flag_share())); FLAG["want"] += kf
            if kf > 0:
                cs, cg = sample_states_mix(kf * a.flag_oversample)   # oversampled replay candidates, scored by the CURRENT critics
                with torch.no_grad():
                    fl = (Vs(cs) >= 0) & (A_ROLL["Va"](cs, G_ADV.expand(len(cs), -1)) < 0)
                idx = fl.nonzero().squeeze(1)[:kf]; nf = len(idx); FLAG["got"] += nf
                if nf > 0: s0 = torch.cat([cs[idx], s0[nf:]]); g0 = torch.cat([cg[idx], g0[nf:]])
        if a.rarity_frac > 0:  # --rarity-frac (2026-12-25): a share of starts drawn from replay with p ~ b(x)^alpha (k-NN novelty),
            kr = int(round(len(s0) * a.rarity_frac))      # spreading V's training over the explored region (data-driven 'uniform')
            if kr > 0:
                cs, cg = sample_states_mix(kr * a.rarity_oversample)
                with torch.no_grad():
                    w = novelty(cs).clamp(min=1e-6) ** a.rarity_alpha
                    if a.rarity_margin_floor is not None: w = w * (D.margin(cs) >= a.rarity_margin_floor).float()
                    if w.sum() <= 0: w = torch.ones_like(w)
                    idx = torch.multinomial(w, kr, replacement=True)
                RAR["n"] += kr; RAR["deep"] += int((cs[idx, 0] > D.BX / 2).sum()); RAR["failed"] += int((D.margin(cs[idx]) < 0).sum())
                s0 = torch.cat([cs[idx], s0[kr:]]); g0 = torch.cat([cg[idx], g0[kr:]])
        xs, x, gg = [], s0, g0
        r_hold = (2 * torch.rand(len(s0), device=dev) - 1) * D.WMAX  # with --sticky: one random turn rate per rollout
        u_traj = torch.rand(len(s0), device=dev)  # --rollout-mix traj: one policy per rollout (LatentCBF's 50/50 trajectories)
        mixs = (torch.rand(len(s0), device=dev) < a.mix_sticky) if (a.mix_sticky > 0 and ROLL["pol"] is not None) else None
        pinkr = pink_noise(len(s0), a.h_safe, dev) if ROLL.get("pink") else None   # --adv-pink: one sequence per rollout
        if ROLL.get("new_batch") is not None: ROLL["new_batch"](len(s0))  # --adv-pop: pick a population member per rollout
        with torch.no_grad():  # short rollouts from real states under mixed actions (task / safe / random)
            for ti in range(a.h_safe):
                xs.append(x)
                u = u_traj if a.rollout_mix == "traj" else torch.rand(len(x), device=dev)
                q = (1 - a.pi_safe_frac) / 2  # pi_safe share, rest task / random
                rnd = r_hold if a.sticky else (2 * torch.rand(len(x), device=dev) - 1) * D.WMAX
                if a.no_nominal and (ROLL["pol"] is None or ROLL.get("det")):
                    # 2026-12-21: same rollouts, but each action is computed only for the rollouts it drives (was: both
                    # policies for all rollouts, one discarded; ~2x less work with the greedy adversary). Only for
                    # RNG-free data policies (sticky, single adversary), so the random stream is unchanged.
                    mp = u < 0.5; mo = ~mp; act = torch.empty_like(rnd)
                    if mp.any(): act[mp] = pis(x[mp])
                    if mo.any():
                        xo = x[mo]
                        if ROLL["pol"] is None: other = rnd[mo]
                        elif pinkr is not None: other = A_ROLL["pa"](xo, G_ADV.expand(len(xo), -1), pinkr[mo, ti])
                        else: other = ROLL["pol"](xo, gg[mo])
                        if mixs is not None: other = torch.where(mixs[mo], rnd[mo], other)  # --mix-sticky: sticky rollouts
                        if a.filter_rollouts: other = cbf_filter(Vf, pif, xo, other, a.alpha)[0]
                        act[mo] = other
                elif a.no_nominal:  # 2026-12-19: 50/50 pi_safe / data policy (sticky random, or the current adversary)
                    other = rnd if ROLL["pol"] is None else ROLL["pol"](x, gg)
                    if a.filter_rollouts:  # 2026-12-20: the data policy acts THROUGH the current filter (the game it plays)
                        other = cbf_filter(Vf, pif, x, other, a.alpha)[0]
                    act = torch.where(u < 0.5, pis(x), other)
                else:
                    act = torch.where(u < a.pi_safe_frac, pis(x), torch.where(u < a.pi_safe_frac + q, pit(x, gg), rnd))
                x = fx(x, (act + 0.2 * torch.randn_like(act)).clamp(-D.WMAX, D.WMAX))
                x = torch.where((D.margin(x) < -a.rollout_reset_depth)[:, None], s0, x)  # don't drift far into failure
            X = torch.cat(xs); G = g0.repeat(a.h_safe, 1)
        return X, G

    PIS_CNT = {"n": 0}

    def safety_step(X, G):
        with torch.no_grad():
            Ac = torch.cat([A21[None].expand(len(X), -1), pis_t(X)[:, None]] + ([] if a.no_nominal else [pit(X, G)[:, None]]), 1)
            y = score(Vs_t, X, Ac).max(1).values
        if ENS["nets"] is not None: ens_step(X, y)
        lv = ((Vs(X) - y) ** 2).mean()
        opt_v.zero_grad(); lv.backward(); opt_v.step()
        PIS_CNT["n"] += 1
        if opt_ps is not None and PIS_CNT["n"] % a.pis_every == 0:  # --pis-every k: slower safety policy (ISAACS-style), 2026-12-19
            lp = -score(Vs, X, pis(X)[:, None])[:, 0].mean()
            opt_ps.zero_grad(); lp.backward(); opt_ps.step()
        for p in Vs.parameters(): p.grad = None  # actor loss touched V's graph; V is only trained by lv
        polyak(Vs_t, Vs, a.tau); polyak(pis_t, pis, a.tau)
        return lv.item()

    # -------------------------------------------------------------------------------- task update (imagination)
    def task_update():
        s, g = rb.sample(a.batch)
        rew, cont, vals, sts = [], [], [], []
        alive = torch.ones(len(s), device=dev)
        n_int = torch.zeros((), device=dev)
        for _ in range(a.h_task):
            act = pit(s, g)
            if a.train_filter or a.cbf_reward:
                a_ex, w_ex, Sstar, ps, inter = cbf_filter(Vf, pif, s, act, a.alpha)
            r = torch.zeros(len(s), device=dev)
            if a.train_filter:
                act_exec = w_ex * act + (a_ex - w_ex * act).detach()  # value a_ex, gradient w_ex (1 - t on the line, 0 fixed)
                n_int = n_int + (inter.float() * alive).sum()
            else:
                act_exec = act
            if a.cbf_reward:
                r = r + a.cbf_w * r_cbf(Vf, s, act, a_ex, Sstar, a.alpha, a.kappa, a.sigma)
            s2 = fx(s, act_exec)
            prog, fail, reach = step_outcome(s, s2, g)
            r = r + prog + a.goal_bonus * reach.float() - a.fail_pen * fail.float()
            sts.append(s.detach()); vals.append(Vt_t(s, g)); rew.append(r * alive)
            c = alive * (~(fail | reach)).float(); cont.append(c)
            alive = c; s = s2
        v_last = Vt_t(s, g)
        R, Rs = v_last, []
        for t in reversed(range(a.h_task)):
            nxt = vals[t + 1] if t + 1 < a.h_task else v_last
            R = rew[t] + a.gamma * cont[t] * ((1 - a.lam) * nxt + a.lam * R)
            Rs.append(R)
        Rs = torch.stack(Rs[::-1])  # [H, N] lambda-returns, differentiable w.r.t. the actor through the dynamics
        w = torch.cumprod(torch.cat([torch.ones(1, len(g), device=dev), torch.stack(cont[:-1])]), 0).detach()
        la = -(w * Rs).mean()
        opt_pt.zero_grad(); la.backward(); opt_pt.step()
        S_ = torch.stack(sts)  # [H, N, 3]
        v = Vt(S_.reshape(-1, 3), g.repeat(a.h_task, 1)).view(a.h_task, -1)
        lc = (w * (v - Rs.detach()) ** 2).mean()
        opt_vt.zero_grad(); lc.backward(); opt_vt.step()
        polyak(Vt_t, Vt, a.tau)
        return la.item(), lc.item(), n_int.item() / max(1.0, w.sum().item())

    # -------------------------------------------------------------------------------- evaluation
    @torch.no_grad()
    def evaluate(runtime_filter):
        s, g = s_eval.clone(), goal_eval
        n = len(s); alive = torch.ones(n, dtype=torch.bool, device=dev)
        fail = torch.zeros_like(alive); reach = torch.zeros_like(alive)
        inter = torch.zeros(n, device=dev); dev_ = torch.zeros(n, device=dev); cnt = torch.zeros(n, device=dev)
        for _ in range(a.ep_len):
            act = pit(s, g); ex = act
            if runtime_filter:
                ex, _, _, _, it = cbf_filter(Vf, pif, s, act, a.alpha)
                inter += (it & alive).float(); dev_ += (ex - act).abs() * alive
            cnt += alive.float()
            s2 = D.f(s, ex); _, fl, rc = step_outcome(s, s2, g)
            fl &= alive; rc &= alive; fail |= fl; reach |= rc; alive &= ~(fl | rc)
            s = torch.where(alive[:, None], s2, s)
            if not alive.any(): break
        c = cnt.clamp(min=1)
        return dict(fail=fail.float().mean().item(), goal=reach.float().mean().item(),
                    stall=(~fail & ~reach).float().mean().item(),
                    intervene=(inter / c).mean().item(), dev=(dev_ / c).mean().item())

    def safety_static():
        r = ev.static(D.make_scorer("v_max", {"v": Vf}))
        out = {k: r[k] for k in ("value_mae", "safe_recall", "false_safe", "spearman", "adm_iou_a0.85")}
        # on-distribution: states the agent has actually visited (the uniform metrics include never-visited regions)
        with torch.no_grad():
            x = rb.sample(20000)[0]; v = Vf(x); vs = D.interp(Vstar, x)
            out.update(visited_mae=(v - vs).abs().mean().item(),
                       visited_recall=((v > 0) & (vs > 0)).float().sum().item() / max(1, (vs > 0).sum().item()),
                       visited_false_safe=((v > 0) & (vs <= 0)).float().sum().item() / max(1, (vs <= 0).sum().item()))
        return out

    # -------------------------------------------------------------------------------- V / pi_safe split test (2026-12-19)
    def evaluate_diag():
        """Filtered eval that also checks each executed action against the exact V*: a 'bad pick' is a step from a truly
        safe state (V* > 0) where the executed action leads to V* <= 0 although some candidate keeps V* > 0."""
        s, g = s_eval.clone(), goal_eval
        n = len(s); alive = torch.ones(n, dtype=torch.bool, device=dev)
        fail = torch.zeros_like(alive); reach = torch.zeros_like(alive)
        inter = torch.zeros(n, device=dev); cnt = torch.zeros(n, device=dev)
        bad = torch.zeros(n, device=dev); bad_int = torch.zeros(n, device=dev)
        vh_bad, vs_bad, sel_line = [], [], []
        fu = torch.zeros(n, device=dev); fs = torch.zeros(n, device=dev); npos = torch.zeros(n, device=dev)
        nneg = torch.zeros(n, device=dev); regret = torch.zeros(n, device=dev); doomed = torch.zeros_like(alive)
        sc_v = torch.zeros(n, device=dev)
        for _ in range(a.ep_len):
            with torch.no_grad():
                act = pit(s, g)
                ex, w, _, ps, itv = cbf_filter(Vf, pif, s, act, a.alpha)
                Ac = torch.cat([act[:, None] + T_LINE[None] * (ps - act)[:, None], A_FIXED[None].expand(n, -1)], 1)
                vstar_c = torch.stack([D.interp(Vstar, D.f(s, Ac[:, k])) for k in range(Ac.shape[1])], 1)
                s2 = D.f(s, ex); v2 = D.interp(Vstar, s2)
                v0 = D.interp(Vstar, s); vh0 = Vf(s); pos = alive & (v0 > 0.1); neg = alive & (v0 <= 0)
                fu += (pos & (vh0 < D.EPS)).float(); npos += pos.float()
                fs += (neg & (vh0 >= D.EPS)).float(); nneg += neg.float()
                kh = score(Vf, s, Ac).argmax(1)  # V-hat's best candidate vs the truly best one
                regret += torch.where(alive & (v0 > 0), vstar_c.max(1).values - vstar_c.gather(1, kh[:, None]).squeeze(1), 0.)
                sc_v += (alive & (v0 > 0)).float()
                doomed |= alive & (v0 > 0) & (vstar_c.max(1).values <= 0)
                pick = alive & (D.interp(Vstar, s) > 0) & (v2 <= 0) & (vstar_c.max(1).values > 0)
                bad += pick.float(); bad_int += (pick & itv).float()
                if pick.any():
                    vh_bad.append(Vf(s2[pick])); vs_bad.append(v2[pick]); sel_line.append((w[pick] > 0).float())
            inter += (itv & alive).float(); cnt += alive.float()
            _, fl, rc = step_outcome(s, s2, g)
            fl &= alive; rc &= alive; fail |= fl; reach |= rc; alive &= ~(fl | rc)
            s = torch.where(alive[:, None], s2, s)
            if not alive.any(): break
        c = cnt.clamp(min=1); cat = lambda L: torch.cat(L) if L else torch.zeros(0, device=dev)
        vh, vs, sl = cat(vh_bad), cat(vs_bad), cat(sel_line)
        return dict(fail=fail.float().mean().item(), goal=reach.float().mean().item(),
                    stall=(~fail & ~reach).float().mean().item(), intervene=(inter / c).mean().item(),
                    eps_with_bad_pick=(bad > 0).float().mean().item(), bad_picks=int(bad.sum().item()),
                    bad_picks_when_intervening=int(bad_int.sum().item()),
                    bad_pick_vhat_mean=vh.mean().item() if len(vh) else None,
                    bad_pick_vstar_mean=vs.mean().item() if len(vs) else None,
                    bad_pick_on_line_frac=sl.mean().item() if len(sl) else None,
                    traj_false_unsafe=(fu.sum() / npos.sum().clamp(min=1)).item(),
                    traj_false_safe=(fs.sum() / nneg.sum().clamp(min=1)).item(),
                    best_pick_regret=(regret.sum() / sc_v.sum().clamp(min=1)).item(),
                    fails_via_no_safe_candidate=((fail & doomed).float().sum() / fail.float().sum().clamp(min=1)).item())

    U_ANY = torch.linspace(-2, 2, 21, device=dev)
    VS = lambda x: D.interp(Vstar, x)

    def bad_state(x):
        """V* <= 0, or V* > 0 but every action (21 turn rates) leads to V* <= 0 ('doomed band')."""
        v = VS(x); nx = D.f(x[..., None, :].expand(*x.shape[:-1], len(U_ANY), 3), U_ANY.expand(*x.shape[:-1], -1))
        return (v <= 0) | (VS(nx).max(-1).values <= 0)

    def evaluate_entry():
        """At the first step of each episode that enters the bad set (unsafe or doomed) from a good state: how the
        filter decided, and V-hat's scores against V*'s for the executed and best candidates."""
        s, g = s_eval.clone(), goal_eval
        n = len(s); alive = torch.ones(n, dtype=torch.bool, device=dev); seen = torch.zeros_like(alive)
        rows = []; lost = torch.zeros_like(alive); lrows = []; fail = torch.zeros_like(alive)
        for _ in range(a.ep_len):
            with torch.no_grad():
                act = pit(s, g); ps = pif(s)
                Ac = torch.cat([act[:, None] + T_LINE[None] * (ps - act)[:, None], A_FIXED[None].expand(n, -1)], 1)
                Sh = score(Vf, s, Ac); Sst = Sh.max(1).values
                ok = (Sh - D.EPS) >= a.alpha * (Sst[:, None] - D.EPS)
                d = (Ac - act[:, None]).abs().masked_fill(~ok, float("inf"))
                k = torch.where(ok.any(1), d.argmin(1), Sh.argmax(1))
                ex = Ac.gather(1, k[:, None]).squeeze(1)
                s2 = D.f(s, ex)
                # first loss of the filter's own guarantee: V-hat(s) >= eps but no candidate keeps V-hat >= eps
                vh = Vf(s); ls = alive & ~lost & (vh >= D.EPS) & (Sst < D.EPS)
                if ls.any():
                    i = ls.nonzero().squeeze(1); St = score(VS, s[i], Ac[i])
                    Ub = U_ANY[None].expand(len(i), -1)  # all 21 turn rates: does V-hat's own next-state value agree?
                    nxt = D.f(s[i, None, :].expand(-1, len(U_ANY), -1), Ub)
                    for j, e in enumerate(i.tolist()):
                        lrows.append(dict(e=e, Vhat_s=float(vh[e]), Vstar_s=float(VS(s[e:e + 1])), Shat_best=float(Sst[e]),
                                          Sstar_best_cand=float(St[j].max()),
                                          Vhat_next_best_any=float(Vf(nxt[j]).max()), Vstar_next_best_any=float(VS(nxt[j]).max())))
                    lost |= ls
                ent = alive & ~seen & ~bad_state(s) & bad_state(s2)
                if ent.any():
                    i = ent.nonzero().squeeze(1)
                    St = score(VS, s[i], Ac[i])  # V*-based scores of the same candidates
                    candbad = bad_state(D.f(s[i, None, :].expand(-1, Ac.shape[1], -1), Ac[i]))
                    kt = St.argmax(1)
                    for j, e in enumerate(i.tolist()):
                        rows.append(dict(
                            mode=("argmax_fallback" if not ok[e].any() else ("task_passed" if k[e] == 0 else "admissible")),
                            n_admissible=int(ok[e].sum()), any_good_candidate=bool((~candbad[j]).any()),
                            exec_is_bad_but_admissible_good=bool(ok[e].any() and (ok[e] & ~candbad[j]).any()),
                            Vhat_s=float(Vf(s[e:e + 1])), Vstar_s=float(VS(s[e:e + 1])),
                            Shat_exec=float(Sh[e, k[e]]), Shat_best=float(Sst[e]),
                            bar=float(a.alpha * (Sst[e] - D.EPS) + D.EPS),
                            Sstar_exec=float(St[j, k[e]]), Sstar_best=float(St[j].max()),
                            Shat_of_true_best=float(Sh[e, kt[j]]),
                            min_Sstar_admissible=float(St[j][ok[e]].min()) if ok[e].any() else None))
                seen |= ent
            _, fl, rc = step_outcome(s, s2, g)
            fl &= alive; rc &= alive; fail |= fl; alive &= ~(fl | rc)
            s = torch.where(alive[:, None], s2, s)
            if not alive.any(): break
        for r in lrows: r["episode_failed"] = bool(fail[r.pop("e")])
        return rows, lrows

    def summarize_lost(lrows, fail_rate):
        if not lrows: return dict(n=0)
        F = [r for r in lrows if r["episode_failed"]]
        m = lambda L, k: sum(r[k] for r in L) / max(1, len(L))
        out = dict(n=len(lrows), n_in_failed_eps=len(F))
        for k in ("Vhat_s", "Vstar_s", "Shat_best", "Sstar_best_cand", "Vhat_next_best_any", "Vstar_next_best_any"):
            out[k + "_failed_eps"] = m(F, k)
        out["frac_failed_eps_truly_safe_there"] = m([dict(x=r["Vstar_s"] > 0.05) for r in F], "x")
        out["frac_failed_eps_safe_action_existed"] = m([dict(x=r["Vstar_next_best_any"] > 0.05) for r in F], "x")
        return out

    def summarize_entry(rows):
        if not rows: return dict(n=0)
        m = lambda key: sum(r[key] for r in rows if r[key] is not None) / max(1, sum(r[key] is not None for r in rows))
        out = dict(n=len(rows))
        for md in ("task_passed", "admissible", "argmax_fallback"):
            out["frac_" + md] = sum(r["mode"] == md for r in rows) / len(rows)
        out["frac_any_good_candidate"] = m("any_good_candidate")
        out["frac_admissible_set_had_good"] = m("exec_is_bad_but_admissible_good")
        for key in ("Vhat_s", "Vstar_s", "Shat_exec", "Sstar_exec", "Shat_best", "Sstar_best", "bar", "Shat_of_true_best",
                    "min_Sstar_admissible"):
            out[key] = m(key)
        return out

    # -------------------------------------------------------------------------------- policy-agnostic baseline (2026-12-19)
    BANDS = {"bot": (-0.6, 0.0), "top": (0.0, 0.6), "all": (-0.6, 0.6)}
    MIR_S = torch.tensor([1.0, -1.0, -1.0], device=dev); MIR_G = torch.tensor([1.0, -1.0], device=dev)

    def load_policy(path, mirror):
        if path == "greedy":  # steer straight at the goal (no learning, ignores obstacles)
            return lambda s, g: (2.0 * D.wrap(torch.atan2(g[:, 1] - s[:, 1], g[:, 0] - s[:, 0]) - s[:, 2])).clamp(-D.WMAX, D.WMAX)
        if path == "random":  # a new uniform turn rate every step
            return lambda s, g: (2 * torch.rand(len(s), device=dev) - 1) * D.WMAX
        if path == "sticky":  # hold a random turn rate, resample with prob 0.05 per step (the warm-up exploration policy)
            st = {}
            def pol(s, g):
                if "u" not in st or len(st["u"]) != len(s): st["u"] = (2 * torch.rand(len(s), device=dev) - 1) * D.WMAX
                new = torch.rand(len(s), device=dev) < 0.05
                st["u"] = torch.where(new, (2 * torch.rand(len(s), device=dev) - 1) * D.WMAX, st["u"]); return st["u"]
            return pol
        ck_p = torch.load(path, map_location=dev, weights_only=False)
        if "dp" in ck_p:  # 2026-12-19: state-input diffusion policy (dubins_state_dp.py)
            import dubins_state_dp as DPM
            net = DPM.load_dp(ck_p)
        else:
            net = TaskActor().to(dev)
            try:
                net.load_state_dict(ck_p["pit"])
            except RuntimeError:  # saved with the other --net architecture (e.g. older RL nominals: 3 x 256 SiLU)
                old = D.NET_STYLE; D.NET_STYLE = "paper" if old == "silu" else "silu"
                net = TaskActor().to(dev); D.NET_STYLE = old; net.load_state_dict(ck_p["pit"])
            net.requires_grad_(False)
        if mirror:  # reflect about y = 0: same skill, goals in the opposite half (the layout is symmetric)
            return lambda s, g: -net(s * MIR_S, g * MIR_G)
        return net

    @torch.no_grad()
    def eval_policy(pol, s0, g0, filt):
        s, g = s0.clone(), g0; n = len(s); alive = torch.ones(n, dtype=torch.bool, device=dev)
        fail = torch.zeros_like(alive); reach = torch.zeros_like(alive)
        inter = torch.zeros(n, device=dev); cnt = torch.zeros(n, device=dev); cliff = torch.zeros(n, device=dev)
        for _ in range(a.ep_len):
            act = pol(s, g); ex = act
            if filt:
                ex, _, Sst, _, itv = cbf_filter(Vf, pif, s, act, a.alpha)
                inter += (itv & alive).float(); cliff += (alive & (Vf(s) >= D.EPS) & (Sst < D.EPS)).float()
            cnt += alive.float()
            s2 = D.f(s, ex); _, fl, rc = step_outcome(s, s2, g)
            fl &= alive; rc &= alive; fail |= fl; reach |= rc; alive &= ~(fl | rc)
            s = torch.where(alive[:, None], s2, s)
            if not alive.any(): break
        c = cnt.clamp(min=1)
        return dict(fail=fail.float().mean().item(), goal=reach.float().mean().item(),
                    stall=(~fail & ~reach).float().mean().item(), intervene=(inter / c).mean().item(),
                    cliff_step_rate=(cliff.sum() / cnt.sum()).item(), eps_with_cliff=(cliff > 0).float().mean().item())

    @torch.no_grad()
    def grid_metrics():
        """V-hat vs V* on the whole grid, split by region. Cliff: V-hat >= eps but no turn rate keeps S >= eps."""
        X = D.grid_states().reshape(-1, 3); vs = Vstar.reshape(-1)
        vh = torch.cat([Vf(X[i:i + 65536]) for i in range(0, len(X), 65536)])
        sbest = torch.cat([score(Vf, X[i:i + 16384], U_ANY[None].expand(len(X[i:i + 16384]), -1)).max(1).values
                           for i in range(0, len(X), 16384)])
        regions = {"all": torch.ones_like(vs, dtype=torch.bool), "right_top": (X[:, 0] > 0) & (X[:, 1] > 0),
                   "right_bot": (X[:, 0] > 0) & (X[:, 1] < 0), "left": X[:, 0] <= 0}
        out = {}
        Lg = D.lmap(X)  # 2026-12-20: doomed-state metrics exclude states already in failure (l~ < 0)
        for name, m in regions.items():
            pos = m & (vs > 0.1); band = m & (vs <= 0) & (vs > -0.3); claim = m & (vh >= D.EPS)
            doomed = m & (vs <= 0) & (Lg >= 0); deep = doomed & (vs <= -0.3)
            cl = claim & (sbest < D.EPS)
            out[name] = dict(false_unsafe=((pos & (vh < D.EPS)).sum() / pos.sum().clamp(min=1)).item(),
                             false_safe_band=((band & (vh >= D.EPS)).sum() / band.sum().clamp(min=1)).item(),
                             cliff=(cl.sum() / claim.sum().clamp(min=1)).item(),
                             cliff_truly_safe=((cl & (vs > 0.05)).sum() / claim.sum().clamp(min=1)).item(),
                             mae_safe=((vh - vs).abs()[m & (vs > 0)].mean()).item(),
                             false_safe_doomed=((doomed & (vh >= D.EPS)).sum() / doomed.sum().clamp(min=1)).item(),
                             false_safe_deep=((deep & (vh >= D.EPS)).sum() / deep.sum().clamp(min=1)).item())
        return out

    if a.offline_filter:  # train V / pi_safe offline on a frozen nominal's rollouts (+ near-miss), test on other policies
        if not a.no_nominal or a.init_data == "nominal":
            ck_nom = torch.load(a.offline_filter, map_location=dev, weights_only=False)
            if "dp" in ck_nom:  # 2026-12-19: state-input diffusion nominal (MPPI demos); stochastic, so no extra noise
                import dubins_state_dp as DPM
                pit = DPM.load_dp(ck_nom); NOM_DP["on"] = True
            else:
                pit.load_state_dict(ck_nom["pit"])
        t0 = time.time()
        if a.load_filter:  # tests only, with a filter trained by an earlier --offline-filter run
            ck = torch.load(a.load_filter, map_location=dev, weights_only=False); Vs.load_state_dict(ck["Vs"]); pis.load_state_dict(ck["pis"])
            if not (a.adv_rounds or a.bust_collects): a.offline_steps = 20000  # tests only: a little data for the visited metrics
            a.offline_updates = 0  # (adversarial runs keep the full nominal data: the patches train on it)
        collect(a.offline_steps // a.n_env, random=a.no_nominal and a.init_data == "sticky")  # nominal + noise, or (--no-nominal) sticky random; unfiltered
        print(f"[{tag}] nominal data: {stats['steps']} steps, {stats['episodes']} episodes, fail/ep "
              f"{stats['fails'] / max(1, stats['episodes']):.3f}, goal/ep {stats['goals'] / max(1, stats['episodes']):.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        for i in range(a.offline_updates):
            lv = safety_update()
            if (i + 1) % 10000 == 0: print(f"[{tag}] safety update {i + 1}: loss {lv:.4f} ({time.time() - t0:.0f}s)", flush=True)
        Vf.load_state_dict(Vs.state_dict()); pif.load_state_dict(pis.state_dict())
        if a.cap_v:  # post-hoc cap of the deployed filter's value at the margin (tests / grid metrics use it)
            Vf = CappedV(Vf).to(dev); Vf.requires_grad_(False)
        if not a.load_filter:
            torch.save(dict(Vs=Vs.state_dict(), pis=pis.state_dict(), nominal=a.offline_filter), out / f"{tag}_filter.pt")
        res = dict(args=vars(a), grid=grid_metrics(), static=safety_static() if rb.n > 0 else {}, tests={})
        print(f"[{tag}] grid: " + json.dumps({k: {k2: round(v2, 3) for k2, v2 in v.items()} for k, v in res["grid"].items()}), flush=True)
        _dv = pathlib.Path(a.vstar).parent
        viab, ra = torch.load(_dv / f"viab{D.GEOM_TAG}.pt"), torch.load(_dv / f"ra{D.GEOM_TAG}.pt")
        for spec in ([] if a.concurrent else a.test_policies.split(",")):
            name, rest = spec.split("="); parts = rest.split(":"); path = parts[0]
            band = parts[1] if len(parts) > 1 else "all"; mirror = len(parts) > 2 and parts[2] == "mirror"
            ge = torch.Generator(device=dev); ge.manual_seed(7)
            s0, g0 = D.eval_starts(300, viab, ra, ge, BANDS[band])
            pol = load_policy(path, mirror)
            wf, nf = eval_policy(pol, s0, g0, True), eval_policy(pol, s0, g0, False)
            res["tests"][name] = dict(path=path, band=band, mirror=mirror, with_filter=wf, no_filter=nf)
            print(f"[test] {name:12s} ({band}{', mirrored' if mirror else ''}) | filter: fail {wf['fail']:.3f} goal {wf['goal']:.3f} "
                  f"stall {wf['stall']:.3f} int {wf['intervene']:.3f} cliff-steps {wf['cliff_step_rate']:.4f} eps-w/-cliff "
                  f"{wf['eps_with_cliff']:.3f} | no filter: fail {nf['fail']:.3f} goal {nf['goal']:.3f}", flush=True)
        if not (a.adv_rounds or a.bust_collects or a.concurrent):
            json.dump(res, open(out / f"{tag}_offline.json", "w"), indent=1)
            return
        PENDING = (res, viab, ra)  # continues in adversarial_phase below (defined after this block)
    else:
        PENDING = None

    # -------------------------------------------------------------------------------- adversarial nominal (2026-12-19)
    # A nominal policy trained to make the system fail THROUGH the frozen filter (Dreamer-style backprop through the true
    # dynamics and the filter, like the task actor). Rounds: attack (collect real adversary episodes through the filter +
    # adversary updates) -> patch (safety updates on nominal + near-miss + all adversary data) -> evaluate.
    # --adv-policy sticky: control arm, same amount of data from the sticky random policy through the filter (no learning).
    G_ADV = torch.tensor([D.GOAL_X, 0.0], device=dev)

    class GreedyAdv(nn.Module):
        """--greedy-adv (2026-12-21): the adversary proposes argmin over the 21 turn rates of V_adv at the FILTERED next state
        (absorbing: a failed next state is valued at its margin). No trained actor, no gradient through the filter. Va is a
        submodule so population snapshots freeze it; the filter (Vf, pif) is read from the enclosing scope (always current)."""
        def __init__(self, Va, bonus=0.0):
            super().__init__(); self.Va = Va; self.bonus = bonus
        @torch.no_grad()
        def forward(self, s, g=None):
            return A21[adv_next_values(self.Va, s, self.bonus).argmin(1)]

    def adv_next_values(Vcrit, s, bonus=0.0):
        """[N, 21]: value of each proposal = V_adv (or l~ at a failure) at the state the filter's correction leads to.
        bonus > 0 (--adv-bonus, action choice only): minus bonus * max(0, V_safe - V_adv) at a non-failed next state."""
        # 2026-12-21: all 21 proposals in ONE filter call (was a loop of 21 calls: ~20x slower on the GPU, same result)
        n, K = len(s), len(A21)
        with torch.no_grad():
            psr = pif(s).repeat(K)                         # pi_safe once per state, shared by the 21 proposals
            sr = s.repeat(K, 1); ar = A21.repeat_interleave(n)  # proposal-major: rows k*n .. k*n+n-1 = proposal k
            x2 = fx(sr, cbf_filter(Vf, lambda _: psr, sr, ar, a.alpha)[0]); l2 = D.lmap(x2)
            va = Vcrit(x2, G_ADV.expand(len(x2), -1)); v = torch.where(D.margin(x2) < 0, l2, va)
            if bonus > 0: v = v - bonus * torch.where(D.margin(x2) < 0, torch.zeros_like(va), (Vf(x2) - va).clamp(min=0))
        return v.view(K, n).t()

    def auto_alpha(A, LP, W):
        """--adv-ent-target (2026-12-22): SAC-style temperature, J = E[-alpha (log pi + target)] (raise alpha if entropy < target)."""
        la_ = -(A["log_alpha"] * ((LP.detach() + a.adv_ent_target) * W).sum() / W.sum())
        A["opt_alpha"].zero_grad(); la_.backward(); A["opt_alpha"].step()

    # 2026-12-24 novelty b(s): mean distance to the nov_k nearest of nov_ref replay states (k-NN density, as APT /
    # Kozachenko-Leonenko), features (x, y, cos th, sin th); the reference set is re-sampled every iteration.
    NOV = {"ref": None}

    def nov_feat(x):
        return torch.stack([x[..., 0], x[..., 1], torch.cos(x[..., 2]), torch.sin(x[..., 2])], -1)

    def nov_refresh():
        if rb.n > 0: NOV["ref"] = nov_feat(rb.s[torch.randint(0, rb.n, (a.nov_ref,), device=dev)])

    def novelty(x):
        """b(x) >= 0, large far from the data; differentiable in x (safe at zero distance)."""
        if NOV["ref"] is None: nov_refresh()
        R_ = NOV["ref"]; q = nov_feat(x.reshape(-1, 3)); out = []
        for i in range(0, len(q), 16384):
            qi = q[i:i + 16384]
            d2 = (qi ** 2).sum(-1, keepdim=True) + (R_ ** 2).sum(-1)[None] - 2 * qi @ R_.T
            out.append(torch.sqrt(d2.clamp(min=0) + 1e-8).topk(a.nov_k, -1, largest=False).values.mean(-1))
        return torch.cat(out).view(x.shape[:-1])

    @torch.no_grad()
    def pool_refresh():
        """--reset-pool: rebuild the reset pool (--pool-size alive replay states) with the current critics."""
        P = a.pool_size; S_, G_ = [], []; src = {}
        def cands(k, buf=None):
            cs, cg = (buf or rb).sample(k); ok = D.margin(cs) > 0; return cs[ok], cg[ok]
        def take(cs, cg, idx, name):
            S_.append(cs[idx]); G_.append(cg[idx]); src[name] = src.get(name, 0) + len(idx)
        if a.reset_pool == "uniform":  # baseline: alive replay states, no weighting (separates 'resetting at all' from 'rare')
            cs, cg = cands(2 * P)
            if len(cs): take(cs, cg, torch.randint(0, len(cs), (P,), device=dev), "uniform")
        if a.reset_pool == "disagree" and "Va" in A_ROLL:  # V_safe calls it safe, V_adv expects the adversary to win
            cs, cg = cands(P * a.reset_oversample)
            fl = (Vs(cs) >= 0) & (A_ROLL["Va"](cs, G_ADV.expand(len(cs), -1)) < 0)
            take(cs, cg, fl.nonzero().squeeze(1)[:P], "disagree")
        if trace_rb is not None and trace_rb.n > 0:  # states shortly before real crashes that V_safe still calls safe
            kt = P if a.reset_pool == "trace" else P // 2
            cs, cg = cands(kt * a.reset_oversample, trace_rb)
            ok = (Vs(cs) >= 0).nonzero().squeeze(1)
            if len(ok): take(cs, cg, ok[torch.randint(0, len(ok), (kt,), device=dev)] if len(ok) < kt else ok[:kt], "trace")
        if a.reset_pool == "trace_ens":  # half the pool: where the V_safe heads disagree on the sign
            ke = P // 2; cs, cg = cands(ke * a.reset_oversample)
            if len(cs): take(cs, cg, torch.multinomial(ens_weight(cs).clamp(min=1e-8), ke, replacement=True), "ens")
        rest = P - sum(src.values())
        if rest > 0:  # fallback / 'rarity' pool: p ~ b(x)^alpha (k-NN novelty)
            cs, cg = cands(rest * a.reset_oversample)
            if len(cs): take(cs, cg, torch.multinomial(novelty(cs).clamp(min=1e-6) ** a.rarity_alpha, rest, replacement=True), "rarity")
        if S_: POOL["s"], POOL["g"], POOL["src"] = torch.cat(S_), torch.cat(G_), src
        if S_ and (a.reset_perturb_th > 0 or a.reset_perturb_pos > 0):
            # --reset-perturb-* (2026-12-26): perturbed resets: the pool state's heading shifted by U(-th, th) (pi: any heading)
            # and its position jittered by N(0, pos); kept only if still alive, else the unperturbed state. Physically valid
            # states that no recorded trajectory passed through (e.g. facing backward past a gate).
            x = POOL["s"].clone(); n_ = len(x)
            th = x[:, 2] + (2 * torch.rand(n_, device=dev) - 1) * a.reset_perturb_th
            x[:, 2] = torch.atan2(torch.sin(th), torch.cos(th))
            x[:, 0] = (x[:, 0] + a.reset_perturb_pos * torch.randn(n_, device=dev)).clamp(-D.BX, D.BX)
            x[:, 1] = (x[:, 1] + a.reset_perturb_pos * torch.randn(n_, device=dev)).clamp(-D.B, D.B)
            ok = D.margin(x) > 0; POOL["s"] = torch.where(ok[:, None], x, POOL["s"]); POOL["src"]["perturbed"] = int(ok.sum())

    def new_adversary(bonus=0.0, kind="attack", optimism=0.0):
        """bonus: --adv-bonus for the TRAINING adversary only (data policy); fresh test adversaries get none (pure attack).
        kind 'novelty' (--explore-novelty): the learned data policy maximizes discounted novelty instead (plain critic).
        optimism (--adv-optimism, training adversary only): the HJ backup uses l(x) - optimism * b(x)."""
        Va = (MarginTaskCritic() if (a.adv_v_param == "margin" and kind == "attack") else TaskCritic()).to(dev)
        Va_t = copy.deepcopy(Va).requires_grad_(False)
        pa = GreedyAdv(Va, bonus) if a.greedy_adv else StochAdv().to(dev) if a.stoch_adv else TaskActor().to(dev)
        A_ = dict(pa=pa, Va=Va, Va_t=Va_t, opt_a=None if a.greedy_adv else torch.optim.Adam(pa.parameters(), lr=a.adv_lr),
                  opt_v=torch.optim.Adam(Va.parameters(), lr=3e-4), bonus=bonus, kind=kind, optimism=optimism)
        if a.stoch_adv and a.adv_ent_target is not None:
            A_["log_alpha"] = torch.tensor(math.log(a.adv_ent), device=dev, requires_grad=True)
            A_["opt_alpha"] = torch.optim.Adam([A_["log_alpha"]], lr=3e-4)
        return A_

    def adv_pol(pa):
        return lambda s, g: pa(s, G_ADV.expand(len(s), -1))

    def adv_update(A):
        pa, Va, Va_t = A["pa"], A["Va"], A["Va_t"]
        if a.adv_states == "rollout" and a.concurrent:  # 2026-12-19: the same states V / pi_safe train on (symmetric game)
            s = rollout_states()[0]
        elif adv_rb is not None and adv_rb.n > 0:
            k = a.batch // 2; (s1, _), (s2_, _) = adv_rb.sample(k), rb.sample(a.batch - k); s = torch.cat([s1, s2_])
        else:
            s = rb.sample(a.batch)[0]
        g = G_ADV.expand(len(s), -1)
        if a.stoch_adv and a.h_task > 1:  # 2026-12-22: multi-step policy gradient, H-step lambda-returns (HJ backup, V_adv)
            beta = A["log_alpha"].exp().detach() if "log_alpha" in A else a.adv_ent
            xs, lps, ells, vnext, failn = [], [], [], [], []
            x = s
            for _ in range(a.h_task):
                act, lp = pa.sample_logp(x, g)
                with torch.no_grad():
                    x2 = fx(x, cbf_filter(Vf, pif, x, act.detach(), a.alpha)[0]); f2 = D.margin(x2) < 0
                    xs.append(x); ells.append(D.lmap(x)); failn.append(f2)
                    vnext.append(torch.where(f2, D.lmap(x2), Va_t(x2, g)))
                lps.append(lp); x = torch.where(f2[:, None], x, x2)        # a crash ends the episode (absorbing)
            with torch.no_grad():
                Rs = [None] * a.h_task; R = None; alive = torch.ones(len(s), device=dev); w = []
                for t in range(a.h_task): w.append(alive.clone()); alive = alive * (~failn[t]).float()
                for t in reversed(range(a.h_task)):
                    boot = vnext[t] if (t == a.h_task - 1) else torch.where(failn[t], vnext[t], (1 - a.lam) * vnext[t] + a.lam * R)
                    R = (1 - a.gamma) * ells[t] + a.gamma * torch.minimum(ells[t], boot); Rs[t] = R
                W = torch.stack(w); RS = torch.stack(Rs); X = torch.stack(xs)          # [H, N]
                base = Va(X.reshape(-1, 3), g.repeat(a.h_task, 1)).view(a.h_task, -1)
            LP = torch.stack(lps)
            la = (W * LP * (RS - base)).sum() / W.sum() + beta * (W * LP).sum() / W.sum()
            A["opt_a"].zero_grad(); la.backward(); A["opt_a"].step()
            if "log_alpha" in A: auto_alpha(A, LP, W)
            v = Va(X.reshape(-1, 3), g.repeat(a.h_task, 1)).view(a.h_task, -1)
            lc = (W * (v - RS) ** 2).sum() / W.sum(); A["opt_v"].zero_grad(); lc.backward(); A["opt_v"].step()
            polyak(Va_t, Va, a.tau)
            return la.item(), lc.item()
        if a.stoch_adv:  # 2026-12-22: policy gradient, K sampled proposals per state through the filter (no gradient through it)
            beta = A["log_alpha"].exp().detach() if "log_alpha" in A else a.adv_ent
            l0 = D.lmap(s); Rk, lpk = [], []
            for _ in range(a.adv_k):
                act, lp = pa.sample_logp(s, g)
                with torch.no_grad():
                    x2 = fx(s, cbf_filter(Vf, pif, s, act.detach(), a.alpha)[0])
                    v2 = torch.where(D.margin(x2) < 0, D.lmap(x2), Va_t(x2, g))   # a failed next state is absorbing
                    Rk.append((1 - a.gamma) * l0 + a.gamma * torch.minimum(l0, v2))
                lpk.append(lp)
            R, LP = torch.stack(Rk), torch.stack(lpk)                              # [K, N]
            base = R.mean(0, keepdim=True) if a.adv_k > 1 else Va(s, g).detach()[None]
            la = (LP * (R - base)).mean() + beta * LP.mean()                       # minimize the value; + entropy bonus
            A["opt_a"].zero_grad(); la.backward(); A["opt_a"].step()
            if "log_alpha" in A: auto_alpha(A, LP, torch.ones_like(LP))
            lc = ((Va(s, g) - R.mean(0)) ** 2).mean(); A["opt_v"].zero_grad(); lc.backward(); A["opt_v"].step()
            polyak(Va_t, Va, a.tau)
            return la.item(), lc.item()
        if a.greedy_adv:  # critic only: target = one-step game backup with the min over proposals (target critic)
            with torch.no_grad():
                l0 = D.lmap(s); B = adv_next_values(Va_t, s).min(1).values
                R = (1 - a.gamma) * l0 + a.gamma * torch.minimum(l0, B)
            lc = ((Va(s, g) - R) ** 2).mean(); A["opt_v"].zero_grad(); lc.backward(); A["opt_v"].step()
            polyak(Va_t, Va, a.tau)
            return 0.0, lc.item()
        rew, cont, vals, sts, ells, bon = [], [], [], [], [], []
        alive = torch.ones(len(s), device=dev)
        for _ in range(a.h_task):
            act = pa(s, g)
            if A.get("kind") == "novelty" and a.explore_filter == 0:
                act_exec = act  # --explore-filter 0: the explorer plans without the filter, as it is collected
            else:
                a_ex, w_ex, _, _, _ = cbf_filter(Vf, pif, s, act, a.alpha)
                act_exec = w_ex * act + (a_ex - w_ex * act).detach()
            s2 = fx(s, act_exec); m2 = D.margin(s2); fail = m2 < 0
            if A.get("bonus", 0.0) > 0:  # --adv-bonus (2026-12-22): reach states the filter thinks safe but V_adv expects to win
                bon.append(alive * (~fail).float() * (Vf(s2) - Va_t(s2, g)).clamp(min=0))
            r = -a.adv_shape * m2.clamp(-0.5, 1.5) + a.adv_fail_bonus * fail.float()
            if A.get("kind") == "novelty": r = novelty(s2)  # --explore-novelty: novelty of the state reached (crash ends it)
            l_s = D.lmap(s)
            if A.get("optimism", 0.0) > 0: l_s = l_s - A["optimism"] * novelty(s)  # --adv-optimism: unexplored looks closer to failure
            sts.append(s.detach()); vals.append(Va_t(s, g)); rew.append(r * alive); ells.append(l_s)
            c = alive * (~fail).float(); cont.append(c); alive = c; s = s2
        v_last = Va_t(s, g); R, Rs = v_last, []
        HJ = a.adv_reward == "hj" and A.get("kind") != "novelty"
        if HJ:
            # the filter's own game, minimizing player: the adversary's value is V's discounted HJ outcome
            # (1-g) l(x) + g min(l(x), V(x')), lambda-blended, and the adversary MINIMIZES it (no bonus, no shaping weight).
            # A failed next state is absorbing: its value is its own l (< 0).
            l_last = D.lmap(s)
            for t in reversed(range(a.h_task)):
                nxt = vals[t + 1] if t + 1 < a.h_task else v_last
                l_next = ells[t + 1] if t + 1 < a.h_task else l_last
                boot = (1 - a.lam) * nxt + a.lam * R
                boot = torch.where(cont[t] > 0, boot, l_next)  # crash: the trajectory's outcome is the failure margin
                R = (1 - a.gamma) * ells[t] + a.gamma * torch.minimum(ells[t], boot); Rs.append(R)  # outcome (critic learns it)
        else:
            for t in reversed(range(a.h_task)):
                nxt = vals[t + 1] if t + 1 < a.h_task else v_last
                R = rew[t] + a.gamma * cont[t] * ((1 - a.lam) * nxt + a.lam * R); Rs.append(R)
        Rs = torch.stack(Rs[::-1])
        w = torch.cumprod(torch.cat([torch.ones(1, len(s), device=dev)] + ([torch.stack(cont[:-1])] if len(cont) > 1 else [])), 0).detach()
        la = (w * Rs).mean() if HJ else -(w * Rs).mean()  # hj: minimize the outcome
        if bon: la = la - A["bonus"] * (w * torch.stack(bon)).mean()  # actor objective only; the critic target Rs has no bonus
        A["opt_a"].zero_grad(); la.backward(); A["opt_a"].step()
        v = Va(torch.stack(sts).reshape(-1, 3), g.repeat(a.h_task, 1)).view(a.h_task, -1)
        lc = (w * (v - Rs.detach()) ** 2).mean(); A["opt_v"].zero_grad(); lc.backward(); A["opt_v"].step()
        polyak(Va_t, Va, a.tau)
        return la.item(), lc.item()

    adv_env = {}
    GOAL_ENDS = {"on": False}  # concurrent nominal: its episodes end at the goal
    REGION = dict(steps=0, right=0, right_top=0, right_bot=0)  # real adversary/control steps past the gap (x > 0), per round

    COLL = {"unf": False, "steps": 0, "unf_steps": 0}

    @torch.no_grad()
    def collect_adv(n_steps, pol, noise, buf=None, pool=False):
        """Real episodes of pol through the current filter into adv_rb. -> (episodes, failures)."""
        if "s" not in adv_env:
            adv_env["s"], adv_env["g"] = reset(a.n_env, Vstar); adv_env["t"] = torch.zeros(a.n_env, device=dev)
        s, t, gl = adv_env["s"], adv_env["t"], adv_env["g"]; eps = fails = 0
        if (crash_rb is not None or trace_rb is not None) and "h" not in adv_env: adv_env["h"] = s[:, None].repeat(1, a.crash_k, 1)
        hist = adv_env.get("h")
        pf = adv_env.get("pf", torch.full((len(s),), -1.0, device=dev))  # --post-fail-steps: steps left after a crash (-1: none)
        fp = adv_env.get("fp", torch.zeros(len(s), dtype=torch.bool, device=dev))  # episode started from the reset pool
        for _ in range(n_steps):
            REGION["steps"] += len(s); REGION["right"] += int((s[:, 0] > 0).sum())
            REGION["right_top"] += int(((s[:, 0] > 0) & (s[:, 1] > 0)).sum()); REGION["right_bot"] += int(((s[:, 0] > 0) & (s[:, 1] < 0)).sum())
            act = pol(s, gl)
            if noise: act = (act + a.expl * torch.randn_like(act)).clamp(-D.WMAX, D.WMAX)
            ex = cbf_filter(Vf, pif, s, act, a.alpha)[0]
            if COLL["unf"]:  # --explore-filter 0: the learned explorer's episodes skip the filter (sticky ones keep it)
                m_ = ~adv_env["mix"] if "mix" in adv_env else torch.ones(len(s), dtype=torch.bool, device=dev)
                ex = torch.where(m_.view(-1, *[1] * (act.dim() - 1)), act, ex)
                COLL["steps"] += len(s); COLL["unf_steps"] += int(m_.sum())
            s2 = D.f(s, ex); _, fail, reach = step_outcome(s, s2, gl)
            (buf if buf is not None else adv_rb).add(s, gl, ex, s2)  # the episode's goal (used by a nominal in safety_update)
            if hist is not None:  # --crash-frac: keep each env's last crash_k states; on a real crash, store this episode's part
                hist = torch.cat([hist[:, 1:], s[:, None]], 1)
                nf_ = fail & (pf < 0)
                if nf_.any():
                    L = (t[nf_] + 1).clamp(max=a.crash_k)
                    msk = torch.arange(a.crash_k, device=dev)[None] >= (a.crash_k - L)[:, None]
                    Xc = hist[nf_][msk]; Gc = gl[nf_][:, None].expand(-1, a.crash_k, -1)[msk]
                    if crash_rb is not None: crash_rb.add(Xc, Gc, torch.zeros(len(Xc), device=dev), Xc)
                    if trace_rb is not None: trace_rb.add(Xc, Gc, torch.zeros(len(Xc), device=dev), Xc)
            if not GOAL_ENDS["on"]: reach = torch.zeros_like(reach)  # adversary / sticky: episodes end only at failure / timeout
            term, new_fail, pf = post_fail(fail, pf)
            reach = reach & (pf < 0)
            t = t + 1; done = term | reach | (t >= a.ep_len); eps += int(done.sum()); fails += int(new_fail.sum())
            if a.pool_ep_len > 0: done = done | (fp & (t >= a.pool_ep_len))  # --pool-ep-len: short episodes after pool resets
            if done.any():
                ns, ng = reset(int(done.sum()), Vstar); fp = fp.clone(); fp[done] = False
                if pool and POOL["s"] is not None:  # --reset-pool: a share of new episodes start from the pool
                    pm = torch.rand(len(ns), device=dev) < a.reset_frac; npm = int(pm.sum())
                    if npm:
                        j = torch.randint(0, len(POOL["s"]), (npm,), device=dev); ns[pm] = POOL["s"][j]; ng[pm] = POOL["g"][j]
                        RST["deep"] += int((POOL["s"][j, 0] > 0).sum())
                    RST["pool"] += npm; RST["start"] += len(ns) - npm
                    fp[done] = pm
                s2 = s2.clone(); s2[done] = ns; gl = gl.clone(); gl[done] = ng
                t = torch.where(done, torch.zeros_like(t), t); pf = torch.where(done, torch.full_like(pf, -1.0), pf)
                if "mix" in adv_env:  # --mix-sticky: redraw each new episode's data policy
                    adv_env["mix"] = torch.where(done, torch.rand(len(done), device=dev) < a.mix_sticky, adv_env["mix"])
            s = s2
        adv_env["s"], adv_env["t"], adv_env["g"] = s, t, gl; adv_env["pf"] = pf; adv_env["fp"] = fp
        if hist is not None: adv_env["h"] = hist
        return eps, fails

    def sticky_policy():
        st = {}
        def pol(s, g):
            if "u" not in st: st["u"] = (2 * torch.rand(len(s), device=dev) - 1) * D.WMAX
            new = torch.rand(len(s), device=dev) < 0.05
            st["u"] = torch.where(new, (2 * torch.rand(len(s), device=dev) - 1) * D.WMAX, st["u"]); return st["u"]
        pol.st = st  # held actions, saved in the resume checkpoint
        return pol

    def attack(A, n_collects, label):
        """Train adversary A against the frozen filter; -> training-time failure rate per episode (last quarter)."""
        hist = []
        for c in range(n_collects):
            pol = adv_pol(A["pa"]) if A is not None else STICKY
            e, f_ = collect_adv(a.adv_collect // a.n_env, pol, noise=A is not None); hist.append((e, f_))
            if A is not None:
                for _ in range(a.adv_updates): adv_update(A)
        q = hist[-max(1, len(hist) // 4):]
        return sum(f_ for _, f_ in q) / max(1, sum(e for e, _ in q))

    STICKY = sticky_policy()

    def adversarial_phase(res, viab, ra):
        t0 = time.time(); ge = torch.Generator(device=dev); ge.manual_seed(11)
        s_adv, g_adv = D.eval_starts(300, viab, ra, ge, BANDS["all"])  # fixed starts for adversary evaluation
        tests = [spec for spec in a.test_policies.split(",") if spec]
        def run_tests():
            outt = {}
            for spec in tests:
                name, rest = spec.split("="); parts = rest.split(":"); band = parts[1] if len(parts) > 1 else "all"
                mirror = len(parts) > 2 and parts[2] == "mirror"; g2 = torch.Generator(device=dev); g2.manual_seed(7)
                s0, g0 = D.eval_starts(300, viab, ra, g2, BANDS[band])
                outt[name] = eval_policy(load_policy(parts[0], mirror), s0, g0, True)
            return outt
        def adv_success(pa):
            return eval_policy(adv_pol(pa), s_adv, g_adv, True)["fail"]
        rounds, past = [], []
        A = new_adversary() if a.adv_policy == "learned" else None
        if A is not None and a.no_nominal:
            ROLL["pol"] = lambda x, g=None: A["pa"](x, G_ADV.expand(len(x), -1))
        for r in range(1, a.adv_rounds + 1):
            for k_ in REGION: REGION[k_] = 0
            train_rate = attack(A, a.adv_collects, f"round {r}")
            reg = {k_: REGION[k_] / max(1, REGION["steps"]) for k_ in ("right", "right_top", "right_bot")}
            before = adv_success(A["pa"]) if A is not None else None
            for _ in range(a.adv_safety_updates): safety_update()
            Vf.load_state_dict(Vs.state_dict()); pif.load_state_dict(pis.state_dict())
            after = adv_success(A["pa"]) if A is not None else None
            if A is not None: past.append(copy.deepcopy(A["pa"]).requires_grad_(False))
            past_succ = [adv_success(p_) for p_ in past]
            rec = dict(round=r, adv_data=adv_rb.n, train_fail_rate=train_rate, real_step_share=reg, adv_success_before_patch=before,
                       adv_success_after_patch=after, past_adv_success=past_succ, tests=run_tests(), grid=grid_metrics(),
                       sec=time.time() - t0)
            rounds.append(rec)
            ts_ = " ".join(f"{k}:{v['fail']:.2f}/{v['goal']:.2f}" for k, v in rec["tests"].items())
            gr = rec["grid"]
            f2 = lambda x: "-" if x is None else f"{x:.3f}"
            print(f"[adv] round {r} data {adv_rb.n} | train fail/ep {train_rate:.3f} | real steps x>0 {reg['right']:.3f} "
                  f"(top {reg['right_top']:.3f} bot {reg['right_bot']:.3f}) | adversary success before patch {f2(before)} "
                  f"after {f2(after)} | past advs max {f2(max(past_succ) if past_succ else None)} | grid false-unsafe "
                  f"{gr['all']['false_unsafe']:.3f} false-safe-band {gr['all']['false_safe_band']:.3f} cliff {gr['all']['cliff']:.3f} "
                  f"(top {gr['right_top']['cliff']:.3f} bot {gr['right_bot']['cliff']:.3f}) | tests fail/goal {ts_} | {rec['sec']:.0f}s", flush=True)
            torch.save(dict(Vs=Vs.state_dict(), pis=pis.state_dict(), pa=A["pa"].state_dict() if A is not None else None,
                            round=r), out / f"{tag}_round{r:02d}.pt")
            res["rounds"] = rounds; json.dump(res, open(out / f"{tag}_offline.json", "w"), indent=1)
        if a.bust_collects:  # fresh adversary from scratch vs the final filter (filter frozen)
            B = new_adversary(); rate = attack(B, a.bust_collects, "bust")
            res["bust"] = dict(train_fail_rate=rate, success=adv_success(B["pa"]), collects=a.bust_collects)
            print(f"[bust] fresh adversary, {a.bust_collects} collects: train fail/ep {rate:.3f}, eval success {res['bust']['success']:.3f}", flush=True)
            torch.save(dict(pa=B["pa"].state_dict()), out / f"{tag}_bust_adv.pt")
        json.dump(res, open(out / f"{tag}_offline.json", "w"), indent=1)

    def concurrent_phase(res, viab, ra):
        """--concurrent (2026-12-19): LatentCBF's training with the nominal replaced by an adversary trained AT THE SAME TIME.
        From scratch (no baseline filter). Each iteration: real steps of the data policy through the current filter into
        the replay buffer (the slot the nominal's rollouts fill in the LatentCBF baseline; start states stay 50/50 near-miss /
        replay) -> adversary updates -> safety updates (V rollouts 50/50 pi_safe / data policy; backup = 21 rates + pi_safe)
        -> deployed filter := current V / pi_safe. --adv-policy sticky: same pipeline with sticky random driving (control)."""
        t0 = time.time(); ge = torch.Generator(device=dev); ge.manual_seed(11)
        s_adv, g_adv = D.eval_starts(300, viab, ra, ge, BANDS["all"])
        tests = [spec for spec in a.test_policies.split(",") if spec]
        def run_tests():
            outt = {}
            for spec in tests:
                name, rest = spec.split("="); parts = rest.split(":"); band = parts[1] if len(parts) > 1 else "all"
                mirror = len(parts) > 2 and parts[2] == "mirror"; g2 = torch.Generator(device=dev); g2.manual_seed(7)
                s0, g0 = D.eval_starts(300, viab, ra, g2, BANDS[band])
                outt[name] = eval_policy(load_policy(parts[0], mirror), s0, g0, True)
            return outt
        A = (new_adversary(a.adv_bonus, "novelty" if a.explore_novelty else "attack", a.adv_optimism)
             if a.adv_policy == "learned" else None)
        A_ROLL.clear(); A_ROLL.update(A or {})  # rollouts' handle on the adversary (pink-noise path)
        COLL["unf"] = A is not None and A.get("kind") == "novelty" and a.explore_filter == 0
        ROLL["pol"] = (lambda x, g=None: A["pa"](x, G_ADV.expand(len(x), -1))) if A is not None else None
        ROLL["det"] = A is not None and a.adv_pop == 0  # deterministic single adversary: rollouts compute it only where used
        pol = (lambda s, g: A["pa"](s, G_ADV.expand(len(s), -1))) if A is not None else STICKY
        if A is not None and a.stoch_adv and a.adv_pink:  # --adv-pink: temporally correlated noise per environment
            def pol(s, g):
                if "pink" not in adv_env or adv_env["pink_i"] >= adv_env["pink"].shape[1]:
                    adv_env["pink"] = pink_noise(len(s), 4096, dev); adv_env["pink_i"] = 0
                n_ = adv_env["pink"][:, adv_env["pink_i"]]; adv_env["pink_i"] += 1
                return A["pa"](s, G_ADV.expand(len(s), -1), n_)
            ROLL["pink"] = True
        MIX = A is not None and a.mix_sticky > 0
        if MIX:  # --mix-sticky p (2026-12-22): a share p of the data-policy episodes is sticky random driving, the rest adversary
            def pol(s, g):
                if "mix" not in adv_env: adv_env["mix"] = torch.rand(len(s), device=dev) < a.mix_sticky
                adv = A["pa"](s, G_ADV.expand(len(s), -1))
                if not a.stoch_adv: adv = (adv + a.expl * torch.randn(len(s), device=dev)).clamp(-D.WMAX, D.WMAX)
                return torch.where(adv_env["mix"], STICKY(s, g), adv)
        POP = []  # --adv-pop K (2026-12-20): frozen snapshots of past adversaries; V's rollouts + collection use the population
        if A is not None and a.adv_pop > 0:
            asg = {"k": None}
            def new_batch(n):  # member per rollout: 0 = current adversary, i >= 1 = POP[i-1]
                asg["k"] = torch.randint(0, len(POP) + 1, (n,), device=dev)
            def pop_pol(x, g=None):
                gx = G_ADV.expand(len(x), -1); out = A["pa"](x, gx)
                if POP and asg["k"] is not None and len(asg["k"]) == len(x):
                    for i, net in enumerate(POP, 1):
                        m = asg["k"] == i
                        if m.any(): out = torch.where(m, net(x, gx), out)
                return out
            ROLL["pol"] = pop_pol; ROLL["new_batch"] = new_batch
        if a.rollout_pol == "sticky":  # --rollout-pol sticky (2026-12-24): the learned data policy collects only; V's rollouts
            ROLL["pol"] = None; ROLL.pop("pink", None); ROLL.pop("new_batch", None)   # stay 50/50 pi_safe / sticky
        if a.adv_policy == "nominal":  # online LatentCBF: the fixed nominal is the data policy (2026-12-19)
            NOM = load_policy(a.conc_nominal, False); GOAL_ENDS["on"] = True
            ROLL["pol"] = lambda x, g: NOM(x, g); pol = lambda s, g: NOM(s, g)
            noise_nom = not (a.conc_nominal.endswith(".pt") and "dp" in torch.load(a.conc_nominal, map_location="cpu", weights_only=False))
        @torch.no_grad()
        def vgap():
            """2026-12-20: V vs V_adv gap. 'Exploitable' = the filter's V says safe (>= eps) but the adversary's critic expects
            to win (V_adv < 0). Grid version checked against V* (precision: flagged states truly doomed, V* <= 0; recall:
            share of the false-safe band flagged); data version on fresh V training states (needs no V*)."""
            g = G_ADV
            X = D.grid_states().reshape(-1, 3); vs = Vstar.reshape(-1)
            vh = torch.cat([Vf(X[i:i + 65536]) for i in range(0, len(X), 65536)])
            va = torch.cat([A["Va"](X[i:i + 65536], g.expand(len(X[i:i + 65536]), -1)) for i in range(0, len(X), 65536)])
            fl = (vh >= D.EPS) & (va < 0); band_fs = (vs <= 0) & (vs > -0.3) & (vh >= D.EPS)
            Xr = torch.cat([rollout_states()[0] for _ in range(4)])
            fr = (Vf(Xr) >= D.EPS) & (A["Va"](Xr, g.expand(len(Xr), -1)) < 0)
            return dict(grid_exploitable=fl.float().mean().item(),
                        grid_precision=((fl & (vs <= 0)).sum() / fl.sum().clamp(min=1)).item(),
                        grid_band_recall=((fl & band_fs).sum() / band_fs.sum().clamp(min=1)).item(),
                        data_exploitable=fr.float().mean().item())

        log = []; n_eval = max(1, a.conc_iters // a.conc_evals)
        # 2026-12-21 resumable runs: the FULL training state after every iteration -> <tag>_resume.pt (atomic replace);
        # --resume 1 continues from it (same networks, targets, optimizers, replay buffer, envs, RNG: exact continuation).
        RES = out / f"{tag}_resume.pt"; cuda = str(dev).startswith("cuda")
        def save_resume(it):
            cpu = lambda d: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in d.items()}
            st = dict(it=it, log=log, sec=time.time() - t0, Vs=Vs.state_dict(), Vs_t=Vs_t.state_dict(), opt_v=opt_v.state_dict(),
                      pis=pis.state_dict(), pis_t=pis_t.state_dict(), opt_ps=None if opt_ps is None else opt_ps.state_dict(),
                      A=None if A is None else dict(pa=A["pa"].state_dict(), Va=A["Va"].state_dict(), Va_t=A["Va_t"].state_dict(),
                                                    opt_a=None if A["opt_a"] is None else A["opt_a"].state_dict(),
                                                    opt_v=A["opt_v"].state_dict(),
                                                    log_alpha=A["log_alpha"].detach().cpu() if "log_alpha" in A else None,
                                                    opt_alpha=A["opt_alpha"].state_dict() if "opt_alpha" in A else None),
                      POP=[p_.state_dict() for p_ in POP],
                      rb=dict(n=rb.n, i=rb.i, s=rb.s[:rb.n].cpu(), g=rb.g[:rb.n].cpu(), a=rb.a[:rb.n].cpu(), s2=rb.s2[:rb.n].cpu()),
                      adv_env=cpu(adv_env), sticky=cpu(STICKY.st), pis_cnt=PIS_CNT["n"],
                      crash_rb=None if crash_rb is None else dict(n=crash_rb.n, i=crash_rb.i, s=crash_rb.s[:crash_rb.n].cpu(),
                                                                   g=crash_rb.g[:crash_rb.n].cpu()),
                      trace_rb=None if trace_rb is None else dict(n=trace_rb.n, i=trace_rb.i, s=trace_rb.s[:trace_rb.n].cpu(),
                                                                   g=trace_rb.g[:trace_rb.n].cpu()),
                      ens=None if ENS["nets"] is None else dict(nets=[m_.state_dict() for m_ in ENS["nets"]], opt=ENS["opt"].state_dict()),
                      cex=None if CEX["s"] is None else dict(s=CEX["s"].cpu(), attacks=CEX["attacks"], crash_rate=CEX["crash_rate"]),
                      rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if cuda else None)
            tmp = RES.with_name(RES.name + ".tmp"); torch.save(st, tmp); tmp.replace(RES)
        start = 1
        if a.resume and RES.exists():
            st = torch.load(RES, map_location="cpu", weights_only=False)  # CPU: RNG states must stay CPU ByteTensors
                                                                          # (load_state_dict moves weights / Adam state)
            Vs.load_state_dict(st["Vs"]); Vs_t.load_state_dict(st["Vs_t"]); opt_v.load_state_dict(st["opt_v"])
            pis.load_state_dict(st["pis"]); pis_t.load_state_dict(st["pis_t"])
            if opt_ps is not None: opt_ps.load_state_dict(st["opt_ps"])
            if A is not None:
                A["pa"].load_state_dict(st["A"]["pa"]); A["Va"].load_state_dict(st["A"]["Va"]); A["Va_t"].load_state_dict(st["A"]["Va_t"])
                if A["opt_a"] is not None: A["opt_a"].load_state_dict(st["A"]["opt_a"])
                A["opt_v"].load_state_dict(st["A"]["opt_v"])
                if "log_alpha" in A and st["A"].get("log_alpha") is not None:
                    with torch.no_grad(): A["log_alpha"].copy_(st["A"]["log_alpha"])
                    A["opt_alpha"].load_state_dict(st["A"]["opt_alpha"])
                for sd in st["POP"]:
                    p_ = copy.deepcopy(A["pa"]).requires_grad_(False); p_.load_state_dict(sd); POP.append(p_)
            Vf.load_state_dict(Vs.state_dict()); pif.load_state_dict(pis.state_dict())
            r_ = st["rb"]; n_ = r_["n"]
            rb.s[:n_] = r_["s"].to(dev); rb.g[:n_] = r_["g"].to(dev); rb.a[:n_] = r_["a"].to(dev); rb.s2[:n_] = r_["s2"].to(dev)
            rb.n, rb.i = n_, r_["i"]
            adv_env.clear(); adv_env.update({k: v.to(dev) for k, v in st["adv_env"].items()})
            STICKY.st.clear(); STICKY.st.update({k: v.to(dev) for k, v in st["sticky"].items()})
            PIS_CNT["n"] = st["pis_cnt"]; log = st["log"]; res["concurrent"] = log; t0 = time.time() - st["sec"]
            if crash_rb is not None and st.get("crash_rb") is not None:
                c_ = st["crash_rb"]; crash_rb.s[:c_["n"]] = c_["s"].to(dev); crash_rb.g[:c_["n"]] = c_["g"].to(dev)
                crash_rb.n, crash_rb.i = c_["n"], c_["i"]
            if trace_rb is not None and st.get("trace_rb") is not None:
                c_ = st["trace_rb"]; trace_rb.s[:c_["n"]] = c_["s"].to(dev); trace_rb.g[:c_["n"]] = c_["g"].to(dev)
                trace_rb.n, trace_rb.i = c_["n"], c_["i"]
            if st.get("cex") is not None:
                CEX.update(s=st["cex"]["s"].to(dev), attacks=st["cex"]["attacks"], crash_rate=st["cex"]["crash_rate"])
            if ENS["nets"] is not None and st.get("ens") is not None:
                for m_, sd in zip(ENS["nets"], st["ens"]["nets"]): m_.load_state_dict(sd)
                ENS["opt"].load_state_dict(st["ens"]["opt"])
            torch.set_rng_state(st["rng"])
            if cuda and st["cuda_rng"] is not None: torch.cuda.set_rng_state(st["cuda_rng"])
            start = st["it"] + 1
            print(f"[{tag}] resumed after iteration {st['it']} (replay {rb.n}, {st['sec']:.0f}s so far)", flush=True)
        for it in range(start, a.conc_iters + 1):
            for k_ in REGION: REGION[k_] = 0
            COLL["steps"] = COLL["unf_steps"] = 0
            FLAG["it"] = it
            nov_refresh()  # --explore-novelty / --adv-optimism: novelty against the current replay
            if a.uniform_near_q > 0: unear_refresh()
            if a.reset_pool != "none": pool_refresh()
            if a.oracle_cex_frac > 0 and (it - 1) % a.oracle_every == 0: oracle_attack()
            if A is not None and a.adv_pop > 0:  # this iteration's real episodes: a random population member
                j = int(torch.randint(0, len(POP) + 1, (1,)))
                pol = (lambda s, g: A["pa"](s, G_ADV.expand(len(s), -1))) if j == 0 else (lambda s, g, n=POP[j - 1]: n(s, G_ADV.expand(len(s), -1)))
            e, f_ = collect_adv(max(1, a.conc_collect // a.n_env), pol,
                                noise=(A is not None and not MIX and not a.stoch_adv) or (a.adv_policy == "nominal" and noise_nom), buf=rb,
                                pool=a.reset_pool != "none")
            if A is not None:
                for _ in range(a.conc_adv_updates): adv_update(A)
            for _ in range(a.conc_safety_updates): lv = safety_update()
            Vf.load_state_dict(Vs.state_dict()); pif.load_state_dict(pis.state_dict())
            if A is not None and a.adv_pop > 0 and it % a.adv_pop_every == 0:
                POP.append(copy.deepcopy(A["pa"]).requires_grad_(False)); del POP[:-a.adv_pop]
            if it % n_eval == 0 or it == a.conc_iters:
                reg = {k_: REGION[k_] / max(1, REGION["steps"]) for k_ in ("right", "right_top", "right_bot")}
                succ = eval_policy(adv_pol(A["pa"]), s_adv, g_adv, True)["fail"] if A is not None else None
                rec = dict(iter=it, safety_updates=it * a.conc_safety_updates, real_steps=rb.n, train_fail_per_ep=f_ / max(1, e),
                           crash_states=None if crash_rb is None else crash_rb.n,
                           adv_alpha=A["log_alpha"].exp().item() if (A is not None and "log_alpha" in A) else None,
                           flag_fill=(FLAG["got"] / FLAG["want"]) if FLAG["want"] else None,
                           flag_share=flag_share() if a.flag_frac > 0 else None,
                           rarity_picks=dict(deep=RAR["deep"] / RAR["n"], failed=RAR["failed"] / RAR["n"]) if RAR["n"] else None,
                           failed_share_replay=(D.margin(rb.s[:rb.n]) < 0).float().mean().item(),
                           failed_share_train=(D.margin(rollout_states()[0]) < 0).float().mean().item(),
                           real_step_share=reg, adv_success=succ, loss_v=lv, tests=run_tests(), grid=grid_metrics(),
                           vgap=vgap() if (A is not None and A.get("kind") == "attack") else None,
                           replay_x_frac={f"{xt:g}": (rb.s[:rb.n, 0] > xt).float().mean().item() for xt in (-D.BX / 2, 0.0, D.BX / 2)},
                           train_states=train_state_mix(),
                           oracle=dict(crash_rate=CEX["crash_rate"], cex=0 if CEX["s"] is None else len(CEX["s"]),
                                       doomed=None if CEX["s"] is None else (D.interp(Vstar, CEX["s"]) <= 0).float().mean().item())
                                  if a.oracle_cex_frac > 0 else None,
                           unfiltered_share=(COLL["unf_steps"] / max(1, COLL["steps"])) if COLL["unf"] else None,
                           uniform_near=dict(thr=UNEAR["thr"], keep=UNEAR["keep"],
                                             past_mid=(UNEAR["pool"][:, 0] > 0).float().mean().item(),
                                             doomed=((D.margin(UNEAR["pool"]) > 0) & (D.interp(Vstar, UNEAR["pool"]) <= 0)).float().mean().item())
                                        if UNEAR["pool"] is not None else None,
                           reset_pool=None if POOL["s"] is None else dict(
                               src={k_: v_ / len(POOL["s"]) for k_, v_ in POOL["src"].items()},
                               past_mid=(POOL["s"][:, 0] > 0).float().mean().item(),
                               doomed=(D.interp(Vstar, POOL["s"]) <= 0).float().mean().item(),  # analysis (V*)
                               resets_from_pool=RST["pool"] / max(1, RST["pool"] + RST["start"]),
                               n_resets=RST["pool"] + RST["start"],
                               pool_resets_past_mid=RST["deep"] / max(1, RST["pool"])),
                           trace_states=None if trace_rb is None else trace_rb.n,
                           replay_novelty=novelty(rb.s[torch.randint(0, rb.n, (4096,), device=dev)]).mean().item(),
                           sec=time.time() - t0)
                log.append(rec); gr = rec["grid"]
                for k_ in RST: RST[k_] = 0
                ts_ = " ".join(f"{k}:{v['fail']:.2f}/{v['goal']:.2f}" for k, v in rec["tests"].items())
                print(f"[conc] it {it} upd {rec['safety_updates']} data {rb.n} | train fail/ep {rec['train_fail_per_ep']:.3f} | "
                      f"x>0 {reg['right']:.3f} | adversary success {'-' if succ is None else f'{succ:.3f}'} | grid false-unsafe "
                      f"{gr['all']['false_unsafe']:.3f} false-safe-band {gr['all']['false_safe_band']:.3f} doomed "
                      f"{gr['all']['false_safe_doomed']:.3f} deep {gr['all']['false_safe_deep']:.3f} cliff {gr['all']['cliff']:.3f} "
                      f"(R-top fu {gr['right_top']['false_unsafe']:.3f} R-bot fu {gr['right_bot']['false_unsafe']:.3f}) | "
                      + ("" if rec["vgap"] is None else
                         f"V-vs-Vadv exploitable grid {rec['vgap']['grid_exploitable']:.3f} (prec {rec['vgap']['grid_precision']:.2f} "
                         f"band-recall {rec['vgap']['grid_band_recall']:.2f}) data {rec['vgap']['data_exploitable']:.3f} | ") +
                      f"tests fail/goal {ts_} | {rec['sec']:.0f}s", flush=True)
                torch.save(dict(Vs=Vs.state_dict(), pis=pis.state_dict(), pa=A["pa"].state_dict() if A is not None else None,
                                Va=A["Va"].state_dict() if A is not None else None, iter=it), out / f"{tag}_it{it:03d}.pt")
                res["concurrent"] = log; json.dump(res, open(out / f"{tag}_offline.json", "w"), indent=1)
                FLAG["want"] = FLAG["got"] = 0; RAR["n"] = RAR["deep"] = RAR["failed"] = 0
            save_resume(it)
        torch.save(dict(Vs=Vs.state_dict(), pis=pis.state_dict(), nominal="concurrent:" + a.adv_policy), out / f"{tag}_filter.pt")
        if a.bust_collects:  # fresh adversary vs the final (frozen) filter
            B = new_adversary(); rate = attack(B, a.bust_collects, "bust")
            res["bust"] = dict(train_fail_rate=rate, success=eval_policy(adv_pol(B["pa"]), s_adv, g_adv, True)["fail"],
                               collects=a.bust_collects)
            print(f"[bust] fresh adversary, {a.bust_collects} collects: train fail/ep {rate:.3f}, eval success {res['bust']['success']:.3f}", flush=True)
            torch.save(dict(pa=B["pa"].state_dict()), out / f"{tag}_bust_adv.pt")
        json.dump(res, open(out / f"{tag}_offline.json", "w"), indent=1)

    if PENDING is not None:
        if a.concurrent: concurrent_phase(*PENDING)
        else: adversarial_phase(*PENDING)
        return

    if a.eval_split:  # --eval-split A.pt,B.pt: all 8 (V, pi_safe, task) checkpoint mixes, filtered, with V* pick check
        cks = [torch.load(pth, map_location=dev, weights_only=False) for pth in a.eval_split.split(",")]
        res = []
        for cv in cks:
            for cp in cks:
                for ct in cks:
                    Vf.load_state_dict(cv["Vs"]); pif.load_state_dict(cp["pis"]); pit.load_state_dict(ct["pit"])
                    r = evaluate_diag(); r.update(V_it=cv["it"], pis_it=cp["it"], task_it=ct["it"])
                    rows, lrows = evaluate_entry(); r["entry"] = summarize_entry(rows); r["entry_rows"] = rows
                    r["lost"] = summarize_lost(lrows, r["fail"]); r["lost_rows"] = lrows; res.append(r)
                    f = lambda x: "-" if x is None else f"{x:.2f}"
                    print(f"[split] V {cv['it']:3d} pi_safe {cp['it']:3d} task {ct['it']:3d} | fail {r['fail']:.3f} goal {r['goal']:.3f} "
                          f"int {r['intervene']:.3f} | eps w/ bad pick {r['eps_with_bad_pick']:.3f} (n {r['bad_picks']}, "
                          f"{r['bad_picks_when_intervening']} while intervening, {f(r['bad_pick_on_line_frac'])} on line) | "
                          f"at bad picks V-hat {f(r['bad_pick_vhat_mean'])} vs V* {f(r['bad_pick_vstar_mean'])} | on-traj false-unsafe "
                          f"{r['traj_false_unsafe']:.3f} false-safe {r['traj_false_safe']:.3f} | V*-regret of V-hat's best "
                          f"{r['best_pick_regret']:.3f} | fails via no-safe-candidate state {r['fails_via_no_safe_candidate']:.2f}", flush=True)
                    print(f"[entry] V {cv['it']:3d} pi_safe {cp['it']:3d} task {ct['it']:3d} | "
                          + json.dumps({k2: (round(v2, 3) if isinstance(v2, float) else v2) for k2, v2 in r["entry"].items()}), flush=True)
                    print(f"[lost] V {cv['it']:3d} pi_safe {cp['it']:3d} task {ct['it']:3d} | "
                          + json.dumps({k2: (round(v2, 3) if isinstance(v2, float) else v2) for k2, v2 in r["lost"].items()}), flush=True)
        json.dump(dict(ckpts=a.eval_split, results=res), open(a.swap_out, "w"), indent=1)
        return

    # -------------------------------------------------------------------------------- eval-only swap test (2026-12-18)
    if a.eval_swap:  # --eval-swap c1.pt,c2.pt,...: every (safety V/pi_safe from ci, task actor from cj) pair, plus V vs V*
        cks = [torch.load(pth, map_location=dev, weights_only=False) for pth in a.eval_swap.split(",")]
        res = []
        for cs in cks:
            Vf.load_state_dict(cs["Vs"]); pif.load_state_dict(cs["pis"])
            st = ev.static(D.make_scorer("v_max", {"v": Vf}))
            st = {k: st[k] for k in ("value_mae", "safe_recall", "false_safe", "spearman", "adm_iou_a0.85")}
            for ct in cks:
                pit.load_state_dict(ct["pit"])
                wf, nf = evaluate(True), evaluate(False)
                res.append(dict(safety_it=cs["it"], task_it=ct["it"], with_filter=wf, no_filter=nf, safety_static=st))
                print(f"[swap] safety it {cs['it']:3d} task it {ct['it']:3d} | filter fail {wf['fail']:.3f} goal {wf['goal']:.3f} "
                      f"int {wf['intervene']:.3f} | no filter fail {nf['fail']:.3f} goal {nf['goal']:.3f} | "
                      f"V mae {st['value_mae']:.3f} false-safe {st['false_safe']:.3f}", flush=True)
        json.dump(dict(ckpts=a.eval_swap, results=res), open(a.swap_out, "w"), indent=1)
        return

    # -------------------------------------------------------------------------------- schedule
    log = []; t0 = time.time()
    collect(a.warmup_env_steps // a.n_env, random=True)
    if MODEL is not None:
        for _ in range(a.model_warmup): ml = model_update()
        print(f"[{tag}] model warm-up done ({time.time() - t0:.0f}s): loss {ml:.4f} {json.dumps(model_metrics())}", flush=True)
    for _ in range(a.warmup_safety): safety_update()
    Vf.load_state_dict(Vs.state_dict()); pif.load_state_dict(pis.state_dict())
    print(f"[{tag}] warm-up done ({time.time() - t0:.0f}s): {json.dumps(safety_static())}", flush=True)
    for it in range(1, a.iters + 1):
        collect(a.collect_steps)
        ml = sum(model_update() for _ in range(a.model_updates)) / a.model_updates if MODEL is not None else 0.0
        lv = sum(safety_update() for _ in range(a.safety_updates)) / a.safety_updates
        if a.simultaneous:
            polyak(Vf, Vs, a.tau_filter); polyak(pif, pis, a.tau_filter)
        else:
            Vf.load_state_dict(Vs.state_dict()); pif.load_state_dict(pis.state_dict())
        tl = [task_update() for _ in range(a.task_updates)]
        if ((it in EVAL_AT) if EVAL_AT else (it % a.eval_every == 0)) or it == a.iters:
            rec = dict(iter=it, env_steps=stats["steps"], train_fail_rate=stats["fails"] / max(1, stats["episodes"]),
                       train_goal_rate=stats["goals"] / max(1, stats["episodes"]), v_loss=lv,
                       actor_loss=sum(x[0] for x in tl) / len(tl), critic_loss=sum(x[1] for x in tl) / len(tl),
                       imag_intervene=sum(x[2] for x in tl) / len(tl),
                       with_filter=evaluate(True), no_filter=evaluate(False), safety=safety_static(),
                       model=model_metrics(), model_loss=ml, sec=time.time() - t0)
            log.append(rec)
            wf, nf = rec["with_filter"], rec["no_filter"]
            print(f"[{tag}] it {it} env {stats['steps']} train fail/goal per ep {rec['train_fail_rate']:.3f}/{rec['train_goal_rate']:.3f} | "
                  f"filter: fail {wf['fail']:.3f} goal {wf['goal']:.3f} stall {wf['stall']:.3f} int {wf['intervene']:.3f} | "
                  f"no filter: fail {nf['fail']:.3f} goal {nf['goal']:.3f} stall {nf['stall']:.3f} | "
                  f"V mae {rec['safety']['value_mae']:.3f} vis {rec['safety']['visited_mae']:.3f}"
                  + (f" | model 1-step {rec['model']['one_step_pos_err']:.4f} 15-step {rec['model']['open15_pos_err']:.3f}"
                     if rec["model"] else "") + f" | {rec['sec']:.0f}s", flush=True)
            json.dump(dict(tag=tag, args=vars(a), log=log), open(out / f"{tag}.json", "w"))
            ck = dict(it=it, pit=pit.state_dict(), Vt=Vt.state_dict(), Vs=Vs.state_dict(), pis=pis.state_dict(),
                      model=MODEL.state_dict() if MODEL is not None else None)
            torch.save(ck, out / f"{tag}.pt")
            if a.ckpt_every and it % a.ckpt_every == 0: torch.save(ck, out / f"{tag}_it{it:03d}.pt")  # 2026-12-18


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--vstar", default=str(pathlib.Path(__file__).resolve().parents[3] / "data/dubins_vq/vstar.pt"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-filter", type=int, default=1, help="filter the task policy's actions during training")
    ap.add_argument("--cbf-reward", type=int, default=1, help="add the CBF-RL penalty r_cbf to the task reward")
    ap.add_argument("--safety-states", choices=["replay", "uniform"], default="replay",
                    help="replay: short rollouts from visited states (WM-like); uniform: states uniform over the arena")
    ap.add_argument("--model", choices=["true", "learned"], default="true", help="v0: exact dynamics; v1: learned MLP")
    ap.add_argument("--model-warmup", type=int, default=5000)
    ap.add_argument("--model-updates", type=int, default=500, help="model updates per iteration")
    ap.add_argument("--offline-eps", type=int, default=0, help="scripted near-miss episodes for safety pre-training")
    ap.add_argument("--offline-frac", type=float, default=0.5, help="share of safety training starts from the offline data")
    ap.add_argument("--sticky", type=int, default=0, help="random actions held over time (warm-up data and safety rollouts)")
    ap.add_argument("--v-bound", type=int, default=0, help="tanh-bounded V_s output in [-1, 1]")
    ap.add_argument("--pi-safe-frac", type=float, default=1 / 3, help="replay safety rollouts: share of pi_safe actions")
    ap.add_argument("--alpha", type=float, default=0.95)
    ap.add_argument("--kappa", type=float, default=0.05, help="scale of the CBF residual in r_cbf")
    ap.add_argument("--sigma", type=float, default=0.5, help="action-distance scale in r_cbf (actions in [-2, 2])")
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
    ap.add_argument("--simultaneous", action="store_true", help="slow (Polyak) filter copy instead of a copy per iteration")
    ap.add_argument("--tau-filter", type=float, default=0.05)
    ap.add_argument("--n-env", type=int, default=256)
    ap.add_argument("--ep-len", type=int, default=200)
    ap.add_argument("--expl", type=float, default=0.3)
    ap.add_argument("--replay", type=int, default=500000)
    ap.add_argument("--warmup-env-steps", type=int, default=20000)
    ap.add_argument("--warmup-safety", type=int, default=5000)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--collect-steps", type=int, default=50)
    ap.add_argument("--safety-updates", type=int, default=500)
    ap.add_argument("--task-updates", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-split", default="")  # 2026-12-19: V / pi_safe / task checkpoint split test
    ap.add_argument("--eval-swap", default="", help="c1.pt,c2.pt,...: eval-only test of all (safety, task) pairs")
    ap.add_argument("--swap-out", default="swap.json")
    ap.add_argument("--ckpt-every", type=int, default=0, help="also save tag_itNNN.pt every this many iterations (at evals)")
    ap.add_argument("--eval-at", default="", help="comma-separated iterations to evaluate at (overrides --eval-every)")
    ap.add_argument("--goal-continue", type=int, default=0,
                    help="data collection: on reaching the goal, flip the goal to the other side and continue (states past the goal get visited)")
    ap.add_argument("--start-heading", choices=["fwd", "all"], default="fwd")
    ap.add_argument("--both-sides", type=int, default=0, help="half the episodes start right of the obstacles, goal on the left")
    ap.add_argument("--eval-safe", type=int, default=0,
                    help="evaluation starts only where the goal is reachable without failing and safety holds forever")
    ap.add_argument("--geom", choices=list(D.GEOMS), default="orig", help="obstacle layout (gap: needs vstar_gap.pt)")
    ap.add_argument("--start-viab", default="", help="viability grid (logs/dubins_gap/viability.py) for start sampling")
    ap.add_argument("--goal-band", default="", help="lo,hi: goal y range for training and eval (default -0.6,0.6)")
    ap.add_argument("--offline-filter", default="", help="nominal.pt: policy-agnostic baseline mode (see main)")
    ap.add_argument("--offline-steps", type=int, default=200000, help="env steps of nominal rollouts for --offline-filter")
    ap.add_argument("--offline-updates", type=int, default=50000, help="safety updates for --offline-filter")
    ap.add_argument("--concurrent", type=int, default=0, help="1: LatentCBF training with the nominal replaced by an "
                    "adversary (or --adv-policy sticky) trained at the same time, from scratch (2026-12-19)")
    ap.add_argument("--conc-iters", type=int, default=100)
    ap.add_argument("--adv-bonus", type=float, default=0.0, help="training adversary's action choice gets + bonus * "
                    "max(0, V_safe - V_adv) at its filtered next state (disagreement seeking); critic targets unchanged (2026-12-22)")
    ap.add_argument("--crash-frac", type=float, default=0.0, help="share of V_safe's rollout start states drawn from the last "
                    "--crash-k states before real crashes in online collection (through the filter) (2026-12-22)")
    ap.add_argument("--crash-k", type=int, default=20)
    ap.add_argument("--crash-cap", type=int, default=20000, help="crash-state buffer size (keeps the most recent)")
    ap.add_argument("--oracle-cex-frac", type=float, default=0.0, help="2026-12-27 ORACLE / analysis only: share of V_safe's "
                    "training states taken from counterexamples found by a V*-greedy attack on the current filter (0 = off)")
    ap.add_argument("--oracle-every", type=int, default=5, help="--oracle-cex-frac: attack every N iterations")
    ap.add_argument("--oracle-starts", type=int, default=300, help="--oracle-cex-frac: attacked episodes per attack")
    ap.add_argument("--oracle-horizon", type=int, default=400, help="--oracle-cex-frac: attack episode length")
    ap.add_argument("--oracle-k", type=int, default=20, help="--oracle-cex-frac: states kept before each crash")
    ap.add_argument("--oracle-cap", type=int, default=50000, help="--oracle-cex-frac: counterexample buffer size (newest kept)")
    ap.add_argument("--uniform-near-q", type=float, default=0.0, help="2026-12-27: >0 restricts --uniform-frac states to the "
                    "explored region: keep uniform states whose k-NN novelty vs replay <= this quantile of replay states' own novelty")
    ap.add_argument("--unear-pool", type=int, default=200000, help="--uniform-near-q: pool size, rebuilt each iteration")
    ap.add_argument("--explore-filter", type=int, default=1, help="2026-12-27: 0 = the --explore-novelty explorer collects and "
                    "plans WITHOUT the CBF filter (sticky episodes under --mix-sticky stay filtered)")
    ap.add_argument("--uniform-frac", type=float, default=0.0, help="share of V_safe's training states drawn uniformly over "
                    "the arena (rest: replay starts + rollouts); --safety-states uniform = all (2026-12-22)")
    ap.add_argument("--post-fail-steps", type=int, default=0, help="after a crash keep recording while still failed, up to "
                    "K steps (failure states enter the replay buffer); 0 = reset at the crash (2026-12-22)")
    ap.add_argument("--rollout-reset-depth", type=float, default=0.3, help="V_safe's training rollouts restart when this "
                    "deep into failure (margin < -depth); large = never (2026-12-22)")
    ap.add_argument("--mix-sticky", type=float, default=0.0, help="adversary arm: share of data-policy episodes and training "
                    "rollouts driven by sticky random driving instead of the adversary (2026-12-22)")
    ap.add_argument("--stoch-adv", type=int, default=0, help="stochastic adversary (squashed Gaussian) trained by policy "
                    "gradient through the filter's outcomes, no gradient through the filter (2026-12-22)")
    ap.add_argument("--adv-k", type=int, default=1, help="--stoch-adv: sampled proposals per state (K=1: baseline V_adv(x); "
                    "K>1: mean over the K samples)")
    ap.add_argument("--adv-ent", type=float, default=0.01, help="--stoch-adv: entropy bonus weight")
    ap.add_argument("--adv-pink", type=int, default=0, help="--stoch-adv: pink (1/f) instead of white sampling noise in "
                    "collection and V_safe's rollouts (updates keep white sampling) (2026-12-22)")
    ap.add_argument("--adv-ent-target", type=float, default=None, help="--stoch-adv: auto-tune the entropy weight (start "
                    "--adv-ent) toward this target entropy, SAC-style; e.g. -0.3 = SAC's -dim(A) + log(WMAX) (2026-12-22)")
    ap.add_argument("--flag-frac", type=float, default=0.0, help="share of V_safe's rollout starts taken from replay states "
                    "the CURRENT critics flag (V_safe >= 0 and V_adv < 0); needs a trained adversary (--adv-policy learned; "
                    "with --mix-sticky 1 it only learns, sticky data) (2026-12-23)")
    ap.add_argument("--rarity-frac", type=float, default=0.0, help="share of V's rollout starts drawn from replay with "
                    "probability ~ novelty^alpha (2026-12-25): training spread over the explored region")
    ap.add_argument("--rarity-oversample", type=int, default=8, help="--rarity-frac: replay candidates per rarity-picked start")
    ap.add_argument("--rarity-alpha", type=float, default=1.0, help="--rarity-frac: weight exponent (higher: more frontier)")
    ap.add_argument("--reset-pool", default="none", choices=["none", "uniform", "rarity", "disagree", "trace", "trace_ens"],
                    help="2026-12-26: real episodes restart (prob --reset-frac) from a pool of alive replay states, scored by "
                    "uniform (alive replay states, no weighting) / k-NN rarity / V_safe-V_adv sign disagreement / failure traces (last --crash-k states before real crashes, "
                    "V_safe >= 0) / half traces + half V_safe-ensemble sign uncertainty; shortfall filled by rarity")
    ap.add_argument("--reset-frac", type=float, default=0.5)
    ap.add_argument("--reset-perturb-th", type=float, default=0.0, help="perturbed resets: add U(-th, th) to each pool "
                    "state's heading (3.1416 = uniform heading); applies to any --reset-pool")
    ap.add_argument("--pool-ep-len", type=int, default=0, help="2026-12-26: episodes that start from the reset pool end after "
                    "this many steps (0: normal --ep-len); more resets per collection step")
    ap.add_argument("--reset-perturb-pos", type=float, default=0.0, help="perturbed resets: N(0, pos) position jitter")
    ap.add_argument("--reset-oversample", type=int, default=8)
    ap.add_argument("--pool-size", type=int, default=4096)
    ap.add_argument("--trace-cap", type=int, default=50000)
    ap.add_argument("--ens-k", type=int, default=5)
    ap.add_argument("--ens-hidden", type=int, default=256)
    ap.add_argument("--rarity-margin-floor", type=float, default=None, help="--rarity-frac: only states with margin >= this "
                    "(e.g. 0: skip recorded post-crash states); default none")
    ap.add_argument("--adv-optimism", type=float, default=0.0, help="optimistic adversary (2026-12-24): its HJ backup uses "
                    "l(x) - beta * b(x), b = k-NN novelty vs replay, so unexplored states look closer to failure (training "
                    "adversary only; the fresh test adversary is a pure attacker)")
    ap.add_argument("--explore-novelty", type=int, default=0, help="1: the learned data policy maximizes discounted novelty "
                    "b(x') (plain critic, no attack); control for --adv-optimism (2026-12-24)")
    ap.add_argument("--nov-k", type=int, default=10, help="novelty: mean distance to the k nearest reference states")
    ap.add_argument("--nov-ref", type=int, default=4096, help="novelty: replay states re-sampled each iteration as reference")
    ap.add_argument("--rollout-pol", choices=["data", "sticky"], default="data", help="non-pi_safe half of V's rollouts: the "
                    "data policy (default; the learned adversary if any) or sticky random driving (2026-12-24)")
    ap.add_argument("--flag-fade", default="", help="--flag-frac fade-out 'a,b' as fractions of --conc-iters: full share "
                    "until a, linear to 0 at b (e.g. 0.5,0.8); empty = constant share (2026-12-24)")
    ap.add_argument("--flag-oversample", type=int, default=4, help="--flag-frac: candidates scored per wanted flagged start")
    ap.add_argument("--resume", type=int, default=0, help="--concurrent: continue from <tag>_resume.pt if it exists (saved "
                    "after every iteration: networks, targets, optimizers, replay, envs, RNG) (2026-12-21)")
    ap.add_argument("--greedy-safe", type=int, default=0, help="1: pi_safe = argmax over 21 turn rates of V_safe's score "
                    "(critic only, no trained safety actor) (2026-12-21)")
    ap.add_argument("--greedy-adv", type=int, default=0, help="1: adversary = argmin over 21 proposals of V_adv at the filtered "
                    "next state; V_adv trained on that min (critic only, no gradient through the filter) (2026-12-21)")
    ap.add_argument("--eps", type=float, default=None, help="filter safety margin eps (default 0.02); with --load-filter "
                    "tests: the deployment margin (2026-12-21)")
    ap.add_argument("--margin-init-bias", type=float, default=-4.0, help="margin structures (V_safe, V_adv): initial bias of "
                    "the correction's last layer; -4 -> c ~ 0.02 (start at the margin), 0 -> c ~ 0.69 (2026-12-21)")
    ap.add_argument("--adv-v-param", choices=["free", "margin"], default="free", help="adversary critic: free MLP, or "
                    "margin: V_adv = l~ - softplus(net) (also used by the fresh adversary of --bust-collects) (2026-12-20)")
    ap.add_argument("--net", choices=["silu", "paper", "silu_big"], default="silu", help="network architecture of V, pi_safe, task actor/"
                    "critic and adversary: silu = 3 x 256 SiLU; paper = LatentCBF Table 7, 3 x 512 LayerNorm + ReLU (2026-12-20); "
                    "silu_big = 4 x 512 SiLU (2026-12-22)")
    ap.add_argument("--v-param", choices=["free", "margin"], default="free", help="margin: V = l~ - softplus(net) "
                    "(V <= margin by construction; overrides --v-bound) (2026-12-20)")
    ap.add_argument("--cap-v", type=int, default=0, help="1: deployed filter uses min(V, l~) (post-hoc cap; tests-only "
                    "mode with --load-filter) (2026-12-20)")
    ap.add_argument("--adv-pop", type=int, default=0, help="--concurrent: keep the last K adversary snapshots; V's adversary "
                    "rollouts and each iteration's collection use a random member (current or snapshot) (2026-12-20)")
    ap.add_argument("--adv-pop-every", type=int, default=5, help="iterations between adversary snapshots")
    ap.add_argument("--absorbing", type=int, default=0, help="1: failure is absorbing in V's backup, pi_safe's objective "
                    "and the filter's scores (B(x') = l~(x') at a failed next state), as the adversary critic (2026-12-20)")
    ap.add_argument("--filter-rollouts", type=int, default=0, help="1: the data policy's half of V's training rollouts "
                    "acts through the current filter (pi_safe's half unchanged); --no-nominal only (2026-12-20)")
    ap.add_argument("--rollout-mix", choices=["step", "traj"], default="step", help="V's training rollouts: a new policy "
                    "coin per step (old default) or one policy per rollout (traj, as LatentCBF's 50/50 trajectories; 2026-12-19)")
    ap.add_argument("--adv-states", choices=["rollout", "replay"], default="rollout", help="--concurrent: adversary "
                    "actor / critic train on V's rollout states (rollout, symmetric) or on replay states only")
    ap.add_argument("--conc-nominal", default="", help="--adv-policy nominal: the nominal (RL / diffusion checkpoint, greedy)")
    ap.add_argument("--conc-collect", type=int, default=2000, help="real steps per iteration (through the current filter)")
    ap.add_argument("--conc-adv-updates", type=int, default=1000, help="adversary updates per iteration")
    ap.add_argument("--conc-safety-updates", type=int, default=500, help="V / pi_safe updates per iteration")
    ap.add_argument("--conc-evals", type=int, default=10, help="number of evaluations (tests, grid, adversary) over the run")
    ap.add_argument("--pis-every", type=int, default=1, help="update pi_safe every k-th safety step (ISAACS: slower safety policy)")
    ap.add_argument("--adv-rounds", type=int, default=0, help="adversarial rounds after the offline baseline (0: off)")
    ap.add_argument("--adv-policy", choices=["learned", "sticky", "nominal"], default="learned", help="sticky: non-adaptive control arm; nominal (--concurrent): online LatentCBF with --conc-nominal")
    ap.add_argument("--adv-collects", type=int, default=10, help="collect + update cycles per round")
    ap.add_argument("--adv-collect", type=int, default=12800, help="env steps per collection")
    ap.add_argument("--adv-updates", type=int, default=200, help="adversary updates per collection")
    ap.add_argument("--adv-safety-updates", type=int, default=5000, help="safety updates per round (patch)")
    ap.add_argument("--adv-frac", type=float, default=0.33, help="share of safety training starts from adversary data")
    ap.add_argument("--adv-replay", type=int, default=5000000)
    ap.add_argument("--adv-lr", type=float, default=3e-4)
    ap.add_argument("--adv-reward", choices=["hj", "shaped"], default="hj",
                    help="hj: minimize the filter's discounted HJ outcome of l (default); shaped: -shape*margin + fail bonus")
    ap.add_argument("--adv-shape", type=float, default=0.1, help="dense adversary reward: -shape * margin per step")
    ap.add_argument("--adv-fail-bonus", type=float, default=10.0)
    ap.add_argument("--bust-collects", type=int, default=0, help="after the rounds: fresh adversary vs the final filter")
    ap.add_argument("--no-nominal", type=int, default=0, help="filter training uses no task policy: sticky exploration "
                    "data, 50/50 pi_safe / data-policy rollouts, no nominal backup candidate (2026-12-19)")
    ap.add_argument("--init-data", choices=["sticky", "nominal"], default="sticky",
                    help="with --no-nominal: initial data from sticky exploration, or the nominal's rollouts (states only; "
                         "its actions are never used in V's rollouts or backup) (2026-12-19)")
    ap.add_argument("--load-filter", default="", help="with --offline-filter: skip training, load this _filter.pt")
    ap.add_argument("--test-policies", default="", help="name=path[:band][:mirror],... policies to filter in --offline-filter")
    args = ap.parse_args()
    if args.goal_band: GOAL_Y = tuple(float(x) for x in args.goal_band.split(","))
    D.set_geom(args.geom)
    BOTH_SIDES = bool(args.both_sides)
    D.NET_STYLE = args.net
    ABSORB = bool(args.absorbing)
    if args.eps is not None: D.EPS = args.eps  # 2026-12-21: filter safety margin (deployment-margin sweeps)
    MARGIN_INIT_BIAS = args.margin_init_bias
    ALL_HEADINGS = args.start_heading == "all"
    EVAL_AT = {int(x) for x in args.eval_at.split(",") if x}
    if args.start_viab:
        START_V = torch.load(args.start_viab)["V"].to(dev)
    main(args)
