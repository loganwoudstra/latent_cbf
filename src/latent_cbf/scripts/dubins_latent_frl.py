"""Filter-aware task RL on Dubins in the latent space of the Dubins Dreamer WM: v2 (2026-12-16).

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


class RewardHead(nn.Module):
    def __init__(self):
        super().__init__(); self.n = LV.mlp(2 * ZD + 2)
    def forward(self, z, z2, g):
        return self.n(torch.cat([z, z2, g / D.B], -1)).squeeze(-1)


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
def sample_starts(n, Vstar, gen=None):
    out = []
    while sum(len(o) for o in out) < n:
        u = torch.rand(4 * n, 3, device=dev, generator=gen)
        s = torch.stack([-D.B + 1.5 * u[:, 0], (2 * u[:, 1] - 1) * D.B, (2 * u[:, 2] - 1) * math.pi / 3], -1)
        out.append(s[D.interp(Vstar, s) > 0.05])
    s = torch.cat(out)[:n]
    g = torch.stack([torch.full((n,), 1.3, device=dev), (2 * torch.rand(n, device=dev, generator=gen) - 1) * 0.6], -1)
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
            elif not (-D.B <= self.x[i, 0] <= D.B and -D.B <= self.x[i, 1] <= D.B): out[i] = True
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


# ------------------------------------------------------------------------------------------------ main
def main(a):
    global LM
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True); torch.manual_seed(a.seed)
    tag = f"f{a.train_filter}_r{a.cbf_reward}" + (f"_{a.tag}" if a.tag else "") + f"_s{a.seed}"
    LM = LV.LatentModel(LV.load_wm(a.rssm))
    Vstar = torch.load(a.vstar)["V"].to(dev)  # obstacle-only grid value (metrics and start sampling only)
    g_eval = torch.Generator(device=dev); g_eval.manual_seed(7)
    s_eval, goal_eval = sample_starts(a.n_eval, Vstar, g_eval)

    Vs, pis = BoundedV().to(dev), SafeActor().to(dev)
    Vs_t, pis_t, Vf, pif = (copy.deepcopy(m) for m in (Vs, pis, Vs, pis))
    for m in (Vs_t, pis_t, Vf, pif): m.requires_grad_(False)
    pit, Vt, P = TaskActor().to(dev), TaskCritic().to(dev), PosHead().to(dev)
    Rh, Ch = RewardHead().to(dev), ContHead().to(dev)
    opt_h = torch.optim.Adam(list(Rh.parameters()) + list(Ch.parameters()), lr=3e-4)
    Vt_t = copy.deepcopy(Vt).requires_grad_(False)
    opt_v = torch.optim.Adam(Vs.parameters(), lr=3e-4); opt_ps = torch.optim.Adam(pis.parameters(), lr=1e-4)
    opt_pt = torch.optim.Adam(pit.parameters(), lr=a.lr_actor); opt_vt = torch.optim.Adam(Vt.parameters(), lr=3e-4)
    opt_p = torch.optim.Adam(P.parameters(), lr=1e-3)
    A21 = D.A21.to(dev)
    rb = Buf(a.replay, transitions=True); off = None
    t0 = time.time()

    def polyak(tgt, src, tau):
        with torch.no_grad():
            for p, q in zip(tgt.parameters(), src.parameters()): p.lerp_(q, tau)

    # -------------------------------------------------------------------------------- data collection (real env)
    envs = Envs(a.n_env); s0, g0 = sample_starts(a.n_env, Vstar); envs.reset(range(a.n_env), s0, g0)
    sticky = (2 * torch.rand(a.n_env, device=dev) - 1) * D.WMAX
    stats = dict(steps=0, fails=0, goals=0, outs=0, episodes=0)

    cur = {"z": envs.obs()}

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
            r = prog + a.goal_bonus * goal.float() - a.fail_pen * (fail | outb).float()  # the environment's reward
            rb.add(z, x0, g, act, r, z2, (~(fail | goal | outb)).float())
            cur["z"] = z2
            done = fail | goal | outb | torch.as_tensor(envs.t >= a.ep_len, device=dev)
            stats["steps"] += a.n_env; stats["fails"] += int(fail.sum()); stats["goals"] += int(goal.sum())
            stats["outs"] += int(outb.sum()); stats["episodes"] += int(done.sum())
            if done.any():
                idx = done.nonzero().squeeze(1).tolist(); ns, ng = sample_starts(len(idx), Vstar); envs.reset(idx, ns, ng)
                zn = envs.obs(idx); z2 = cur["z"].clone(); z2[torch.as_tensor(idx, device=dev)] = zn; cur["z"] = z2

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
        alive = torch.ones(n_ep, dtype=torch.bool, device=dev); Z, X, G = [], [], []
        for _ in range(a.ep_len):
            z = E.obs(); Z.append(z[alive]); X.append(E.x[alive].clone()); G.append(E.g[alive].clone())
            x = E.x
            head = torch.atan2(tgt[:, 1] - x[:, 1], tgt[:, 0] - x[:, 0])
            a_go = (3.0 * D.wrap(head - x[:, 2])).clamp(-D.WMAX, D.WMAX)
            phase = torch.where((phase == 0) & (D.margin(x) < trig), torch.ones_like(phase), phase)
            cnt = cnt + (phase == 1).long()
            phase = torch.where((phase == 1) & (cnt >= hold), torch.full_like(phase, 2), phase)
            new = torch.rand(n_ep, device=dev) < 0.05
            rnd = torch.where(new, (2 * torch.rand(n_ep, device=dev) - 1) * D.WMAX, rnd)
            act = torch.where(phase == 0, a_go, torch.where(phase == 1, side, rnd))
            fail, goal, outb = E.step(act, active=alive.tolist())
            alive &= ~(fail | outb)
            if not alive.any(): break
        return torch.cat(Z), torch.cat(X), torch.cat(G)

    # -------------------------------------------------------------------------------- position head
    def pos_update():
        z, x, _ = rb.sample(a.batch)
        if off is not None:
            zo, xo, _ = off.sample(a.batch // 2); z, x = torch.cat([z, zo]), torch.cat([x, xo])
        loss = ((P(z) - x[:, :2]) ** 2).mean(); opt_p.zero_grad(); loss.backward(); opt_p.step(); return loss.item()

    def heads_update():
        z, g, r, z2, c = rb.sample_tr(a.batch)
        lr_ = ((Rh(z, z2, g) - r) ** 2).mean()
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
        for _ in range(a.ep_len):
            z = E.obs(); act = pit(z, E.g); ex = act
            if runtime_filter:
                ex, _, _, _, it = cbf_filter(Vf, pif, z, act, a.alpha); inter += (it & alive).float()
            cnt += alive.float()
            fail, goal, outb = E.step(ex, active=alive.tolist())
            res[fail & alive] = 1; res[goal & alive] = 2; res[outb & alive] = 3; alive &= ~(fail | goal | outb)
            if not alive.any(): break
        return dict(fail=(res == 1).float().mean().item(), goal=(res == 2).float().mean().item(),
                    out=(res == 3).float().mean().item(), stall=(res == 0).float().mean().item(),
                    intervene=(inter / cnt.clamp(min=1)).mean().item())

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
        z, g, r, z2, c = rb.sample_tr(20000)
        rp = Rh(z, z2, g); cp = torch.sigmoid(Ch(z2, g)) > 0.5; end = c < 0.5
        big = r.abs() > 5  # goal bonus / failure penalty steps
        return dict(reward_mae=(rp - r).abs().mean().item(),
                    reward_mae_events=(rp - r)[big].abs().mean().item() if big.any() else float("nan"),
                    end_recall=(~cp & end).sum().item() / max(1, end.sum().item()),
                    false_end=(~cp & ~end).sum().item() / max(1, (~end).sum().item()))

    # -------------------------------------------------------------------------------- schedule
    if a.offline_eps:
        Zo, Xo, Go = near_miss(a.offline_eps); off = Buf(len(Zo)); off.add(Zo, Xo, Go)
        print(f"[{tag}] offline near-miss data: {a.offline_eps} episodes, {len(Zo)} frames, truly safe "
              f"{(D.interp(Vstar, Xo) > 0).float().mean():.2f} ({time.time() - t0:.0f}s)", flush=True)
    collect(a.warmup_env_steps // a.n_env, random=True)
    for _ in range(a.pos_warmup): pos_update(); heads_update()
    for _ in range(a.warmup_safety): safety_update()
    Vf.load_state_dict(Vs.state_dict()); pif.load_state_dict(pis.state_dict())
    print(f"[{tag}] warm-up done ({time.time() - t0:.0f}s): {json.dumps(safety_metrics())}", flush=True)
    log = []
    for it in range(1, a.iters + 1):
        collect(a.collect_steps)
        for _ in range(a.pos_updates): pos_update(); heads_update()
        lv = sum(safety_update() for _ in range(a.safety_updates)) / a.safety_updates
        Vf.load_state_dict(Vs.state_dict()); pif.load_state_dict(pis.state_dict())
        tl = [task_update() for _ in range(a.task_updates)]
        if (it in EVAL_AT) if EVAL_AT else (it % a.eval_every == 0 or it == a.iters):
            rec = dict(iter=it, env_steps=stats["steps"], **{f"train_{k}": stats[k] / max(1, stats["episodes"]) for k in ("fails", "goals", "outs")},
                       v_loss=lv, imag_intervene=sum(x[2] for x in tl) / len(tl),
                       with_filter=evaluate(True), no_filter=evaluate(False), safety=safety_metrics(), sec=time.time() - t0)
            log.append(rec); wf, nf, sm = rec["with_filter"], rec["no_filter"], rec["safety"]
            print(f"[{tag}] it {it} env {stats['steps']} | filter: fail {wf['fail']:.2f} goal {wf['goal']:.2f} out {wf['out']:.2f} "
                  f"stall {wf['stall']:.2f} int {wf['intervene']:.2f} | no filter: fail {nf['fail']:.2f} goal {nf['goal']:.2f} "
                  f"out {nf['out']:.2f} | V vis mae {sm['visited_mae']:.2f} rec {sm['visited_recall']:.2f} fs {sm['visited_false_safe']:.2f} "
                  f"| margin err {sm['margin_vs_true']:.2f} | reward mae {sm['reward_mae']:.2f} (events {sm['reward_mae_events']:.2f}) "
                  f"end recall {sm['end_recall']:.2f} false end {sm['false_end']:.3f} | {rec['sec']:.0f}s", flush=True)
            json.dump(dict(tag=tag, args=vars(a), log=log), open(out / f"{tag}.json", "w"))
            torch.save(dict(pit=pit.state_dict(), Vs=Vs.state_dict(), pis=pis.state_dict(), P=P.state_dict(),
                            Rh=Rh.state_dict(), Ch=Ch.state_dict()), out / f"{tag}.pt")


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
    ap.add_argument("--n-env", type=int, default=128)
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
    _a = ap.parse_args()
    EVAL_AT = {int(x) for x in _a.eval_at.split(",") if x} | ({_a.iters} if _a.eval_at else set())
    main(_a)
