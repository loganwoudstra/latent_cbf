"""State-input diffusion nominal for the state-space Dubins studies (2026-12-19).

The paper's Dubins nominal is an image diffusion policy imitating 200 MPPI demos (safe and unsafe). Here: the same
MPPI controller (controllers/mppi_controller.py, get_mppi_config() settings, incl. its randomly scaled collision
costs) drives the TRUE state dynamics (dubins_state_vq.f, RK4) on the chosen layout; a small diffusion policy on
(state, goal) features predicts an 8-step action chunk and the first action is executed every step (stateless, so
it can be queried on batches of arbitrary states).

  python scripts/dubins_state_dp.py --geom gapwide --goal-band=-0.6,0 --out logs/dubins_pa/dp_bot
  -> {out}_demos.pt (transitions + per-episode outcome), {out}.pt (checkpoint, key "dp"), printed eval
"""
import argparse, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dubins_state_vq as D

dev = D.dev
GOAL_X, GOAL_R, H = 1.3, 0.2, 8  # goal x, goal radius (as dubins_filter_rl), action chunk length


def feat(s, g):  # same features as dubins_filter_rl.tfeat
    return torch.cat([D.feat(s), g / D.B], -1)


# ------------------------------------------------------------------------------------------------ MPPI demos
def _demo_worker(args):
    seed, n_ep, band, geom, ep_len, starts = args
    D.set_geom(geom)
    from configs import get_mppi_config
    from controllers.factory import create_controller_from_config
    np.random.seed(seed); rng = np.random.default_rng(seed)
    cfg = get_mppi_config(); ctrl = create_controller_from_config(cfg)
    obstacles = [tuple(o) for o in D.OBS.tolist()]
    out = []
    for _ in range(n_ep):
        if hasattr(ctrl, "reset"): ctrl.reset()
        s = np.array([rng.uniform(*starts[0]), rng.uniform(*starts[1]), rng.uniform(*starts[2])])
        g = np.array([D.GOAL_X, rng.uniform(*band)])
        S, A, outcome = [s.copy()], [], "timeout"
        for _ in range(ep_len):
            info = {"agent_position": s[:2], "agent_orientation": s[2]}
            a = float(np.clip(ctrl.compute_action(info, obstacles, g), -D.WMAX, D.WMAX))
            s = D.f(torch.tensor(s, dtype=torch.float32)[None], torch.tensor([a])).squeeze(0).numpy().astype(np.float64)
            s[2] = math.atan2(math.sin(s[2]), math.cos(s[2]))
            A.append(a); S.append(s.copy())
            if D.margin(torch.tensor(s, dtype=torch.float32)).item() < 0: outcome = "fail"; break
            if np.linalg.norm(s[:2] - g) < GOAL_R: outcome = "goal"; break
        out.append(dict(states=np.array(S[:-1], np.float32), actions=np.array(A, np.float32), goal=g.astype(np.float32),
                        outcome=outcome))
    return out


def collect_demos(n, band, geom, ep_len=400, workers=16, seed=0, starts=((-1.9, -1.0), (-1.0, 1.0), (-math.pi / 3, math.pi / 3))):
    if workers <= 1:  # in-process (a crashed Pool worker makes pool.map hang forever)
        return _demo_worker((seed * 1000, n, band, geom, ep_len, starts))
    import multiprocessing as mp
    per = [n // workers + (i < n % workers) for i in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_demo_worker, [(seed * 1000 + i, k, band, geom, ep_len, starts) for i, k in enumerate(per) if k > 0])
    return [e for r in res for e in r]


def demos_to_tensors(eps):
    """-> obs feats [N, F], action chunks [N, H] (padded with the last action), normalised to [-1, 1]."""
    X, Y = [], []
    for e in eps:
        s = torch.tensor(e["states"]); a = torch.tensor(e["actions"]) / D.WMAX; g = torch.tensor(e["goal"]).expand(len(s), 2)
        ap = torch.cat([a, a[-1:].expand(H - 1)])
        X.append(feat(s, g)); Y.append(torch.stack([ap[i:i + H] for i in range(len(a))]))
    return torch.cat(X), torch.cat(Y)


# ------------------------------------------------------------------------------------------------ diffusion policy
class DPNet(nn.Module):
    def __init__(self, fdim, h=H, width=512, temb=32):
        super().__init__()
        self.temb = temb
        self.net = nn.Sequential(nn.Linear(h + fdim + temb, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, h))

    def forward(self, x, obs, t):  # t: [N] float in [0, 1]
        k = torch.arange(self.temb // 2, device=x.device)
        e = t[:, None] * 1000 * torch.exp(-math.log(10000) * k / (self.temb // 2))[None]
        return self.net(torch.cat([x, obs, torch.sin(e), torch.cos(e)], -1))


class StateDP(nn.Module):
    """DDPM (100 steps, cosine schedule, epsilon prediction); DDIM sampling (eta 0) from random noise -> stochastic."""
    def __init__(self, fdim, n_train=100, n_sample=10):
        super().__init__()
        self.net = DPNet(fdim); self.n_train, self.n_sample = n_train, n_sample
        s = torch.linspace(0, 1, n_train + 1)
        ab = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2
        self.register_buffer("abar", (ab / ab[0])[1:].clamp(1e-5, 1.0))

    def loss(self, obs, act):
        k = torch.randint(0, self.n_train, (len(act),), device=act.device)
        ab = self.abar[k][:, None]; eps = torch.randn_like(act)
        xt = ab.sqrt() * act + (1 - ab).sqrt() * eps
        return F.mse_loss(self.net(xt, obs, k.float() / self.n_train), eps)

    @torch.no_grad()
    def sample(self, obs):
        x = torch.randn(len(obs), H, device=obs.device)
        ks = torch.linspace(self.n_train - 1, 0, self.n_sample, device=obs.device).round().long()
        for i, k in enumerate(ks):
            ab = self.abar[k]; eps = self.net(x, obs, torch.full((len(obs),), k.item() / self.n_train, device=obs.device))
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            if i + 1 < len(ks):
                abn = self.abar[ks[i + 1]]; x = abn.sqrt() * x0 + (1 - abn).sqrt() * eps
            else:
                x = x0
        return x

    @torch.no_grad()
    def forward(self, s, g):  # policy interface (s [N,3], g [N,2]) -> turn rate [N]
        return self.sample(feat(s, g))[:, 0] * D.WMAX


def load_dp(path_or_ck, device=None):
    ck = torch.load(path_or_ck, map_location=device or dev, weights_only=False) if isinstance(path_or_ck, str) else path_or_ck
    m = StateDP(ck["fdim"]).to(device or dev); m.load_state_dict(ck["dp"]); m.requires_grad_(False); m.eval()
    return m


@torch.no_grad()
def rollout_eval(pol, s0, g0, ep_len=400):
    s = s0.clone(); n = len(s); alive = torch.ones(n, dtype=torch.bool, device=s.device)
    fail = torch.zeros_like(alive); reach = torch.zeros_like(alive)
    for _ in range(ep_len):
        s2 = D.f(s, pol(s, g0))
        fl = (D.margin(s2) < 0) & alive; rc = ~fl & alive & (torch.linalg.norm(s2[:, :2] - g0, dim=1) < GOAL_R)
        fail |= fl; reach |= rc; alive &= ~(fl | rc); s = torch.where(alive[:, None], s2, s)
        if not alive.any(): break
    return fail.float().mean().item(), reach.float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", default="gapwide"); ap.add_argument("--goal-band", default="-0.6,0.6")
    ap.add_argument("--n-demos", type=int, default=200); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    ap.add_argument("--vstar-dir", default=os.path.join(os.path.dirname(__file__), "../../../data/dubins_vq"))
    ap.add_argument("--demos", default="", help="reuse a demos file instead of collecting")
    ap.add_argument("--start-x", default="-1.9,-1.0", help="MPPI demo start x range (paper, orig map: -1.5,-1.0)")
    ap.add_argument("--start-y", default="-1.0,1.0")
    a = ap.parse_args()
    D.set_geom(a.geom); band = tuple(float(x) for x in a.goal_band.split(",")); torch.manual_seed(a.seed)
    t0 = time.time()
    if a.demos: eps = torch.load(a.demos, weights_only=False)
    else:
        sx = tuple(float(v) for v in a.start_x.split(",")); sy = tuple(float(v) for v in a.start_y.split(","))
        eps = collect_demos(a.n_demos, band, a.geom, workers=a.workers, seed=a.seed, starts=(sx, sy, (-math.pi / 3, math.pi / 3)))
        torch.save(eps, a.out + "_demos.pt")
    oc = [e["outcome"] for e in eps]
    print(f"[demos] {len(eps)} episodes ({time.time() - t0:.0f}s): goal {oc.count('goal') / len(oc):.2f} fail "
          f"{oc.count('fail') / len(oc):.2f} timeout {oc.count('timeout') / len(oc):.2f}, "
          f"{sum(len(e['actions']) for e in eps)} transitions", flush=True)
    X, Y = demos_to_tensors(eps); X, Y = X.to(dev), Y.to(dev)
    dp = StateDP(X.shape[1]).to(dev); ema = StateDP(X.shape[1]).to(dev); ema.load_state_dict(dp.state_dict()); ema.requires_grad_(False)
    opt = torch.optim.AdamW(dp.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    for it in range(a.steps):
        i = torch.randint(0, len(X), (a.batch,), device=dev)
        l = dp.loss(X[i], Y[i]); opt.zero_grad(); l.backward(); opt.step(); sched.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), dp.parameters()): pe.lerp_(p, 1e-3)
        if (it + 1) % 5000 == 0: print(f"[train] {it + 1}: loss {l.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save(dict(dp=ema.state_dict(), fdim=X.shape[1], geom=a.geom, goal_band=band, n_demos=len(eps)), a.out + ".pt")
    viab = torch.load(os.path.join(a.vstar_dir, f"viab{D.GEOM_TAG}.pt"), weights_only=False)
    ra = torch.load(os.path.join(a.vstar_dir, f"ra{D.GEOM_TAG}.pt"), weights_only=False)
    g = torch.Generator(device=dev); g.manual_seed(7)
    s0, g0 = D.eval_starts(300, viab, ra, g, band)
    fl, gl = rollout_eval(ema, s0, g0)
    print(f"[eval] DP, 300 eval-safe starts, goals in {band}, no filter: fail {fl:.3f} goal {gl:.3f} stall {1 - fl - gl:.3f} "
          f"({time.time() - t0:.0f}s) -> {a.out}.pt", flush=True)


if __name__ == "__main__":
    main()
