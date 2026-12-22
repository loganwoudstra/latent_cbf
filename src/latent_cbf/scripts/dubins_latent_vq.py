"""Latent V-vs-Q on Dubins (2026-12-13): the state-space study (dubins_state_vq.py) repeated in the latent space of the
Dubins Dreamer world model, so the separately trained V has to score actions through the learned dynamics,
V(WM(z, a)), instead of the true ones.

Data (paper-like): latents of the Dubins trajectory files (demos + diffusion-policy rollouts), filtered by the WM
posterior along each trajectory. 80% of the trajectories train, 20% are held out for evaluation. Each update starts
from a dataset latent, rolls k ~ U{0..7} imagined steps with ONE action source per sample (the dataset's recorded
next actions, i.e. the diffusion policy / demonstrator chunk, or the current safe policy + N(0, 0.2^2)), and trains at
the reached latent with that source's next action (Q methods). Reward l~(z) = tanh(margin_gp(z)), as in the paper's
Dubins HJ env. gamma 0.99. All imagination uses the WM's mean (sample=False).

Methods (same MLP, optimiser, batch, data): q_ddpg, q_max, v_max, v_actor, as in dubins_state_vq.py, with f -> WM.
Evaluation:
  static: held-out frames (true state known): per-state Spearman of the 41-action scores vs the exact obstacle-only
          grid value Q*(x, a) (dubins_state_vq.py gt --no-walls), pairwise accuracy, admissible-set overlap
  closed loop: real DubinsEnv (rendered images -> WM posterior each step), goal-seeking nominal, CBF filter over the
          nominal + 41 actions; fail (obstacle collision) / goal / out (left the arena) / stall, deviation, interventions

  python scripts/dubins_latent_vq.py encode --out DIR          (latents of the dataset -> DIR/latent_dataset.pt)
  python scripts/dubins_latent_vq.py train  --out DIR --method v_actor --seed 0
  python scripts/dubins_latent_vq.py reference --out DIR       (oracle filter with the true state, same starts)
  python scripts/dubins_latent_vq.py summary --out DIR
"""
import argparse, json, math, pathlib, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, h5py

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path += [str(ROOT / "src/latent_cbf"), str(ROOT / "src/latent_cbf/scripts"), str(ROOT / "dreamerv3_torch"), str(ROOT)]
import dubins_state_vq as S  # dynamics, grid value, nominal, starts, scoring helpers

S.WALLS = False  # the Dubins failure labels are obstacle collisions only
dev = "cuda"; GAMMA = S.GAMMA; WMAX = S.WMAX; EPS = S.EPS; ALPHAS = S.ALPHAS
A41 = S.A41.to(dev); A21 = S.A21.to(dev)
NSTOCH = 32
BUFFER = ROOT / "data/buffers/dreamer_buffer.h5"
RSSM = ROOT / "data/dreamer/rssm_ckpt.pt"


# ------------------------------------------------------------------------------------------------ world model
def load_wm(ckpt=None):
    ckpt = ckpt or ARGS.rssm
    import gym
    from configs.dreamer_conf import DreamerConfig
    from dreamerv3_torch.models import WorldModel
    cfg = DreamerConfig(); cfg.device = dev; cfg.turnRate = WMAX; cfg.size = [128, 128]; cfg.num_actions = 1
    obs_space = gym.spaces.Dict({
        "state": gym.spaces.Box(np.float32([-1.5, -1.5, -np.pi]), np.float32([1.5, 1.5, np.pi])),
        "obs_state": gym.spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32),
        "image": gym.spaces.Box(low=0, high=255, shape=(128, 128, 3), dtype=np.uint8)})
    act_space = gym.spaces.Box(low=-WMAX, high=WMAX, shape=(1,), dtype=np.float32)
    wm = WorldModel(obs_space, act_space, 0, cfg).to(dev)
    sd = torch.load(ckpt, map_location=dev)["agent_state_dict"]
    wm.load_state_dict({k[14:]: v for k, v in sd.items() if k.startswith("_wm.")}); wm.eval()
    for p in wm.parameters(): p.requires_grad_(False)
    return wm


class LatentModel:
    """z = [stoch (32), deter (512)] = the RSSM feature; step(z, a) = imagined next feature (WM mean)."""
    def __init__(self, wm):
        self.wm = wm; self.dyn = wm.dynamics

    def step(self, z, a):
        st = {"stoch": z[..., :NSTOCH], "deter": z[..., NSTOCH:]}
        sh = z.shape[:-1]
        st = {k: v.reshape(-1, v.shape[-1]) for k, v in st.items()}
        pr = self.dyn.img_step(st, a.reshape(-1, 1), sample=False)
        return torch.cat([pr["stoch"], pr["deter"]], -1).reshape(*sh, -1)

    def lmap(self, z):
        return torch.tanh(self.wm.heads["margin_gp"](z)).squeeze(-1)

    def encode_frames(self, images, theta, action, is_first, prev):
        """One posterior step for a batch: images [B,128,128,3] uint8, theta [B], action [B] (a_{t-1}), is_first [B]."""
        obs = {"image": images[:, None], "obs_state": np.stack([np.cos(theta), np.sin(theta)], -1)[:, None],
               "action": action[:, None, None], "is_first": is_first[:, None].astype(np.float32),
               "is_terminal": np.zeros((len(images), 1), np.float32)}
        d = self.wm.preprocess(obs); e = self.wm.encoder(d)[:, 0]
        post, _ = self.dyn.obs_step(prev, d["action"][:, 0], e, d["is_first"][:, 0], sample=False)
        return post, torch.cat([post["stoch"], post["deter"]], -1)


# ------------------------------------------------------------------------------------------------ dataset latents
@torch.no_grad()
def encode(args):
    lm = LatentModel(load_wm()); out = pathlib.Path(args.out)
    Z, X, TR, T, NA = [], [], [], [], []
    with h5py.File(BUFFER, "r") as f:
        G = f["trajectories"]; keys = list(G.keys())[:args.max_traj or None]
        for bi in range(0, len(keys), 32):
            trajs = [G[k] for k in keys[bi:bi + 32]]
            obs = [np.asarray(g["observations"]) for g in trajs]; st = [np.asarray(g["states"], np.float32) for g in trajs]
            ac = [np.asarray(g["actions"], np.float32) for g in trajs]
            L = max(len(o) for o in obs); B = len(trajs); prev = None
            zs = []
            for t in range(L):
                img = np.stack([o[min(t, len(o) - 1)] for o in obs]); th = np.array([s[min(t, len(s) - 1), 2] for s in st])
                a = np.array([0.0 if t == 0 else ac[i][min(t - 1, len(ac[i]) - 1)] for i in range(B)], np.float32)
                prev, z = lm.encode_frames(img, th, a, np.full(B, t == 0), prev); zs.append(z)
            zs = torch.stack(zs, 1)  # [B, L, 544]
            for i in range(B):
                n = len(obs[i]); Z.append(zs[i, :n].cpu()); X.append(torch.from_numpy(st[i][:n]))
                TR.append(torch.full((n,), bi + i)); T.append(torch.arange(n))
                # next 8 recorded actions after frame t (a_t .. a_{t+7}); NaN past the end
                a = np.full(n + 8, np.nan, np.float32); a[:len(ac[i])] = ac[i]
                NA.append(torch.from_numpy(np.stack([a[t:t + 8] for t in range(n)])))
            print(f"encoded {min(bi + 32, len(keys))}/{len(keys)} trajectories", flush=True)
    d = dict(z=torch.cat(Z), x=torch.cat(X), traj=torch.cat(TR), t=torch.cat(T), next_act=torch.cat(NA), n_traj=len(keys))
    torch.save(d, out / "latent_dataset.pt"); print({k: tuple(v.shape) for k, v in d.items() if torch.is_tensor(v)})


def split(d):
    test = (d["traj"] % 5) == 0  # 20% of trajectories held out
    full = ~torch.isnan(d["next_act"]).any(1)  # 8 recorded actions follow
    return (~test) & full, test


# ------------------------------------------------------------------------------------------------ networks
def mlp(i, o=1, h=256):
    return nn.Sequential(nn.LayerNorm(i), nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                         nn.Linear(h, o))


class Actor(nn.Module):
    def __init__(self, d):
        super().__init__(); self.n = mlp(d)
    def forward(self, z):
        return WMAX * torch.tanh(self.n(z)).squeeze(-1)


class QNet(nn.Module):
    def __init__(self, d):
        super().__init__(); self.n = mlp(d + 1)
    def forward(self, z, a):
        return self.n(torch.cat([z, (a / WMAX)[..., None]], -1)).squeeze(-1)


class VNet(nn.Module):
    def __init__(self, d):
        super().__init__(); self.n = mlp(d)
    def forward(self, z):
        return self.n(z).squeeze(-1)


def make_scorer(m, nets, lm):
    """scorer(z [N,D], A [N,K]) -> [N,K]: Q(z,a) or (1-g) l~(z) + g min(l~(z), V(WM(z,a)))."""
    if m.startswith("q_"):
        return lambda z, A: nets["q"](z[:, None].expand(-1, A.shape[1], -1), A)
    def sc(z, A):
        L = lm.lmap(z)[:, None]; nz = lm.step(z[:, None].expand(-1, A.shape[1], -1), A)
        return (1 - GAMMA) * L + GAMMA * torch.minimum(L, nets["v"](nz))
    return sc


# ------------------------------------------------------------------------------------------------ evaluation
class Evaluator:
    def __init__(self, d, test, Vstar):
        g = torch.Generator(); g.manual_seed(0)
        idx = torch.nonzero(test).squeeze(1); idx = idx[torch.randperm(len(idx), generator=g)[:6000]]
        self.z = d["z"][idx].to(dev); self.x = d["x"][idx].to(dev)
        self.So = S.batched(S.make_scorer("oracle", None, Vstar), self.x)  # [N, 41] true action values at the true state
        Vo = self.So.max(1).values; spread = Vo - self.So.min(1).values
        self.dec = (Vo > EPS) & (spread > 0.02)
        print(f"static eval: {len(idx)} held-out frames, {self.dec.sum().item()} decision states", flush=True)
        Sod = self.So[self.dec]; self.pair_mask = (Sod[:, :, None] - Sod[:, None, :]).abs() > 0.005

    @torch.no_grad()
    def static(self, scorer):
        Z = self.z[self.dec]; A = A41[None].expand(len(Z), -1)
        Sd = torch.cat([scorer(Z[i:i + 1024], A[i:i + 1024]) for i in range(0, len(Z), 1024)]); Sod = self.So[self.dec]
        r = dict(spearman=S.spearman_rows(Sd, Sod).mean().item())
        agree = torch.sign(Sd[:, :, None] - Sd[:, None, :]) == torch.sign(Sod[:, :, None] - Sod[:, None, :])
        r["pair_acc"] = agree[self.pair_mask].float().mean().item()
        r["action_spread"] = (Sd.max(1).values - Sd.min(1).values).median().item()
        for a in ALPHAS:
            Ad, Ao = S.admissible(Sd, a), S.admissible(Sod, a)
            r[f"adm_iou_a{a}"] = ((Ad & Ao).sum(1).float() / ((Ad | Ao).sum(1).float() + 1e-9)).mean().item()
            r[f"adm_unsafe_a{a}"] = (Ad & ~Ao).sum().item() / max(1, Ad.sum().item())
        return r


def make_env():
    from configs.presets import get_default_config
    from dubins.dubins_env import DubinsEnv
    e = get_default_config().environment
    return DubinsEnv(image_size=e.image_size, world_bounds=e.world_bounds, max_angular_velocity=e.max_angular_velocity,
                     speed=e.speed, dt=e.dt, max_episode_steps=e.max_episode_steps, obstacles=e.get_obstacles_list(),
                     goal_position=e.goal_position, goal_radius=e.goal_radius, collision_radius=e.collision_radius,
                     render_mode=None, config=None)


@torch.no_grad()
def closed_loop(scorer, lm, Vstar, alpha, n=None, steps=200, oracle=False, filt=True, details=False, eps=None, trace=None):
    """Real env, rendered images -> WM posterior each step; filter = nominal + 41 candidates, CBF rule as in the paper."""
    n = n or ARGS.n_episodes; s0, goal = S.starts(n, Vstar); eps = EPS if eps is None else eps
    envs = [make_env() for _ in range(n)]; imgs = []
    for i, e in enumerate(envs):
        e.reset(options={"initial_state": s0[i].cpu().numpy()}); e.goal_position = goal[i].cpu().numpy()
        imgs.append(e._get_observation())
    x = s0.clone(); prev, prev_a = None, np.zeros(n, np.float32); first = np.ones(n, bool)
    alive = torch.ones(n, dtype=torch.bool, device=dev); res = torch.zeros(n, dtype=torch.long, device=dev)  # 0 stall 1 fail 2 goal 3 out
    devs = torch.zeros(n, device=dev); inter = torch.zeros(n, device=dev); cnt = torch.zeros(n, device=dev)
    Ad = A41
    for _ in range(steps):
        prev, z = lm.encode_frames(np.stack(imgs), x[:, 2].cpu().numpy(), prev_a, first, prev); first[:] = False
        an = S.nominal(x, goal); Ac = torch.cat([an[:, None], Ad[None].expand(n, -1)], 1)
        Sc = S.bellman_score(lambda y: S.interp(Vstar, y), x, Ac) if oracle else scorer(z, Ac)
        V = Sc.max(1, keepdim=True).values; ok = (Sc - eps) >= alpha * (V - eps)
        dd = (Ac - an[:, None]).abs().masked_fill(~ok, float("inf"))
        a = torch.where(ok.any(1), Ac.gather(1, dd.argmin(1, keepdim=True)).squeeze(1),
                        Ac.gather(1, Sc.argmax(1, keepdim=True)).squeeze(1))
        if not filt: a = an
        if trace is not None:  # per step: true state, nominal / chosen action, scores, the WM margin of the current latent
            So = S.bellman_score(lambda y: S.interp(Vstar, y), x, Ac); k = (Ac == a[:, None]).float().argmax(1, keepdim=True)
            trace.append(dict(x=x.clone(), an=an, a=a, alive=alive.clone(), l_wm=lm.lmap(z), l_true=S.lmap(x),
                              S_a=Sc.gather(1, k).squeeze(1), V=V.squeeze(1), So_a=So.gather(1, k).squeeze(1),
                              Vo=So.max(1).values, any_ok=ok.any(1), So_nom=So[:, 0], S_nom=Sc[:, 0]))
        d_ = (a - an).abs(); devs += d_ * alive; inter += ((d_ > 1e-3) & alive).float(); cnt += alive.float()
        an_np = a.cpu().numpy()
        for i, e in enumerate(envs):
            if not alive[i]: continue
            ob, _, term, trunc, info = e.step(np.array([an_np[i]], np.float32)); imgs[i] = ob
            x[i] = torch.tensor([*info["agent_position"], info["agent_orientation"]], device=dev)
            if info["collision"]: res[i] = 1; alive[i] = False
            elif info["goal_reached"]: res[i] = 2; alive[i] = False
            elif term: res[i] = 3; alive[i] = False
        prev_a = an_np.astype(np.float32)
        if not alive.any(): break
    c = cnt.clamp(min=1)
    if details:  # per episode: start, goal, outcome (0 stall 1 fail 2 goal 3 out), final state
        return dict(s0=s0.tolist(), goal=goal.tolist(), res=res.tolist(), x_end=x.tolist())
    return dict(fail=(res == 1).float().mean().item(), goal=(res == 2).float().mean().item(), out=(res == 3).float().mean().item(),
                stall=(res == 0).float().mean().item(), dev=(devs / c).mean().item(), intervene=(inter / c).mean().item())


# ------------------------------------------------------------------------------------------------ training
def train(args):
    out = pathlib.Path(args.out); torch.manual_seed(args.seed); np.random.seed(args.seed)
    lm = LatentModel(load_wm()); d = torch.load(out / "latent_dataset.pt")
    tr, te = split(d); Vstar = torch.load(out / "vstar_nowall.pt")["V"].to(dev); ev = Evaluator(d, te, Vstar)
    Ztr = d["z"][tr].to(dev); NAtr = d["next_act"][tr].to(dev); D = Ztr.shape[1]
    print(f"train frames {len(Ztr)}", flush=True)
    m = args.method; nets = {}
    if m.startswith("q_"): nets["q"] = QNet(D).to(dev)
    else: nets["v"] = VNet(D).to(dev)
    if m in ("q_ddpg", "v_actor"): nets["pi"] = Actor(D).to(dev)
    tgt = {k: type(v)(D).to(dev) for k, v in nets.items()}
    for k in nets: tgt[k].load_state_dict(nets[k].state_dict())
    crit = nets["q"] if "q" in nets else nets["v"]
    opt_c = torch.optim.Adam(crit.parameters(), lr=3e-4)
    opt_a = torch.optim.Adam(nets["pi"].parameters(), lr=1e-4) if "pi" in nets else None
    n = args.batch; log = []; t0 = time.time(); filter_at = set(int(v) for v in args.filter_at.split(","))

    def safe_action(z):
        if "pi" in nets: return nets["pi"](z)
        Az = A21[None].expand(len(z), -1)
        if m == "q_max": return A21[nets["q"](z[:, None].expand(-1, 21, -1), Az).argmax(1)]
        return A21[nets["v"](lm.step(z[:, None].expand(-1, 21, -1), Az)).argmax(1)]

    def noisy(a):  # --act-sigma: recorded actions + N(0, sigma^2), i.e. limited action coverage around the dataset
        return (a + args.act_sigma * torch.randn_like(a)).clamp(-WMAX, WMAX) if args.act_sigma > 0 else a

    def act(z, j, use_safe, chunk):
        a = noisy(chunk[:, j])
        if args.safe_frac > 0:
            a = torch.where(use_safe, (safe_action(z) + args.safe_noise * torch.randn(len(z), device=dev)).clamp(-WMAX, WMAX), a)
        return a

    for step in range(1, args.steps + 1):
        with torch.no_grad():
            i = torch.randint(len(Ztr), (n,), device=dev); z = Ztr[i]; chunk = NAtr[i]
            use_safe = torch.rand(n, device=dev) < args.safe_frac; k = torch.randint(0, 7, (n,), device=dev)
            for j in range(6):
                z = torch.where((j < k)[:, None], lm.step(z, act(z, j, use_safe, chunk)), z)
            # training action at the reached latent: that sample's source (recorded action k, or the safe policy + noise)
            a_safe = (safe_action(z) + args.safe_noise * torch.randn(n, device=dev)).clamp(-WMAX, WMAX)
            a = torch.where(use_safe, a_safe, noisy(chunk.gather(1, k[:, None]).squeeze(1)))
            L = lm.lmap(z)
            if m.startswith("q_"):
                z1 = lm.step(z, a)
                if m == "q_ddpg": v1 = tgt["q"](z1, tgt["pi"](z1))
                else: v1 = tgt["q"](z1[:, None].expand(-1, 21, -1), A21[None].expand(n, -1)).max(1).values
            elif m == "v_max":
                v1 = tgt["v"](lm.step(z[:, None].expand(-1, 21, -1), A21[None].expand(n, -1))).max(1).values
            else:
                v1 = tgt["v"](lm.step(z, tgt["pi"](z)))
            y = (1 - GAMMA) * L + GAMMA * torch.minimum(L, v1)
        pred = crit(z, a) if m.startswith("q_") else crit(z)
        loss = F.mse_loss(pred, y); opt_c.zero_grad(); loss.backward(); opt_c.step()
        if opt_a is not None:
            pa = nets["pi"](z)
            la = -(nets["q"](z, pa) if m == "q_ddpg" else nets["v"](lm.step(z, pa))).mean()
            opt_a.zero_grad(); la.backward(); opt_a.step()
        with torch.no_grad():
            for kk in nets:
                for p, pt in zip(nets[kk].parameters(), tgt[kk].parameters()): pt.mul_(1 - args.tau).add_(args.tau * p)
        if step % args.eval_every == 0 or step in filter_at:
            for kk in nets: nets[kk].eval()
            sc = make_scorer(m, nets, lm)
            r = dict(step=step, sec=round(time.time() - t0, 1), loss=loss.item(), **ev.static(sc))
            if step in filter_at:
                for al in ALPHAS: r[f"filter_a{al}"] = closed_loop(sc, lm, Vstar, al)
            for kk in nets: nets[kk].train()
            log.append(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith("filter")}), flush=True)
            for al in ALPHAS:
                if f"filter_a{al}" in r: print(f"  filter a{al}: " + json.dumps({k: round(v, 3) for k, v in r[f'filter_a{al}'].items()}), flush=True)
    json.dump(dict(method=m + args.tag, seed=args.seed, args=vars(args), log=log), open(out / f"latent_{m}{args.tag}_s{args.seed}.json", "w"))
    torch.save({k: v.state_dict() for k, v in nets.items()}, out / f"latent_{m}{args.tag}_s{args.seed}_nets.pt")


def reference(args):
    out = pathlib.Path(args.out); lm = LatentModel(load_wm()); Vstar = torch.load(out / "vstar_nowall.pt")["V"].to(dev)
    r = {}
    for al in ALPHAS: r[f"oracle_a{al}"] = closed_loop(None, lm, Vstar, al, oracle=True)
    r["unfiltered"] = closed_loop(None, lm, Vstar, 0.85, oracle=True, filt=False)
    print(json.dumps(r, indent=1)); json.dump(r, open(out / "latent_reference.json", "w"))


def summary(args):
    out = pathlib.Path(args.out); ref = json.load(open(out / "latent_reference.json")); runs = {}
    for p in sorted(out.glob("latent_*_s*.json")):
        dd = json.load(open(p)); runs.setdefault(dd["method"], []).append(dd["log"])
    keys = ["spearman", "pair_acc", "action_spread", "adm_iou_a0.85", "adm_unsafe_a0.85"]
    print("static, final step, mean (min-max) over seeds\n" + f"{'method':9s} " + " ".join(f"{k:>18s}" for k in keys))
    for m, L in runs.items():
        print(f"{m:9s} " + " ".join(f"{np.mean([l[-1][k] for l in L]):8.3f} ({np.min([l[-1][k] for l in L]):.2f}-{np.max([l[-1][k] for l in L]):.2f})" for k in keys))
    fk = ["fail", "goal", "out", "stall", "dev", "intervene"]
    for al in ALPHAS:
        print(f"\nclosed loop, alpha {al} (final step, mean over seeds)    " + " ".join(f"{k:>9s}" for k in fk))
        for m, L in runs.items():
            v = [l[-1][f"filter_a{al}"] for l in L if f"filter_a{al}" in l[-1]]
            if v: print(f"  {m:9s}{'':38s}" + " ".join(f"{np.mean([x[k] for x in v]):9.3f}" for k in fk))
        print(f"  {'oracle':9s}{'':38s}" + " ".join(f"{ref[f'oracle_a{al}'][k]:9.3f}" for k in fk) + "   (true state)")
    print(f"  {'nominal':9s}{'':38s}" + " ".join(f"{ref['unfiltered'][k]:9.3f}" for k in fk) + "   (unfiltered)")
    print("\nlearning speed: first step with spearman >= 0.8 (per seed)")
    for m, L in runs.items():
        print(f"  {m:9s} {[next((r['step'] for r in l if r['spearman'] >= 0.8), None) for l in L]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["encode", "train", "reference", "summary"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=["q_ddpg", "q_max", "v_max", "v_actor"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--safe-frac", type=float, default=0.5)
    ap.add_argument("--safe-noise", type=float, default=0.2)
    ap.add_argument("--act-sigma", type=float, default=0.0, help="noise added to the recorded actions (coverage test)")
    ap.add_argument("--tag", default="", help="suffix for the run name, e.g. _cov0.1")
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--filter-at", default="10000,50000")
    ap.add_argument("--max-traj", type=int, default=0, help="encode: only the first N trajectories (smoke tests)")
    ap.add_argument("--rssm", default=str(RSSM))
    ap.add_argument("--n-episodes", type=int, default=100)
    ap.add_argument("--eps", type=float, default=None, help="CBF eps (default 0.02) for the filter and the admissible-set metrics")
    a = ap.parse_args(); pathlib.Path(a.out).mkdir(parents=True, exist_ok=True); ARGS = a
    if a.eps is not None: EPS = a.eps; S.EPS = a.eps
    {"encode": lambda: encode(a), "train": lambda: train(a), "reference": lambda: reference(a), "summary": lambda: summary(a)}[a.cmd]()
