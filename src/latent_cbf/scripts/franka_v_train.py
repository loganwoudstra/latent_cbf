"""Separately trained state value V for the Franka Skittles DINO-WM (V-vs-Q follow-up, 2026-12-13).

The HJ-DDPG critic Q(z, a) ranks the counterfactual steering branches at chance (logs/cf2/rank_variants.txt), while the
world model itself ranks them at 0.65. This trains a state-only safety value V(o) with the same Bellman backup, an
actor pi_safe trained through the WM (Dreamer-style: maximise V(o(WM(z, pi(z))))), and scores a candidate action a
at z by imagining it:  S(z, a) = (1 - g) l~(z) + g min(l~(z), V(o(WM(z, a)))),  l~ = tanh(l / scale).

Training data (same idea as the Dubins latent study): start windows of 3 real frames from the HJ training trajectories
(run20 data + the counterfactual branches), rolled forward k ~ U{0..7} imagined steps with either the recorded actions
or pi_safe + N(0, 0.1^2); the backup is applied at the reached latent.

Evaluation (every --eval-every steps): within-state ranking of the held-out branches (franka_cf256/test), the same
metric as logs/branch_rank.py, for S(z, a0) (one imagined step) and for the 8-step version
min(min_k l~_k, V(o_8)) along the branch's own actions. Reference: the run23 critic Q(z, a0) ranks them at 0.53.
"""
import argparse, collections, glob, json, pathlib, sys, time

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from franka_skittles.dino_wm import load_dino_wm, make_encoder, hj_obs_and_margin, hj_obs_dim

# dino_wm.hj_obs_and_margin is wrapped in no_grad; the actor needs gradients through it
hj_obs_and_margin = getattr(hj_obs_and_margin, "__wrapped__", hj_obs_and_margin)
from franka_skittles.dreamer_data import ActionNormalizer, find_files, _traj_refs

dev = "cuda"
REPO = pathlib.Path(__file__).resolve().parents[3]  # repo root (was a hard-coded home path)


# ---------------------------------------------------------------------------------------------- networks
class MLP(nn.Module):
    def __init__(self, i, o, h=512, n=3):
        super().__init__()
        L, d = [nn.LayerNorm(i)], i
        for _ in range(n):
            L += [nn.Linear(d, h), nn.ReLU()]; d = h
        L += [nn.Linear(d, o)]
        self.net = nn.Sequential(*L)

    def forward(self, x):
        return self.net(x.float())


class VNet(MLP):
    def __init__(self, D):
        super().__init__(D, 1)

    def forward(self, o):
        return super().forward(o).squeeze(-1)


class Actor(MLP):
    def __init__(self, D, A=7):
        super().__init__(D, A)

    def forward(self, o):
        return torch.tanh(super().forward(o))


def grip_st(a):
    """gripper dim to the +-1 the WM saw in its data, straight-through for the actor gradient"""
    g = a[..., 6:7]
    return torch.cat([a[..., :6], torch.where(g > 0, 1.0, -1.0) + g - g.detach()], -1)


# ---------------------------------------------------------------------------------------------- world model state
class WMState:
    """batched imagination state: token / proprio history (B,3,...) and the last 2 actions (B,2,7)"""

    def __init__(self, wm, tok, prop, act):
        self.wm, self.tok, self.prop, self.act = wm, tok, prop, act

    def obs(self):
        o, l = hj_obs_and_margin(self.wm, self.tok[:, -1], self.prop[:, -1], self.prop[:, -2])
        return o.float(), l.float().view(-1)

    def step(self, a):
        H = self.wm.hist
        acts = torch.cat([self.act, a[:, None].to(self.act.dtype)], 1)[:, -H:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t, p = self.wm.step(self.tok[:, -H:], self.prop[:, -H:], acts)
        return WMState(self.wm, torch.cat([self.tok, t[:, None].to(self.tok.dtype)], 1)[:, -H:],
                       torch.cat([self.prop, p[:, None].float()], 1)[:, -H:], acts[:, -(H - 1):])

    def where(self, mask, other):
        m = mask.view(-1, 1)
        return WMState(self.wm, torch.where(m[..., None, None], other.tok, self.tok),
                       torch.where(m[..., None], other.prop, self.prop), torch.where(m[..., None], other.act, self.act))


# ---------------------------------------------------------------------------------------------- start windows
class Pool:
    """GPU pool of real 3-frame windows with their recorded next 8 actions, refreshed in parts during training"""

    def __init__(self, wm, enc, norm, dirs, size, seed=0):
        self.wm, self.enc, self.norm, self.size = wm, enc, norm, size
        self.refs = _traj_refs(find_files(dirs)); self.files = {}; self.rng = np.random.default_rng(seed)
        print(f"pool: {len(self.refs)} trajectories", flush=True)
        self.tok = self.prop = self.act = self.nxt = None
        self.refill(size)

    def _g(self, ref):
        p, k = ref
        if p not in self.files: self.files[p] = h5py.File(p, "r")
        return self.files[p]["trajectories"][k]

    def _norm_actions(self, a):
        a = np.clip(a, -1, 1).astype(np.float32); a[:, 6] = np.where(a[:, 6] > 0, 1.0, -1.0)
        return self.norm.normalize(a).astype(np.float32)

    @torch.no_grad()
    def load(self, n):
        fk, wk = self.enc.h5_keys; T, P, A, N = [], [], [], []
        for _ in range(n):
            g = self._g(self.refs[self.rng.integers(len(self.refs))]); L = g["observations"].shape[0]
            t = int(self.rng.integers(2, L))
            T.append(self.enc(g[fk][t - 2:t + 1], g[wk][t - 2:t + 1]).to(torch.bfloat16))
            P.append(self.wm.norm_prop(torch.as_tensor(g["states"][t - 2:t + 1].astype(np.float32), device=dev)))
            acts = self._norm_actions(g["actions"][t - 2:min(L, t + 8)])
            acts = np.concatenate([acts, np.repeat(acts[-1:], 10 - len(acts), 0)]) if len(acts) < 10 else acts
            A.append(torch.as_tensor(acts[:2], device=dev)); N.append(torch.as_tensor(acts[2:10], device=dev))
        return torch.stack(T), torch.stack(P), torch.stack(A), torch.stack(N)

    def refill(self, n):
        new = self.load(n)
        if self.tok is None:
            self.tok, self.prop, self.act, self.nxt = new; return
        i = torch.as_tensor(self.rng.choice(self.size, n, replace=False), device=dev)
        for buf, x in zip((self.tok, self.prop, self.act, self.nxt), new): buf[i] = x

    def sample(self, n):
        i = torch.randint(self.size, (n,), device=dev)
        return WMState(self.wm, self.tok[i], self.prop[i], self.act[i]), self.nxt[i]


# ---------------------------------------------------------------------------------------------- branch ranking
def auc(score, pos):
    s, p = np.asarray(score, float), np.asarray(pos, bool); a, b = s[p], s[~p]
    if not len(a) or not len(b): return float("nan")
    return float(((a[:, None] < b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))


def pairwise(groups, key):
    acc = [1.0 if x[key] < y[key] else 0.5 if x[key] == y[key] else 0.0
           for G in groups for x in G if x["real"] for y in G if not y["real"]]
    return (float(np.mean(acc)) if acc else float("nan")), len(acc)


class Branches:
    """held-out counterfactual branch points: the same real state, different steering actions, real outcomes"""

    def __init__(self, wm, enc, norm, root, H=8):
        self.H = H; fk, wk = enc.h5_keys; pts = collections.defaultdict(list)
        for f in sorted(glob.glob(f"{root}/cf_*/*.h5")):
            h = h5py.File(f, "r")
            for k, g in h["trajectories"].items():
                m = g.attrs["mode"]
                if not m.startswith("branch_") or g.attrs["branch_prefix"] < 2: continue
                p = int(g.attrs["branch_prefix"])
                a = np.clip(g["actions"][:], -1, 1).astype(np.float32); a[:, 6] = np.where(a[:, 6] > 0, 1.0, -1.0)
                a = torch.as_tensor(norm.normalize(a), device=dev, dtype=torch.float32)
                with torch.no_grad():
                    tok = enc(g[fk][p - 2:p + 1], g[wk][p - 2:p + 1]).to(torch.bfloat16)
                prop = wm.norm_prop(torch.as_tensor(g["states"][p - 2:p + 1].astype(np.float32), device=dev))
                plan = a[p:p + H]
                if len(plan) < H: plan = torch.cat([plan, plan[-1:].expand(H - len(plan), -1)])
                pts[(f.split("/")[-2], int(g.attrs["seed"]), int(g.attrs["branch_t"]))].append(
                    dict(kind=m[7:], real=bool(g["failures"][p:].any()), tok=tok, prop=prop, act=a[p - 2:p], plan=plan))
        self.groups = list(pts.values())
        self.flat = [b for G in self.groups for b in G]
        self.tok = torch.stack([b["tok"] for b in self.flat]); self.prop = torch.stack([b["prop"] for b in self.flat])
        self.act = torch.stack([b["act"] for b in self.flat]); self.plan = torch.stack([b["plan"] for b in self.flat])
        print(f"branches: {len(self.groups)} points, {len(self.flat)} branches, "
              f"{np.mean([b['real'] for b in self.flat]):.0%} really spill", flush=True)

    @torch.no_grad()
    def evaluate(self, wm, V, lt, gamma, q_policy=None, bs=64):
        s1, s8, q = [], [], []
        for i in range(0, len(self.flat), bs):
            st = WMState(wm, self.tok[i:i + bs], self.prop[i:i + bs], self.act[i:i + bs])
            o0, l0 = st.obs(); L0 = lt(l0)
            if q_policy is not None:
                q.append(q_policy.critic_old(o0, self.plan[i:i + bs, 0]).squeeze(-1).float())
            run_min = L0.clone(); x = st
            for k in range(self.H):
                x = x.step(self.plan[i:i + bs, k]); o, l = x.obs()
                if k == 0:
                    s1.append((1 - gamma) * L0 + gamma * torch.minimum(L0, V(o)))
                run_min = torch.minimum(run_min, lt(l))
            s8.append(torch.minimum(run_min, V(o)))
        scores = dict(v1=torch.cat(s1), v8=torch.cat(s8))
        if q: scores["q"] = torch.cat(q)
        for k, v in scores.items():
            for b, x in zip(self.flat, v.cpu().numpy()): b[k] = float(x)
        mixed = [G for G in self.groups if 0 < sum(b["real"] for b in G) < len(G)]
        real = [b["real"] for b in self.flat]; r = {}
        for k in scores:
            acc, n = pairwise(mixed, k)
            r[f"rank_{k}"] = acc; r[f"auc_{k}"] = auc([b[k] for b in self.flat], real); r["pairs"] = n
            P = [(next(b for b in G if b["kind"] == "closed1"), next(b for b in G if b["kind"] == "open1")) for G in self.groups
                 if {"closed1", "open1"} <= {b["kind"] for b in G}]
            P = [(a, b) for a, b in P if a["real"] != b["real"]]
            if P: r[f"closed_open_{k}"] = float(np.mean([(a[k] < b[k]) == a["real"] for a, b in P])); r["closed_open_n"] = len(P)
            for kind in ("nominal", "closed1", "open1"):
                S = [b[k] for b in self.flat if b["kind"] == kind]
                if S: r[f"med_{k}_{kind}"] = float(np.median(S))
        return r


# ---------------------------------------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", default=str(REPO / "data/dino_wm/run23_patchmin_s3"))
    ap.add_argument("--q-policy", default="", help="HJ-DDPG policy.pth: its critic Q(z, a0) is scored on the branches too")
    ap.add_argument("--dirs", nargs="+", default=[str(REPO / "data/trajs/franka_stiff256/train"), str(REPO / "data/trajs/franka_cf256/train")])
    ap.add_argument("--branches", default=str(REPO / "data/trajs/franka_cf256/test"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--actor-batch", type=int, default=32)
    ap.add_argument("--pool", type=int, default=3000)
    ap.add_argument("--refill-every", type=int, default=500)
    ap.add_argument("--refill-n", type=int, default=300)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--scale", type=float, default=None, help="reward tanh(l / scale); default: the WM run's margin_scale.json")
    ap.add_argument("--safe-frac", type=float, default=0.5)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", choices=["actor", "cmax"], default="actor",
                    help="backup: V at the actor's next state, or the max over a candidate set (actor, recorded, "
                         "recorded +-1 along world x / y, hold)")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)

    wm, scale = load_dino_wm(args.wm, dev); wm.eval()
    for p in wm.parameters(): p.requires_grad_(False)
    scale = args.scale or scale or 1.0
    enc = make_encoder(wm, dev); norm = ActionNormalizer.load(f"{args.wm}/action_norm.json")
    lt = lambda l: torch.tanh(l / scale)
    D = hj_obs_dim(wm); print(f"WM {args.wm}: obs dim {D}, reward tanh(l/{scale})", flush=True)
    qpol = None
    if args.q_policy:
        from franka_skittles.safety_filter import load_hj_policy
        qpol = load_hj_policy(args.q_policy, D, 7, dev)
    br = Branches(wm, enc, norm, args.branches)
    t0 = time.time(); pool = Pool(wm, enc, norm, args.dirs, args.pool, args.seed)
    print(f"pool loaded in {time.time() - t0:.0f}s", flush=True)

    V, Vt, pi = VNet(D).to(dev), VNet(D).to(dev), Actor(D).to(dev); Vt.load_state_dict(V.state_dict())
    opt_v = torch.optim.Adam(V.parameters(), lr=3e-4); opt_a = torch.optim.Adam(pi.parameters(), lr=1e-4)
    g, n, log = args.gamma, args.batch, []
    a_mean = torch.as_tensor(norm.mean, device=dev); a_std = torch.as_tensor(norm.std, device=dev)

    def candidates(a_pi, a_rec):
        """(C,B,7) normalised candidate actions: actor, recorded, recorded shifted by +-1 (raw, full speed) along
        world x and y, and hold (zero motion, recorded gripper)"""
        raw = a_rec * a_std + a_mean
        C = [a_pi, a_rec]
        for d in (0, 1):
            for sgn in (1.0, -1.0):
                r = raw.clone(); r[:, d] = (r[:, d] + sgn).clamp(-1, 1); C.append((r - a_mean) / a_std)
        h = raw.clone(); h[:, :6] = 0; C.append((h - a_mean) / a_std)
        return torch.stack(C)

    def expand(s, C):  # C copies of the batch, candidate-major (row c * B + b), matching cand.reshape(C * B, 7)
        return WMState(wm, torch.cat([s.tok] * C), torch.cat([s.prop] * C), torch.cat([s.act] * C))

    def evaluate(step, loss):
        V.eval()
        r = dict(step=step, sec=round(time.time() - t0), loss=loss, **br.evaluate(wm, V, lt, g, qpol if step == 0 else None))
        V.train(); log.append(r)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        json.dump(dict(args=vars(args), log=log), open(out / "log.json", "w"), indent=1)

    evaluate(0, None); t0 = time.time()
    # persistent imagined walkers: each starts at a real window, is advanced one WM step per update (recorded actions
    # or pi_safe + noise), and is replaced by a fresh window after k ~ U{0..7} steps, so the backup sees imagined
    # depths 0..7 as before at about a third of the WM cost
    st, nxt = pool.sample(n)
    age = torch.zeros(n, dtype=torch.long, device=dev); kmax = torch.randint(0, 8, (n,), device=dev)
    use_safe = torch.rand(n, device=dev) < args.safe_frac
    for step in range(1, args.steps + 1):
        with torch.no_grad():
            o, l = st.obs(); L = lt(l)
            if args.target == "actor":
                st1 = st.step(grip_st(pi(o))); o1, _ = st1.obs(); v1 = Vt(o1)
            else:
                a_rec0 = nxt.gather(1, age.clamp(max=7)[:, None, None].expand(-1, 1, 7)).squeeze(1)
                cand = candidates(grip_st(pi(o)), a_rec0); C = cand.shape[0]
                o1, _ = expand(st, C).step(cand.reshape(C * n, 7)).obs()
                v1 = Vt(o1).view(C, n).max(0).values
            y = (1 - g) * L + g * torch.minimum(L, v1)
        loss = F.mse_loss(V(o), y); opt_v.zero_grad(); loss.backward(); opt_v.step()
        # actor through the world model: maximise V at the imagined next state (a subset of the batch, for memory)
        m = args.actor_batch
        sub = WMState(wm, st.tok[:m], st.prop[:m], st.act[:m])
        o_a, _ = sub.obs()
        la = -V(sub.step(grip_st(pi(o_a.detach()))).obs()[0]).mean()
        opt_a.zero_grad(); la.backward(); opt_a.step()
        with torch.no_grad():
            for p, pt in zip(V.parameters(), Vt.parameters()): pt.mul_(1 - args.tau).add_(args.tau * p)
        with torch.no_grad():  # advance the walkers, restart the finished ones
            a_pi = grip_st((pi(o) + args.noise * torch.randn(n, 7, device=dev)).clamp(-1, 1))
            a_rec = nxt.gather(1, age.clamp(max=7)[:, None, None].expand(-1, 1, 7)).squeeze(1)
            done = age >= kmax
            st = st.where(~done, st.step(torch.where(use_safe[:, None], a_pi, a_rec))); age = age + 1
            if done.any():
                fresh, fn = pool.sample(n); st = st.where(done, fresh)
                nxt = torch.where(done[:, None, None], fn, nxt); age = torch.where(done, 0, age)
                kmax = torch.where(done, torch.randint(0, 8, (n,), device=dev), kmax)
                use_safe = torch.where(done, torch.rand(n, device=dev) < args.safe_frac, use_safe)
        if step % args.refill_every == 0: pool.refill(args.refill_n)
        if step % 100 == 0 and step < 1000: print(f"step {step} loss {loss.item():.5f} actor {la.item():.4f} {time.time() - t0:.0f}s", flush=True)
        if step % args.eval_every == 0:
            evaluate(step, loss.item())
            torch.save(dict(V=V.state_dict(), Vt=Vt.state_dict(), pi=pi.state_dict(), args=vars(args)), out / "v_nets.pt")


if __name__ == "__main__":
    main()
