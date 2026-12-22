"""Diagnostics for the latent Dubins V-vs-Q study (2026-12-13): why do all four methods fail ~13% at alpha 0.85 through
the Dreamer WM while the true-state oracle fails 0%?

  margin  : the WM margin head on held-out dataset frames vs the true distance to the obstacles (perception)
  action  : WM action response, the Dubins analogue of the Franka Table V. From held-out frames, imagine 8 steps of
            constant turn rate (-2, 0, +2) and compare with the true dynamics: car position found in the decoded image
            (blue pixels) vs the same detector on the real rendering of the true future state, heading from the decoded
            obs_state, and the imagined margin vs the true distance. Plus: does the imagined min-margin rank the three
            turns like the true min-distance does?
  starts  : closed loop (alpha 0.85) per episode for the seed-0 networks of each method (needs *_nets.pt): do the
            methods fail on the same starts, and where are the cars when they fail? Plus the margin head's view of
            each failure (margin in the frames before the collision).

  python scripts/dubins_latent_diag.py {margin,action,starts} --out DIR
"""
import argparse, json, math, pathlib, sys
import numpy as np, torch

sys.path.append(str(pathlib.Path(__file__).resolve().parent))
import dubins_latent_vq as LV
import dubins_state_vq as S

dev = "cuda"


def heldout(out, n, seed=0):
    d = torch.load(out / "latent_dataset.pt"); _, te = LV.split(d)
    g = torch.Generator(); g.manual_seed(seed)
    idx = torch.nonzero(te).squeeze(1); idx = idx[torch.randperm(len(idx), generator=g)[:n]]
    return d["z"][idx].to(dev), d["x"][idx].to(dev)


def bins(v, edges):
    return [((v >= lo) & (v < hi)) for lo, hi in zip(edges[:-1], edges[1:])]


@torch.no_grad()
def margin(args, lm):
    z, x = heldout(args.out, 40000)
    m = lm.lmap(z); dist = S.margin(x)  # S.WALLS is False: obstacle distance only
    print(f"{len(z)} held-out frames; true distance to obstacles: {(dist < 0).float().mean():.1%} inside an obstacle")
    edges = [-1, 0, 0.05, 0.1, 0.2, 0.3, 0.5, 5]
    print(f"{'true distance':>16s} {'n':>6s} {'margin<0':>9s} {'median margin':>14s}")
    for (lo, hi), b in zip(zip(edges[:-1], edges[1:]), bins(dist, edges)):
        if b.sum():
            print(f"  [{lo:5.2f},{hi:5.2f}) {b.sum().item():6d} {(m[b] < 0).float().mean():9.1%} {m[b].median():+14.3f}")
    # rank agreement: AUC of the margin for 'within 0.1 of an obstacle'
    pos = dist < 0.1; a, b = m[pos], m[~pos]
    auc = ((a[:, None] < b[None, :1000]).float().mean()).item() if len(a) and len(b) else float("nan")
    r = np.corrcoef(m.cpu(), torch.tanh(dist / S.LSCALE).cpu())[0, 1]
    print(f"AUC(margin low <-> true distance < 0.1) {auc:.3f}; correlation with tanh(dist/0.15) {r:.3f}")


def blue_centroid(img):
    """img [..., H, W, 3] in [0,1] -> centroid (px x, px y) of car-coloured pixels, NaN if none."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mask = ((b > 0.5) & (r < 0.45) & (g < 0.45)).float()
    H, W = mask.shape[-2:]
    ys = torch.arange(H, device=img.device, dtype=torch.float32)[:, None]; xs = torch.arange(W, device=img.device, dtype=torch.float32)[None]
    n = mask.sum((-2, -1))
    cx = (mask * xs).sum((-2, -1)) / n; cy = (mask * ys).sum((-2, -1)) / n
    out = torch.stack([cx, cy], -1); out[n < 3] = float("nan")
    return out


def render(env, xs):
    """Real renderings of true states xs [N,3] -> [N,128,128,3] in [0,1] (goal moved off-screen)."""
    out = []
    for xx in xs.cpu().numpy().astype(np.float32):
        env.state = xx; env.goal_position = np.array([5.0, 5.0]); out.append(env._render_image())
    return torch.from_numpy(np.stack(out)).to(dev).float() / 255


@torch.no_grad()
def action(args, lm):
    z, x = heldout(args.out, 6000, seed=1)
    near = (S.margin(x) > 0.02) & (S.margin(x) < 0.5)  # close to an obstacle, not yet in it
    z, x = z[near][:1500], x[near][:1500]; n = len(z); H = 8
    W = torch.tensor([-2.0, 0.0, 2.0], device=dev)
    env = LV.make_env()
    px_per_unit = 128 / 3.0
    res = {}
    for wi, w in enumerate(W):
        a = w.expand(n)
        zi, xi = z.clone(), x.clone(); im_m, tr_d = [], []
        for _ in range(H):
            zi = lm.step(zi, a); xi = S.f(xi, a)
            im_m.append(lm.lmap(zi)); tr_d.append(S.margin(xi))
        im_m = torch.stack(im_m, 1); tr_d = torch.stack(tr_d, 1)
        # decoded image / heading after H steps vs the real rendering of the true state
        dec = lm.wm.heads["decoder"](zi[:, None])
        img = dec["image"].mode()[:, 0].clamp(0, 1); hd = dec["obs_state"].mode()[:, 0]
        real = render(env, xi)
        c_im, c_re = blue_centroid(img), blue_centroid(real)
        res[wi] = dict(im_m=im_m, tr_d=tr_d, c_im=c_im, c_re=c_re, hd_im=torch.atan2(hd[:, 1], hd[:, 0]), hd_re=xi[:, 2])
    c0 = blue_centroid(render(env, x))
    print(f"{n} held-out frames 0.02-0.5 from an obstacle; {H} imagined steps of constant turn rate")
    print(f"{'turn':>6s} {'car found (im/real)':>20s} {'pos. error (units)':>19s} {'heading error (rad)':>20s} {'moved: imagined / real (units)':>31s}")
    for wi, w in enumerate(W.tolist()):
        r = res[wi]; ok = ~torch.isnan(r["c_im"][:, 0]) & ~torch.isnan(r["c_re"][:, 0]) & ~torch.isnan(c0[:, 0])
        err = (r["c_im"] - r["c_re"])[ok].norm(dim=1) / px_per_unit
        mv_im = (r["c_im"] - c0)[ok].norm(dim=1) / px_per_unit; mv_re = (r["c_re"] - c0)[ok].norm(dim=1) / px_per_unit
        he = S.wrap(r["hd_im"] - r["hd_re"]).abs()
        print(f"{w:+6.1f} {(~torch.isnan(r['c_im'][:, 0])).float().mean():9.0%} / {(~torch.isnan(r['c_re'][:, 0])).float().mean():4.0%} "
              f"{err.median():19.3f} {he.median():20.3f} {mv_im.median():15.3f} / {mv_re.median():.3f}")
    # left vs right: separation between the two imagined end positions vs the real separation
    L, R = res[0], res[2]; ok = ~torch.isnan(L["c_im"][:, 0]) & ~torch.isnan(R["c_im"][:, 0]) & ~torch.isnan(L["c_re"][:, 0]) & ~torch.isnan(R["c_re"][:, 0])
    sep_im = (L["c_im"] - R["c_im"])[ok].norm(dim=1) / px_per_unit; sep_re = (L["c_re"] - R["c_re"])[ok].norm(dim=1) / px_per_unit
    print(f"left (+2) vs right (-2) after {H} steps: imagined end positions {sep_im.median():.3f} apart, real {sep_re.median():.3f} "
          f"({(sep_im / sep_re).median():.0%} of real)")
    hsep_im = S.wrap(L["hd_im"] - R["hd_im"]).abs().median(); hsep_re = S.wrap(L["hd_re"] - R["hd_re"]).abs().median()
    print(f"  heading difference: imagined {hsep_im:.2f} rad, real {hsep_re:.2f} rad")
    # ranking of the three turns by the imagined minimum margin vs the true minimum distance
    im = torch.stack([res[w]["im_m"].min(1).values for w in range(3)], 1); tr = torch.stack([res[w]["tr_d"].min(1).values for w in range(3)], 1)
    clear = (tr.max(1).values - tr.min(1).values) > 0.05
    best_ok = (im.argmax(1) == tr.argmax(1))[clear].float().mean(); worst_ok = (im.argmin(1) == tr.argmin(1))[clear].float().mean()
    sp = S.spearman_rows(im[clear], tr[clear]).mean()
    print(f"ranking of the 3 turns by imagined min margin vs true min distance ({clear.sum().item()} frames where they differ > 0.05): "
          f"safest picked right {best_ok:.0%}, most dangerous {worst_ok:.0%}, Spearman {sp:.2f}")
    hit = tr.min(1).values < 0
    print(f"true collision within {H} steps for some turn: {hit.float().mean():.0%} of frames; imagined margin < 0 for that turn: "
          f"{((im < 0) & (tr < 0)).sum().item() / max(1, (tr < 0).sum().item()):.0%}; false alarms (imagined < 0, truly safe): "
          f"{((im < 0) & (tr >= 0)).sum().item() / max(1, (tr >= 0).sum().item()):.0%}")


def starts(args, lm):
    out = args.out; Vstar = torch.load(out / "vstar_nowall.pt")["V"].to(dev)
    det = {}
    for m in ["q_ddpg", "q_max", "v_max", "v_actor"]:
        p = out / f"latent_{m}_s0_nets.pt"
        if not p.exists(): print(f"missing {p.name}"); continue
        sd = torch.load(p); Dz = 544; nets = {}
        if "q" in sd: nets["q"] = LV.QNet(Dz).to(dev)
        if "v" in sd: nets["v"] = LV.VNet(Dz).to(dev)
        if "pi" in sd: nets["pi"] = LV.Actor(Dz).to(dev)
        for k in nets: nets[k].load_state_dict(sd[k]); nets[k].eval()
        det[m] = LV.closed_loop(LV.make_scorer(m, nets, lm), lm, Vstar, 0.85, details=True)
    if not det: return
    res = {m: np.array(d["res"]) for m, d in det.items()}; s0 = np.array(next(iter(det.values()))["s0"])
    fails = {m: set(np.nonzero(r == 1)[0]) for m, r in res.items()}
    print("failures per method (alpha 0.85, seed 0, same 100 starts): " + ", ".join(f"{m} {len(f)}" for m, f in fails.items()))
    allf = set.union(*fails.values()); common = set.intersection(*fails.values())
    print(f"starts failed by any method {len(allf)}, by all {len(common)}")
    for m, f in fails.items():
        others = set.union(*[g for k, g in fails.items() if k != m]) if len(fails) > 1 else set()
        print(f"  {m:8s} failures shared with at least one other method: {len(f & others)}/{len(f)}")
    xe = np.array(next(iter(det.values()))["x_end"])
    for i in sorted(allf)[:30]:
        who = "".join("x" if i in fails[m] else "." for m in fails)
        x_end = {m: np.round(np.array(d["x_end"][i]), 2).tolist() for m, d in det.items() if i in fails[m]}
        print(f"  start {np.round(s0[i], 2).tolist()} failed by [{who}] ({' '.join(fails)}), crash states {list(x_end.values())[:2]}")
    json.dump({m: d for m, d in det.items()}, open(out / "latent_diag_starts.json", "w"))


def load_nets(out, m, lm):
    sd = torch.load(out / f"latent_{m}_s0_nets.pt"); nets = {}
    if "q" in sd: nets["q"] = LV.QNet(544).to(dev)
    if "v" in sd: nets["v"] = LV.VNet(544).to(dev)
    if "pi" in sd: nets["pi"] = LV.Actor(544).to(dev)
    for k in nets: nets[k].load_state_dict(sd[k]); nets[k].eval()
    return LV.make_scorer(m, nets, lm)


METHODS = ["q_ddpg", "q_max", "v_max", "v_actor"]


def buffer(args, lm):
    """Closed loop at alpha 0.85 with a larger eps (a buffer in the CBF constraint), seed-0 networks + the oracle."""
    Vstar = torch.load(args.out / "vstar_nowall.pt")["V"].to(dev); keys = ["fail", "goal", "out", "stall", "dev", "intervene"]
    print(f"closed loop, alpha 0.85, 100 starts: {'':14s}" + " ".join(f"{k:>9s}" for k in keys))
    for eps in (0.02, 0.1, 0.2, 0.3):
        for m in METHODS + ["oracle"]:
            r = LV.closed_loop(None, lm, Vstar, 0.85, oracle=True, eps=eps) if m == "oracle" else \
                LV.closed_loop(load_nets(args.out, m, lm), lm, Vstar, 0.85, eps=eps)
            print(f"  eps {eps:4.2f} {m:9s}{'':21s}" + " ".join(f"{r[k]:9.3f}" for k in keys), flush=True)


def trace(args, lm):
    """What the filter sees in the steps before each crash (seed-0 networks, alpha 0.85, eps 0.02)."""
    Vstar = torch.load(args.out / "vstar_nowall.pt")["V"].to(dev)
    for m in ["q_max", "v_max"]:
        tr = []; d = LV.closed_loop(load_nets(args.out, m, lm), lm, Vstar, 0.85, details=True, trace=tr)
        res = np.array(d["res"]); fails = np.nonzero(res == 1)[0]
        T = {k: torch.stack([t[k] for t in tr]).cpu().numpy() for k in tr[0]}  # [steps, n]
        print(f"\n=== {m}: {len(fails)} crashes. Last 8 steps before each of the first 6 (true state; WM margin vs true tanh(d/.15); "
              f"learned score of the chosen action / learned V; TRUE score of the chosen action / true V; nominal kept?)")
        summ = []
        for i in fails:
            last = int(np.nonzero(T["alive"][:, i])[0].max())
            for t in range(max(0, last - 7), last + 1):
                row = (T["x"][t, i], T["l_wm"][t, i], T["l_true"][t, i], T["S_a"][t, i], T["V"][t, i], T["So_a"][t, i], T["Vo"][t, i],
                       abs(T["a"][t, i] - T["an"][t, i]) < 1e-3, T["So_nom"][t, i])
                if i in fails[:6]:
                    x, lw, lt, sa, v, soa, vo, kept, son = row
                    print(f"  ep {i:3d} t{t:3d} x {np.round(x, 2).tolist()} margin wm {lw:+.2f} true {lt:+.2f} | learned S(a) {sa:+.3f} V {v:+.3f} "
                          f"| true S(a) {soa:+.3f} V* {vo:+.3f} | nominal kept {kept} (true S(nom) {son:+.3f})")
            # first step at which the TRUE value of the chosen action says 'can no longer avoid' (< 0) and how the learned one saw it
            bad = [t for t in range(last + 1) if T["So_a"][t, i] < 0]
            t0 = bad[0] if bad else None
            summ.append(dict(ep=int(i), steps_to_crash_after_true_unsafe=None if t0 is None else last - t0,
                             learned_S_at_that_step=None if t0 is None else float(T["S_a"][t0, i]),
                             learned_V_at_that_step=None if t0 is None else float(T["V"][t0, i]),
                             wm_margin_last=float(T["l_wm"][last, i]), true_margin_last=float(T["l_true"][last, i])))
            if i in fails[:6]: print("")
        print(f"summary over all {len(fails)} crashes of {m}:")
        for r in summ: print("  ", r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["margin", "action", "starts", "buffer", "trace"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--rssm", default=str(LV.RSSM))
    ap.add_argument("--n-episodes", type=int, default=100)
    a = ap.parse_args(); a.out = pathlib.Path(a.out); LV.ARGS = a
    lm = LV.LatentModel(LV.load_wm())
    {"margin": margin, "action": action, "starts": starts, "buffer": buffer, "trace": trace}[a.cmd](a, lm)
