"""Exact worst-case test of a learned Dubins filter (2026-12-21).

Instead of training a fresh adversary (noisy), compute on the grid the value of the game "a proposer picks the WORST
proposed turn rate, the (fixed, learned) CBF filter corrects it":

    W(x) = (1 - g) l~(x) + g * min{ l~(x), min_a W(f(x, filter(x, a))) },   a in 21 proposed turn rates

(same backup as V*, which uses the best of 41 actions instead). W <= 0 means some proposal sequence forces a failure
through the filter. Reports:
  - exploitable: truly safe grid states (V* > 0.05) with W <= 0 (the exact policy-agnostic failure set of the filter)
  - worst-case crash rate from the same 300 eval starts the fresh-adversary (BUST) test uses
  - sanity: the same with the exact V* as the filter's value ("vstar" as checkpoint)

  python scripts/dubins_exact_worst.py --geom orig --ckpt PATH_filter.pt [--v-param margin] [--net paper] [--cap-v 1]
"""
import argparse, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dubins_state_vq as D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", default="orig"); ap.add_argument("--ckpt", required=True, help="_filter.pt / _itNNN.pt, or 'vstar'")
    ap.add_argument("--v-param", choices=["free", "margin"], default="free"); ap.add_argument("--net", default="silu")
    ap.add_argument("--cap-v", type=int, default=0); ap.add_argument("--alpha", type=float, default=0.95)
    ap.add_argument("--n-prop", type=int, default=21); ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--max-it", type=int, default=5000); ap.add_argument("--chunk", type=int, default=32768)
    ap.add_argument("--horizon", type=int, default=400, help="attack horizon in steps (episode length)")
    ap.add_argument("--eps", type=float, default=None, help="filter safety margin (default: D.EPS = 0.02)")
    ap.add_argument("--rule", choices=["score", "nextval"], default="score", help="filter score: (1-g) l~ + g min(l~, V') "
                    "(as trained / LatentCBF) or min(l~, V') (no discount slack); --ckpt viab always uses min(margin, viab')")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    D.set_geom(a.geom); D.NET_STYLE = a.net
    if a.eps is not None: D.EPS = a.eps  # 2026-12-21: the filter's safety margin (cbf_filter reads D.EPS)
    import dubins_filter_rl as R
    dev = D.dev; tag = "" if a.geom == "orig" else f"_{a.geom}"
    vdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data/dubins_vq")
    Vstar = torch.load(f"{vdir}/vstar{tag}.pt", map_location=dev, weights_only=False); Vstar = (Vstar["V"] if isinstance(Vstar, dict) else Vstar).to(dev)
    t0 = time.time()
    A21 = torch.linspace(-D.WMAX, D.WMAX, 21, device=dev)
    if a.rule == "nextval":  # 2026-12-21 leak check: score = min(l~(x), V(x')), without the (1 - g) l~(x) slack
        R.score = lambda V, s, A: torch.minimum(D.lmap(s)[:, None], V(R.fx(s[:, None, :].expand(-1, A.shape[1], -1), A)))
    if a.ckpt == "viab":  # leak check: the UNDISCOUNTED viability value (raw margin scale), score = min(margin(x), viab(x'))
        Vv = torch.load(f"{vdir}/viab{tag}.pt", weights_only=False)["V"].to(dev)
        Vf = lambda s: D.interp(Vv, s)
        R.score = lambda V, s, A: torch.minimum(D.margin(s)[:, None], V(R.fx(s[:, None, :].expand(-1, A.shape[1], -1), A)))
        def pif(s):
            return A21[R.score(Vf, s, A21[None].expand(len(s), -1)).argmax(1)]
    elif a.ckpt == "vstar":  # sanity: the filter built from the exact value
        Vf = lambda s: D.interp(Vstar, s)
        def pif(s):  # best of 21 turn rates under V*
            return A21[R.score(Vf, s, A21[None].expand(len(s), -1)).argmax(1)]
    else:
        ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
        Vf = (R.MarginV() if a.v_param == "margin" else R.BoundedV()).to(dev); Vf.load_state_dict(ck["Vs"]); Vf.requires_grad_(False)
        if a.cap_v: Vf = R.CappedV(Vf).to(dev)
        if len(ck["pis"]) == 0:  # --greedy-safe run: pi_safe = argmax of the score over the 21 turn rates under V_safe
            def pif(s):
                return A21[R.score(Vf, s, A21[None].expand(len(s), -1)).argmax(1)]
        else:
            pif = D.Actor().to(dev); pif.load_state_dict(ck["pis"]); pif.requires_grad_(False)
    S = D.grid_states(); shape = S.shape[:-1]; X = S.reshape(-1, 3); L = D.lmap(S)
    props = torch.linspace(-D.WMAX, D.WMAX, a.n_prop, device=dev)
    # 1. the filter's response: next state for every (grid state, proposal)
    nxt = torch.empty(a.n_prop, len(X), 3, device=dev)
    with torch.no_grad():
        for k in range(a.n_prop):
            for i in range(0, len(X), a.chunk):
                x = X[i:i + a.chunk]
                u = R.cbf_filter(Vf, pif, x, props[k].expand(len(x)), a.alpha)[0]
                nxt[k, i:i + a.chunk] = D.f(x, u)
    print(f"filter responses: {a.n_prop} proposals x {len(X)} states ({time.time() - t0:.0f}s)", flush=True)
    nxt = nxt.view(a.n_prop, *shape, 3)
    # 2. value iteration of the worst-case game, from V*
    W = Vstar.clone()
    for it in range(a.max_it):
        Wn = torch.stack([D.interp(W, nxt[k]) for k in range(a.n_prop)], 0).min(0).values
        Wnew = (1 - D.GAMMA) * L + D.GAMMA * torch.minimum(L, Wn)
        d = (Wnew - W).abs().max().item(); W = Wnew
        if it % 200 == 0: print(f"  VI it {it} max change {d:.2e} ({time.time() - t0:.0f}s)", flush=True)
        if d < a.tol: break
    vs = Vstar.reshape(-1); w = W.reshape(-1)
    safe = vs > 0.05
    res = dict(ckpt=a.ckpt, v_param=a.v_param, cap_v=a.cap_v, alpha=a.alpha, n_prop=a.n_prop, vi_iters_disc=it + 1,
               disc_exploitable=((w <= 0) & safe).sum().item() / safe.sum().item())
    # 2b. PLANNER ADVERSARY in the TRUE dynamics (2026-12-21, the main result). Pure grid worst cases were unreliable:
    # undiscounted + interpolation creeps forever, nearest-cell snapping gives the adversary extra control (both called
    # even the exact-V* filter 100% breakable). Here W (discounted, converged) only GUIDES the attack: at each step the
    # adversary proposes the turn rate whose filtered next state has the lowest W; the step itself uses the exact dynamics
    # and the real filter. A lower bound on the true worst case, with no discretization advantage and no training noise.
    viab = torch.load(f"{vdir}/viab{tag}.pt", weights_only=False); ra = torch.load(f"{vdir}/ra{tag}.pt", weights_only=False)
    g = torch.Generator(device=dev); g.manual_seed(11)
    s0, _ = D.eval_starts(300, viab, ra, g, (-0.6, 0.6))       # the fresh-adversary (BUST) test's starts
    with torch.no_grad():
        s = s0.clone(); alive = torch.ones(len(s), dtype=torch.bool, device=dev); t_fail = torch.full((len(s),), -1, device=dev)
        for t in range(a.horizon):
            best_w, best_x = None, None
            for k in range(a.n_prop):
                x2 = D.f(s, R.cbf_filter(Vf, pif, s, props[k].expand(len(s)), a.alpha)[0]); w2 = D.interp(W, x2)
                if best_w is None: best_w, best_x = w2, x2
                else:
                    m = w2 < best_w; best_w = torch.where(m, w2, best_w); best_x = torch.where(m[:, None], x2, best_x)
            fail = alive & (D.margin(best_x) < 0)
            t_fail = torch.where(fail, torch.full_like(t_fail, t + 1), t_fail)
            alive &= ~fail; s = torch.where(alive[:, None], best_x, s)
            if not alive.any(): break
    tf = t_fail[t_fail > 0].float()
    # conservatism at this eps: truly viable grid states the filter calls unsafe (its value below eps)
    with torch.no_grad():
        vf = torch.cat([Vf(X[i:i + 65536]) for i in range(0, len(X), 65536)])
    viable = torch.load(f"{vdir}/viab{tag}.pt", weights_only=False)["V"].to(dev).reshape(-1) > 0.05
    res.update(eps=D.EPS, false_unsafe_viable=((vf < D.EPS) & viable).sum().item() / viable.sum().item())
    res.update(horizon=a.horizon, planner_crash_eval_starts=(t_fail > 0).float().mean().item(),
               planner_steps_to_crash_median=tf.median().item() if len(tf) else None,
               planner_steps_to_crash_p10=torch.quantile(tf, 0.1).item() if len(tf) > 1 else None,
               disc_worst_case_crash_eval_starts=(D.interp(W, s0) <= 0).float().mean().item())
    res["sec"] = time.time() - t0
    print(json.dumps(res), flush=True)
    if a.out:
        torch.save(dict(W=W.cpu(), t_fail=t_fail.cpu(), **res), a.out)


if __name__ == "__main__":
    main()
