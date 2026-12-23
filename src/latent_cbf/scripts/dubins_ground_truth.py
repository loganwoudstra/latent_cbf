"""Exact grid ground truth for the state-space Dubins studies (consolidated 2026-12-21 from dubins_state_vq.py `gt` and the
former logs/dubins_gap/{viability,reach_avoid}.py, which lived outside version control).

For one obstacle layout (--geom) it writes to --out (default data/dubins_vq):
  vstar{tag}.pt  discounted safety value V* (gamma 0.99, margin tanh(l/0.15)), max over 41 turn rates
  viab{tag}.pt   UNDISCOUNTED viability kernel W = min(margin, max_a W(f(x, a))): W > 0.05 = truly safe forever
  ra{tag}.pt     undiscounted reach-avoid sets, one per evaluation goal (x 1.3, y -0.6..0.6 step 0.1):
                 RA = min(l, max(g, max_a RA(f(x, a)))), g = 0.2 - |p - goal|; evaluation starts need RA > 0.05 and W > 0.05
(tag = "" for the paper's map "orig", "_<geom>" otherwise.) The undiscounted iterations never meet a tolerance on the
grid (trilinear interpolation makes them creep down slowly), so they run a fixed 5000 iterations, as originally done.

  python src/latent_cbf/scripts/dubins_ground_truth.py --geom orig      # ~10-30 min on a GPU (DUBINS_DEV=cuda)
"""
import argparse, os, pathlib, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dubins_state_vq as D

REPO = pathlib.Path(__file__).resolve().parents[3]


def undiscounted(S, L, nxt, G=None, its=5000, tol=1e-7):
    """W = min(L, max(G, max_a W(next))) from W = min(L, G) (G = None: viability)."""
    W = L.clone() if G is None else torch.minimum(L, G)
    for it in range(its):
        best = torch.stack([D.interp(W, nxt[k]) for k in range(len(nxt))], 0).max(0).values
        Wn = torch.minimum(L, best if G is None else torch.maximum(G, best))
        d = (Wn - W).abs().max().item(); W = Wn
        if d < tol: break
    return W, it + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", default="orig", choices=list(D.GEOMS))
    ap.add_argument("--out", default=str(REPO / "data" / "dubins_vq"))
    ap.add_argument("--skip-vstar", action="store_true", help="reuse an existing vstar{tag}.pt")
    a = ap.parse_args()
    D.set_geom(a.geom); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True); tag = D.GEOM_TAG; dev = D.dev
    t0 = time.time()
    if not a.skip_vstar:
        D.value_iteration(out)  # writes vstar{tag}.pt
    S = D.grid_states(); L = D.margin(S); A = D.A41.to(dev)
    nxt = torch.stack([D.f(S, A[k].expand(S.shape[:-1])) for k in range(len(A))], 0)
    W, its = undiscounted(S, L, nxt)
    torch.save(dict(V=W.cpu(), grid=D.GRID), out / f"viab{tag}.pt")
    print(f"viability: {its} its, W > 0.05 on {(W > 0.05).float().mean():.3f} of the grid ({time.time() - t0:.0f}s)", flush=True)
    GOAL_R, GX = 0.2, D.GOAL_X; GY = torch.linspace(-0.6, 0.6, 13)
    ra = []
    for gy in GY.tolist():
        G = GOAL_R - torch.linalg.norm(S[..., :2] - torch.tensor([GX, gy], device=dev), dim=-1)
        V, its = undiscounted(S, L, nxt, G)
        ra.append(V.cpu()); print(f"reach-avoid goal y {gy:+.1f}: {its} its, RA > 0 on {(V > 0).float().mean():.3f}", flush=True)
    torch.save(dict(V=torch.stack(ra), goal_x=GX, goal_y=GY, grid=D.GRID), out / f"ra{tag}.pt")
    print(f"done ({time.time() - t0:.0f}s) -> {out}", flush=True)


if __name__ == "__main__":
    main()
