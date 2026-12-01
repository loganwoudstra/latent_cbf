"""
Train the DINO-WM (franka_skittles/dino_wm.py) on Franka Skittles trajectories.

All frames are encoded once with frozen DINOv2 (pooled patch tokens, fp16, kept in RAM). Each batch samples windows
of hist + K frames: teacher-forced next-frame prediction on the first `hist` frames, plus a K-step open-loop rollout
from them (predictions fed back, gradients through), both regressed onto the real DINO tokens / proprio. The margin
head is trained on the real frames' tokens with the Dreamer margin_gp objective (failure label = >= 1 candy spilled).

  cd src/latent_cbf && ../../.venv/bin/python scripts/dino_wm_train.py --out ../../data/dino_wm/run1 \
      --train-dirs ../../data/trajs/franka_skittles_wm ... --val-dirs ../../data/trajs/franka_filter_rollouts_test ...
"""
import argparse, json, pathlib, sys, time

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from franka_skittles.dino_wm import N_TOK, D_DINO, DinoEncoder, DinoWM, margin_loss
from franka_skittles.dreamer_data import ActionNormalizer, find_files, _traj_refs


def load_tokens(dirs, enc, norm, chunk=512):
    refs = _traj_refs(find_files(dirs))
    lens = []
    for p, k in refs:
        with h5py.File(p, "r") as f:
            lens.append(f["trajectories"][k][getattr(enc, "h5_keys", ("observations",))[0]].shape[0])
    n = int(sum(lens))
    tok = torch.empty((n, *getattr(enc, "tok_shape", (N_TOK, D_DINO))), dtype=torch.float16)
    prop = np.zeros((n, 8), np.float32); act = np.zeros((n, 7), np.float32); fail = np.zeros(n, bool)
    starts, i = [], 0
    for (p, k), L in zip(tqdm(refs, desc=f"encoding {len(refs)} trajectories", ncols=0), lens):
        with h5py.File(p, "r") as f:
            g = f["trajectories"][k]
            fk, wk = getattr(enc, "h5_keys", ("observations", "wrist_observations"))
            front, wrist = g[fk][:], g[wk][:]
            prop[i:i + L] = g["states"][:]
            act[i:i + L - 1] = norm.normalize(g["actions"][:])  # action taken AT frame t (last frame: none)
            fail[i + 1:i + L] = g["failures"][:] > 0.5          # failures[t] follows action t -> frame t+1
        for j in range(0, L, chunk):
            tok[i + j:i + min(j + chunk, L)] = enc(front[j:j + chunk], wrist[j:j + chunk]).cpu()
        starts.append((i, L)); i += L
    return dict(tok=tok, prop=prop, act=act, fail=fail, eps=starts)


def window_index(data, W):
    return np.array([s + t for s, L in data["eps"] for t in range(L - W + 1)])


def batch(data, starts, W, dev):
    idx = torch.from_numpy(starts[:, None] + np.arange(W)[None])
    tok = data["tok"][idx.flatten()].view(len(starts), W, N_TOK, D_DINO).to(dev, non_blocking=True)
    prop = torch.from_numpy(data["prop"][idx.numpy()]).to(dev)
    act = torch.from_numpy(data["act"][idx.numpy()]).to(dev)
    fail = torch.from_numpy(data["fail"][idx.numpy()]).to(dev)
    return tok, prop, act, fail


def wm_losses(wm, tok, prop, act, K, grad=True):
    H = wm.hist
    p = wm.norm_prop(prop)
    pt, pp = wm(tok[:, :H], p[:, :H], act[:, :H])                     # teacher forced: frames 1..H
    tf_tok = F.mse_loss(pt, tok[:, 1:H + 1].float()); tf_prop = F.mse_loss(pp, p[:, 1:H + 1])
    rt, rp = wm.rollout(tok[:, :H], p[:, :H], act[:, :H], act[:, H:H + K - 1], grad=grad)  # open loop: H..H+K-1
    ol_tok = F.mse_loss(rt, tok[:, H:H + K].float()); ol_prop = F.mse_loss(rp, p[:, H:H + K])
    return tf_tok, tf_prop, ol_tok, ol_prop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--train-dirs", nargs="+", required=True)
    ap.add_argument("--val-dirs", nargs="+", required=True)
    ap.add_argument("--action-norm", default="../../data/dreamer/franka_v2/action_norm.json")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--rollout-k", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--margin-lr", type=float, default=1e-4)
    ap.add_argument("--margin-batch", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--init-from", type=pathlib.Path, default=None, help="run dir: start from its dynamics weights")
    ap.add_argument("--margin-only", action="store_true", help="with --init-from: keep its dynamics frozen and train "
                    "only a fresh margin head")
    ap.add_argument("--margin-pool", choices=["attn", "mean"], default="attn",
                    help="mean: the paper's head (average-pooled tokens, 2-layer MLP with LayerNorm)")
    ap.add_argument("--margin-weights", type=float, nargs=4, default=[0.1, 1.0, 10.0, 0.1],
                    metavar=("ZS", "SIGN", "GP", "BETA"), help="paper (hardware): 0.2 100 10 0.02")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.margin_ln_affine = False
    json.dump({k: str(v) for k, v in vars(a).items()}, open(a.out / "args.json", "w"), indent=1)
    dev = "cuda"
    torch.manual_seed(0); np.random.seed(0)
    norm = ActionNormalizer.load(a.action_norm)
    norm.save(a.out / "action_norm.json")
    enc = DinoEncoder(dev)
    tr = load_tokens(a.train_dirs, enc, norm); va = load_tokens(a.val_dirs, enc, norm)
    print(f"train frames {len(tr['fail'])} ({tr['fail'].mean():.1%} failure), val frames {len(va['fail'])}", flush=True)

    wm = DinoWM(depth=a.depth, margin_pool=a.margin_pool).to(dev)
    wm.prop_mean.copy_(torch.from_numpy(tr["prop"].mean(0))); wm.prop_std.copy_(torch.from_numpy(tr["prop"].std(0) + 1e-6))
    if a.init_from is not None:
        sd = torch.load(a.init_from / "dino_wm.pt", map_location=dev, weights_only=False)["model"]
        sd = {k: v for k, v in sd.items() if not k.startswith("margin.")}  # fresh margin head
        print("init from", a.init_from, wm.load_state_dict(sd, strict=False), flush=True)
    W = wm.hist + a.rollout_k
    tr_idx, va_idx = window_index(tr, W), window_index(va, W)
    dyn_params = [p for n, p in wm.named_parameters() if not n.startswith("margin.")]
    opt = torch.optim.AdamW(dyn_params, a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.03)
    mopt = torch.optim.AdamW(wm.margin.parameters(), a.margin_lr, weight_decay=0.01)
    # margin batches: balanced-ish frame sampling (half failure frames) from all training frames
    fr_safe, fr_fail = np.flatnonzero(~tr["fail"]), np.flatnonzero(tr["fail"])
    print(f"dynamics params {sum(p.numel() for p in dyn_params) / 1e6:.1f}M, "
          f"margin params {sum(p.numel() for p in wm.margin.parameters()) / 1e6:.2f}M", flush=True)

    t0 = time.time(); log = open(a.out / "log.jsonl", "a")
    for step in range(1, a.steps + 1):
        wm.train()
        if a.margin_only:
            tf_tok = tf_prop = ol_tok = ol_prop = torch.tensor(float("nan"))
        else:
            tok, prop, act, _ = batch(tr, np.random.choice(tr_idx, a.batch), W, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tf_tok, tf_prop, ol_tok, ol_prop = wm_losses(wm, tok, prop, act, a.rollout_k)
                loss = tf_tok + ol_tok + 0.1 * (tf_prop + ol_prop)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(dyn_params, 1.0); opt.step(); sched.step()

        mi = np.concatenate([np.random.choice(fr_safe, a.margin_batch // 2), np.random.choice(fr_fail, a.margin_batch // 2)])
        mtok = tr["tok"][torch.from_numpy(mi)].to(dev).float()
        mprop = wm.norm_prop(torch.from_numpy(tr["prop"][mi]).to(dev))
        mfail = torch.from_numpy(tr["fail"][mi]).to(dev)
        zs_w, sign_w, gp_w, beta = a.margin_weights
        ml, mm = margin_loss(wm.margin, mtok, mprop, mfail, zs_w, sign_w, gp_w, beta)
        mopt.zero_grad(set_to_none=True); ml.backward(); mopt.step()

        if step % 100 == 0:
            rec = dict(step=step, tf_tok=tf_tok.item(), ol_tok=ol_tok.item(), tf_prop=tf_prop.item(),
                       ol_prop=ol_prop.item(), **mm, sec=time.time() - t0)
            log.write(json.dumps(rec) + "\n"); log.flush()
            if step % 500 == 0:
                print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            wm.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                vs = [wm_losses(wm, *batch(va, np.random.choice(va_idx, a.batch), W, dev)[:3], a.rollout_k, grad=False) for _ in range(20)]
                vi = np.random.choice(len(va["fail"]), 4096)
                m = torch.cat([wm.margin(va["tok"][torch.from_numpy(c)].to(dev).float(),
                                         wm.norm_prop(torch.from_numpy(va["prop"][c]).to(dev))) for c in np.array_split(vi, 8)])
            f = torch.from_numpy(va["fail"][vi]).to(dev)
            bacc = 0.5 * ((m[~f] > 0).float().mean() + (m[f] <= 0).float().mean()).item()
            v = np.array([[x.item() for x in t] for t in vs]).mean(0)
            rec = dict(step=step, val_tf_tok=v[0], val_tf_prop=v[1], val_ol_tok=v[2], val_ol_prop=v[3], val_margin_bacc=bacc)
            print("VAL", " ".join(f"{k} {x:.4g}" if isinstance(x, float) else f"{k} {x}" for k, x in rec.items()), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            torch.save(dict(model=wm.state_dict(), args=vars(a), step=step), a.out / "dino_wm.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
