"""
Train the paper-layout DINO-WM (franka_skittles/dino_wm.py: DinoWM3, Dino3Encoder) on Franka Skittles trajectories,
following Nakamura et al. 2025 (App. 9.2, Table 6): frozen DINOv3 ViT-S+/16 patch tokens precomputed offline (no
augmentation), 1-step teacher-forced prediction over windows of hist + 1 = 4 frames, predictor lr 5e-5, action
encoder lr 5e-4, batch 16, 100k iterations. Then the margin head (mean-pooled latent, 2-layer MLP with LayerNorm) is
trained on the real frames' pooled features with the WGAN-GP + sign loss (paper hardware weights by default).

DINOv3 tokens (256 x 768 fp16 = 393 KB per frame) don't fit in RAM for all frames, so they are written once to a
.npy memmap under --cache-dir (keep it on a local disk, not NFS), with the per-frame mean token (for the margin head),
proprio, actions and failure labels next to it.

  cd src/latent_cbf && ../../.venv/bin/python scripts/dino3_wm_train.py --out ../../data/dino_wm/run5 \
      --train-dirs ../../data/trajs/franka_paper/train --val-dirs ../../data/trajs/franka_paper/test
"""
import argparse, getpass, hashlib, json, os, pathlib, sys, time

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from franka_skittles.dino_wm import Dino3Encoder, DinoWM3, margin_loss
from franka_skittles.dreamer_data import ActionNormalizer, find_files, _traj_refs


class Q8Rows:
    """int8 token memmap with a per-token absmax scale; indexing returns float16 like the plain fp16 cache."""

    def __init__(self, q, scale):
        self.q, self.scale = q, scale
        self.shape = q.shape; self.dtype = np.dtype(np.float16)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        return (self.q[idx].astype(np.float32) * self.scale[idx].astype(np.float32)).astype(np.float16)  # fp32 math: 2.5x faster than numpy fp16


CACHE_INT8 = False


def encode_cached(dirs, enc, norm, cache_dir: pathlib.Path, chunk=256):
    """Encode all trajectories under `dirs` into a memmap cache (reused if the file list matches). With CACHE_INT8 the
    tokens are stored as int8 with a per-token absmax scale (half the disk of fp16)."""
    refs = _traj_refs(find_files(dirs))
    fk, wk = enc.h5_keys
    key = hashlib.md5(json.dumps([[str(p), k] for p, k in refs] + ([fk] if fk != "observations" else [])
                                 + (["int8"] if CACHE_INT8 else [])).encode()).hexdigest()[:12]
    d = cache_dir / key
    if (d / "done").exists():
        print(f"token cache hit {d} ({len(refs)} trajectories)", flush=True)
    else:
        d.mkdir(parents=True, exist_ok=True)
        lens = []
        for p, k in refs:
            with h5py.File(p, "r") as f:
                lens.append(f["trajectories"][k][fk].shape[0])
        n = int(sum(lens))
        if CACHE_INT8:
            tok = np.lib.format.open_memmap(d / "tok8.npy", "w+", np.int8, (n, *enc.tok_shape))
            scl = np.lib.format.open_memmap(d / "scale.npy", "w+", np.float16, (n, enc.tok_shape[0], 1))
        else:
            tok = np.lib.format.open_memmap(d / "tok.npy", "w+", np.float16, (n, *enc.tok_shape))
        mean = np.zeros((n, enc.tok_shape[1]), np.float32)
        prop = np.zeros((n, 8), np.float32); act = np.zeros((n, 7), np.float32); fail = np.zeros(n, bool)
        eps, i = [], 0
        for (p, k), L in zip(tqdm(refs, desc=f"encoding {len(refs)} trajectories -> {d}", ncols=0), lens):
            with h5py.File(p, "r") as f:
                g = f["trajectories"][k]
                front, wrist = g[fk][:], g[wk][:]
                prop[i:i + L] = g["states"][:]
                act[i:i + L - 1] = norm.normalize(g["actions"][:])  # action taken AT frame t (last frame: none)
                fail[i + 1:i + L] = g["failures"][:] > 0.5          # failures[t] follows action t -> frame t+1
            for j in range(0, L, chunk):
                t = enc(front[j:j + chunk], wrist[j:j + chunk])
                if CACHE_INT8:
                    tf = t.float()
                    sc = tf.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 127.0
                    tok[i + j:i + min(j + chunk, L)] = torch.round(tf / sc).clamp(-127, 127).to(torch.int8).cpu().numpy()
                    scl[i + j:i + min(j + chunk, L)] = sc.half().cpu().numpy()
                else:
                    tok[i + j:i + min(j + chunk, L)] = t.cpu().numpy()
                mean[i + j:i + min(j + chunk, L)] = t.float().mean(1).cpu().numpy()
            eps.append((i, L)); i += L
        tok.flush(); del tok
        if CACHE_INT8:
            scl.flush(); del scl
        np.savez(d / "meta.npz", mean=mean, prop=prop, act=act, fail=fail, eps=np.array(eps))
        json.dump([[str(p), k] for p, k in refs], open(d / "refs.json", "w"))
        (d / "done").touch()
    m = np.load(d / "meta.npz")
    tokm = (Q8Rows(np.load(d / "tok8.npy", mmap_mode="r"), np.load(d / "scale.npy", mmap_mode="r"))
            if (d / "tok8.npy").exists() else np.load(d / "tok.npy", mmap_mode="r"))
    return dict(tok=tokm, mean=m["mean"], prop=m["prop"], act=m["act"],
                fail=m["fail"], eps=[tuple(e) for e in m["eps"]], refs=[p for p, _ in json.load(open(d / "refs.json"))],
                keys=[k for _, k in json.load(open(d / "refs.json"))])


class CatRows:
    """Row-concatenation of several token memmaps (one cache per data directory) without copying them. Supports the
    two access patterns used here: a slice inside one part (training windows never cross an episode, so never a part)
    and a sorted integer index array (margin batches / validation frames)."""

    def __init__(self, parts):
        self.parts = parts
        self.off = np.cumsum([0] + [len(t) for t in parts])
        self.shape = (int(self.off[-1]), *parts[0].shape[1:]); self.dtype = parts[0].dtype

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            j = int(np.searchsorted(self.off, idx.start, "right")) - 1
            assert idx.stop <= self.off[j + 1], "slice crosses two cached directories"
            return self.parts[j][idx.start - self.off[j]:idx.stop - self.off[j]]
        idx = np.asarray(idx); part = np.searchsorted(self.off, idx, "right") - 1
        out = np.empty((len(idx), *self.shape[1:]), self.dtype)
        for j in np.unique(part):
            m = part == j
            out[m] = self.parts[j][idx[m] - self.off[j]]
        return out


def encode_cached_per_dir(dirs, enc, norm, cache_dir: pathlib.Path):
    """encode_cached for each entry separately (so adding a directory only encodes that one), joined in order. An entry
    "A,B" is one cache over both directories (= the cache an earlier run made with --train-dirs A B)."""
    ds = [encode_cached(d.split(","), enc, norm, cache_dir) for d in dirs]
    off = np.cumsum([0] + [len(d["fail"]) for d in ds])
    return dict(tok=CatRows([d["tok"] for d in ds]), **{k: np.concatenate([d[k] for d in ds]) for k in ("mean", "prop", "act", "fail")},
                eps=[(s + o, L) for d, o in zip(ds, off) for s, L in d["eps"]],
                refs=[r for d in ds for r in d["refs"]], keys=[k for d in ds for k in d["keys"]])


def keep_episodes(data, manifest):
    """Restrict a cached dataset to the episodes listed in manifest["keep"] ([path, key] pairs, paths normalised).
    The cache itself is unchanged; dropped episodes' frames are marked in data["dropped"]."""
    import os
    want = {(os.path.normpath(p), k) for p, k in json.load(open(manifest))["keep"]}
    dropped = np.ones(len(data["fail"]), bool); eps, refs, keys = [], [], []
    for (s0, L), p, k in zip(data["eps"], data["refs"], data["keys"]):
        if (os.path.normpath(p), k) in want:
            eps.append((s0, L)); refs.append(p); keys.append(k); dropped[s0:s0 + L] = False
    return dict(data, eps=eps, refs=refs, keys=keys, dropped=dropped)


FRAMESKIP = 1  # set from --frameskip in main()


class Windows(torch.utils.data.Dataset):
    """W frames FRAMESKIP env steps apart; each frame's action = the FRAMESKIP env actions after it, concatenated."""
    def __init__(self, data, W):
        self.d, self.W, F = data, W, FRAMESKIP
        self.starts = np.array([s + t for s, L in data["eps"] for t in range(L - W * F + 1 if F > 1 else L - W + 1)])

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s, F = self.starts[i], FRAMESKIP
        if F == 1:
            sl = slice(s, s + self.W)
            return (torch.from_numpy(np.array(self.d["tok"][sl])), torch.from_numpy(self.d["prop"][sl]),
                    torch.from_numpy(self.d["act"][sl]))
        idx = s + F * np.arange(self.W)
        act = np.stack([self.d["act"][t:t + F].reshape(-1) for t in idx])
        return (torch.from_numpy(np.array(self.d["tok"][idx])), torch.from_numpy(self.d["prop"][idx]), torch.from_numpy(act))


def loader(data, W, batch, workers, steps=None):
    ds = Windows(data, W)
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=(steps or 1) * batch)
    return torch.utils.data.DataLoader(ds, batch, sampler=sampler, num_workers=workers, pin_memory=True,
                                       drop_last=True, persistent_workers=workers > 0, prefetch_factor=4 if workers else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--train-dirs", nargs="+", required=True)
    ap.add_argument("--val-dirs", nargs="+", required=True)
    ap.add_argument("--action-norm", default="../../data/dreamer/franka_v2/action_norm.json")
    ap.add_argument("--cache-dir", type=pathlib.Path,  # node-local scratch: $SLURM_TMPDIR on Compute Canada, else /tmp/<user>
                    default=pathlib.Path(os.environ["SLURM_TMPDIR"]) / "dino3_cache" if os.environ.get("SLURM_TMPDIR")
                    else pathlib.Path(f"/tmp/{getpass.getuser()}_dino3_cache"))  # same path as before on the lab machines
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5, help="predictor lr (paper: 5e-5)")
    ap.add_argument("--act-lr", type=float, default=5e-4, help="action encoder lr (paper: 5e-4)")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--margin-steps", type=int, default=15000)
    ap.add_argument("--margin-lr", type=float, default=1e-4)
    ap.add_argument("--margin-batch", type=int, default=256)
    ap.add_argument("--margin-weights", type=float, nargs=4, default=[0.2, 100.0, 10.0, 0.02],
                    metavar=("ZS", "SIGN", "GP", "BETA"))
    ap.add_argument("--margin-std", action="store_true", help="standardise the margin head's pooled latent per dim")
    ap.add_argument("--margin-head", choices=["mean", "attn", "patchmin"], default="mean",
                    help="mean: paper (avg-pooled latent); attn: learned-query attention pooling; patchmin: per-patch "
                         "scores, smooth min (both see single-patch evidence, e.g. one spilled candy)")
    ap.add_argument("--margin-val-frames", type=int, default=4096)
    ap.add_argument("--img-src", type=int, default=128, help="stored frame size the encoder reads (256: native renders)")
    ap.add_argument("--margin-only", action="store_true", help="load --out/dino_wm.pt and only (re)train the margin head")
    ap.add_argument("--seed", type=int, default=0, help="torch / numpy seed (init, batch sampling)")
    ap.add_argument("--init-from", type=pathlib.Path, default=None,
                    help="fine-tune: start the predictor from <dir>/dino_wm.pt (keeps its proprio normalisation; fresh margin head)")
    ap.add_argument("--cache-per-dir", action="store_true",
                    help="one token cache per --train-dirs / --val-dirs entry (new directories only encode themselves; "
                         "'A,B' = one cache for A and B together)")
    ap.add_argument("--margin-exclude", nargs="+", default=[],
                    help="train the margin head without the trajectories whose file path contains any of these strings "
                         "(e.g. drop_regrasp filter_cbf branch_); the world model's data / cache are unchanged")
    ap.add_argument("--episode-keep", type=pathlib.Path, default=None,
                    help="json manifest {'keep': [[path, key], ...]}: train / validate the world model AND the margin on "
                         "these episodes only (the token cache is still built over all of --train-dirs / --val-dirs)")
    ap.add_argument("--act-emb", type=int, default=10,
                    help="width of the action embedding concatenated to every patch (paper: 10; 0 = none)")
    ap.add_argument("--cache-int8", action="store_true", help="store cached tokens as int8 + per-token scale (half the disk)")
    ap.add_argument("--frameskip", type=int, default=1,
                    help="2026-12-15: env steps per WM step (DINO-WM uses 5); the action input is the F env actions "
                         "concatenated (7F); 1 = every 20 Hz step (run20)")
    ap.add_argument("--rollout-k", type=int, default=0,
                    help="2026-12-15: add an open-loop K-step rollout loss (model fed its own predictions, gradients "
                         "through all steps); 0 = teacher-forced 1-step only (paper)")
    ap.add_argument("--rollout-w", type=float, default=1.0, help="weight of the rollout loss")
    ap.add_argument("--prop-res", action="store_true",
                    help="2026-12-17: predict the proprio change + a linear action -> change path (not the paper)")
    ap.add_argument("--prop-w", type=float, default=0.1, help="proprio loss weight (0.1 = previous fixed value)")
    ap.add_argument("--act-add", action="store_true",
                    help="also add an MLP projection of the action (to the full token width) to every patch token "
                         "(action-strength test, not the paper)")
    a = ap.parse_args()
    global CACHE_INT8
    CACHE_INT8 = a.cache_int8
    a.out.mkdir(parents=True, exist_ok=True)
    a.arch, a.margin_pool = "dino3", a.margin_head
    json.dump({k: str(v) for k, v in vars(a).items()}, open(a.out / "args.json", "w"), indent=1)
    dev = "cuda"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    norm = ActionNormalizer.load(a.action_norm); norm.save(a.out / "action_norm.json")
    enc = Dino3Encoder(dev, src_size=a.img_src)
    ec = encode_cached_per_dir if a.cache_per_dir else encode_cached
    tr = ec(a.train_dirs, enc, norm, a.cache_dir); va = ec(a.val_dirs, enc, norm, a.cache_dir)
    del enc; torch.cuda.empty_cache()
    if a.episode_keep:
        tr, va = keep_episodes(tr, a.episode_keep), keep_episodes(va, a.episode_keep)
        print(f"episode manifest {a.episode_keep}: train {len(tr['eps'])} episodes ({(~tr['dropped']).sum()} frames), "
              f"val {len(va['eps'])} episodes", flush=True)
    print(f"train frames {len(tr['fail'])} ({tr['fail'].mean():.1%} failure), val frames {len(va['fail'])}", flush=True)

    global FRAMESKIP
    FRAMESKIP = a.frameskip
    if a.margin_only:  # architecture flags come from the trained checkpoint
        a.prop_res = bool(torch.load(a.out / "dino_wm.pt", map_location="cpu", weights_only=False)["args"].get("prop_res", False))
    wm = DinoWM3(depth=a.depth, margin_std=a.margin_std, margin_head=a.margin_head,
                 act_emb=a.act_emb, act_add=a.act_add, n_act=7 * a.frameskip, prop_res=a.prop_res).to(dev)
    ck_path = a.out / "dino_wm.pt"
    log = open(a.out / "log.jsonl", "a")
    save = lambda step: torch.save(dict(model=wm.state_dict(), args=vars(a), step=step), ck_path)
    H = wm.hist
    if a.margin_only:
        sd = {k: v for k, v in torch.load(ck_path, map_location=dev, weights_only=False)["model"].items()
              if not k.startswith("margin.")}  # fresh margin head
        missing, unexpected = wm.load_state_dict(sd, strict=False)
        assert not unexpected and all(k.startswith("margin.") for k in missing), (missing, unexpected)
    else:
        if a.init_from:
            sd = {k: v for k, v in torch.load(a.init_from / "dino_wm.pt", map_location=dev, weights_only=False)["model"].items()
                  if not k.startswith("margin.")}
            missing, unexpected = wm.load_state_dict(sd, strict=False)
            assert not unexpected and all(k.startswith("margin.") for k in missing), (missing, unexpected)
            print(f"fine-tuning from {a.init_from}/dino_wm.pt", flush=True)
        else:
            kp = tr["prop"][~tr["dropped"]] if "dropped" in tr else tr["prop"]
            wm.prop_mean.copy_(torch.from_numpy(kp.mean(0))); wm.prop_std.copy_(torch.from_numpy(kp.std(0) + 1e-6))
        act_params = [p for n, p in wm.named_parameters() if n.startswith(("act_enc.", "act_add.", "act_prop."))]
        dyn_params = [p for n, p in wm.named_parameters() if not n.startswith(("margin.", "act_enc.", "act_add.", "act_prop."))]
        opt = torch.optim.AdamW([dict(params=dyn_params, lr=a.lr), dict(params=act_params, lr=a.act_lr)], weight_decay=0.01)
        warm = 1000
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
        print(f"predictor params {sum(p.numel() for p in dyn_params + act_params) / 1e6:.1f}M", flush=True)
        K = a.rollout_k
        dl = iter(loader(tr, H + max(K, 1), a.batch, a.workers, a.steps))
        t0 = time.time()
        for step in range(1, a.steps + 1):
            wm.train()
            tok, prop, act = (x.to(dev, non_blocking=True) for x in next(dl))
            p = wm.norm_prop(prop)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pt, pp = wm(tok[:, :H], p[:, :H], act[:, :H])  # teacher forced: frames 1..H
                l_tok = F.mse_loss(pt.float(), tok[:, 1:H + 1].float()); l_prop = F.mse_loss(pp.float(), p[:, 1:H + 1])
                loss = l_tok + a.prop_w * l_prop
                if K > 1:  # open loop: frames H..H+K-1 from the model's own predictions
                    rt, rp = wm.rollout(tok[:, :H], p[:, :H], act[:, :H], act[:, H:H + K - 1], grad=True)
                    l_rt = F.mse_loss(rt.float(), tok[:, H:H + K].float()); l_rp = F.mse_loss(rp.float(), p[:, H:H + K])
                    loss = loss + a.rollout_w * (l_rt + a.prop_w * l_rp)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(dyn_params + act_params, 1.0); opt.step(); sched.step()
            if step % 100 == 0:
                rec = dict(step=step, tf_tok=l_tok.item(), tf_prop=l_prop.item(), sec=time.time() - t0)
                if K > 1: rec.update(ol_tok=l_rt.item(), ol_prop=l_rp.item())
                log.write(json.dumps(rec) + "\n"); log.flush()
                if step % 1000 == 0:
                    print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                wm.eval(); K = 4
                vdl = loader(va, H + K, 16, 0, 10)
                vs = []
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for tok, prop, act in vdl:
                        tok, prop, act = tok.to(dev), prop.to(dev), act.to(dev); p = wm.norm_prop(prop)
                        pt, pp = wm(tok[:, :H], p[:, :H], act[:, :H])
                        rt, rp = wm.rollout(tok[:, :H], p[:, :H], act[:, :H], act[:, H:H + K - 1])
                        vs.append([F.mse_loss(pt.float(), tok[:, 1:H + 1].float()).item(), F.mse_loss(pp.float(), p[:, 1:H + 1]).item(),
                                   F.mse_loss(rt.float(), tok[:, H:].float()).item(), F.mse_loss(rp.float(), p[:, H:]).item()])
                v = np.mean(vs, 0)
                rec = dict(step=step, val_tf_tok=v[0], val_tf_prop=v[1], val_ol4_tok=v[2], val_ol4_prop=v[3])
                print("VAL", " ".join(f"{k} {x:.4g}" if isinstance(x, float) else f"{k} {x}" for k, x in rec.items()), flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                save(step)

    # margin head on the real frames' mean-pooled tokens (precomputed) + proprio
    zs_w, sign_w, gp_w, beta = a.margin_weights
    mopt = torch.optim.AdamW(wm.margin.parameters(), a.margin_lr, weight_decay=0.01)
    keep = ~tr["dropped"] if "dropped" in tr else np.ones(len(tr["fail"]), bool)
    for (s0, L), p in zip(tr["eps"], tr["refs"]):
        if any(x in p for x in a.margin_exclude):
            keep[s0:s0 + L] = False
    fr_safe, fr_fail = np.flatnonzero(~tr["fail"] & keep), np.flatnonzero(tr["fail"] & keep)
    if a.margin_exclude:
        print(f"margin data: excluding {a.margin_exclude} -> {keep.sum()} of {len(keep)} train frames "
              f"({len(fr_fail)} failure)", flush=True)
    tm, tp, tf = (torch.from_numpy(tr[k]).to(dev) for k in ("mean", "prop", "fail"))
    vm, vp, vf = (torch.from_numpy(va[k]).to(dev) for k in ("mean", "prop", "fail"))
    if a.margin_std:
        km = torch.from_numpy(keep).to(dev)
        wm.margin.feat_mean.copy_(tm[km].float().mean(0)); wm.margin.feat_std.copy_(tm[km].float().std(0) + 1e-6)
    full = a.margin_head != "mean"  # heads that need every patch token (read from the memmap cache)
    if full:
        if a.margin_head == "patchmin":  # per-dim token stats over all patches of 2000 random frames
            smp = torch.from_numpy(np.array(tr["tok"][np.sort(np.random.choice(np.flatnonzero(keep), 2000, False))])).to(dev).float()
            wm.margin.feat_mean.copy_(smp.mean((0, 1))); wm.margin.feat_std.copy_(smp.std((0, 1)) + 1e-6); del smp
        vpool = np.flatnonzero(~va["dropped"]) if "dropped" in va else np.arange(len(va["fail"]))
        vi = np.sort(np.random.RandomState(0).choice(vpool, min(a.margin_val_frames, len(vpool)), False))
        vtok = torch.from_numpy(np.array(va["tok"][vi])).to(dev)
        vp, vf = vp[vi], vf[vi]

        class _Batches(torch.utils.data.IterableDataset):
            def __iter__(self):
                while True:
                    mi = np.sort(np.concatenate([np.random.choice(fr_safe, a.margin_batch // 2),
                                                 np.random.choice(fr_fail, a.margin_batch // 2)]))
                    yield mi, torch.from_numpy(np.array(tr["tok"][mi]))
        bit = iter(torch.utils.data.DataLoader(_Batches(), batch_size=None, num_workers=a.workers, prefetch_factor=2,
                                               worker_init_fn=lambda w: np.random.seed(1000 + w)))
    t0 = time.time()
    for step in range(1, a.margin_steps + 1):
        wm.train()
        if full:
            mi, mtok = next(bit); mi = mi.to(dev); mtok = mtok.to(dev, non_blocking=True)
        else:
            mi = torch.from_numpy(np.concatenate([np.random.choice(fr_safe, a.margin_batch // 2),
                                                  np.random.choice(fr_fail, a.margin_batch // 2)])).to(dev)
            mtok = tm[mi][:, None]
        ml, mm = margin_loss(wm.margin, mtok, wm.norm_prop(tp[mi]), tf[mi], zs_w, sign_w, gp_w, beta)
        mopt.zero_grad(set_to_none=True); ml.backward(); mopt.step()
        if step % 500 == 0:
            wm.eval()
            with torch.no_grad():
                if full:
                    m = torch.cat([wm.margin(vtok[j:j + 256], wm.norm_prop(vp[j:j + 256])) for j in range(0, len(vtok), 256)])
                else:
                    m = wm.margin(vm[:, None], wm.norm_prop(vp))
            bacc = 0.5 * ((m[~vf] > 0).float().mean() + (m[vf] <= 0).float().mean()).item()
            rec = dict(margin_step=step, **mm, val_margin_bacc=bacc, val_l_safe_med=m[~vf].median().item(),
                       val_l_fail_med=m[vf].median().item(), sec=time.time() - t0)
            print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
    save(a.steps)
    print("done", flush=True)


if __name__ == "__main__":
    main()
