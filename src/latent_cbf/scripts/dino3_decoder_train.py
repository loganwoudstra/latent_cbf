#!/usr/bin/env python3
"""
Visualisation-only pixel decoder for the DINOv3 DINO-WM: frozen DINOv3 patch tokens of one frame (256 patches x
[front 384 | wrist 384]) -> the 128 px front and wrist images. As in DINO-WM, the decoder is trained separately and is
NOT used by the world model, the margin, HJ training or the filter; it only turns real or imagined tokens into pictures.

Reads the token cache written by dino3_wm_train.py (--cache-dir/<key>/tok.npy + refs.json + meta.npz) and the matching
128 px images from the trajectory h5 files.

  python scripts/dino3_decoder_train.py --cache /tmp/lwoudstr_dino3_cache/9bf3c488cf02 --out <DATA_ROOT>/dino_wm/decoder
"""
import argparse, json, pathlib, sys, time
import h5py, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

D_CAM, G = 384, 16


class TokenDecoder(nn.Module):
    """(B, 256, 768) tokens -> (B, 2, 3, 128, 128) images in [0, 1] (camera 0 front, 1 wrist); one decoder shared by
    both cameras, told which camera it decodes by a learned embedding."""

    def __init__(self, width=256):
        super().__init__()
        self.inp = nn.Conv2d(D_CAM, width, 1)
        self.cam = nn.Parameter(torch.zeros(2, width, 1, 1))
        blocks, c = [], width
        for co in (256, 128, 64):  # 16 -> 32 -> 64 -> 128
            blocks += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, co, 3, padding=1), nn.GroupNorm(8, co),
                       nn.GELU(), nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU()]
            c = co
        self.up = nn.Sequential(*blocks)
        self.out = nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, tok):
        B = tok.shape[0]
        x = tok.float().view(B, G, G, 2, D_CAM).permute(0, 3, 4, 1, 2).reshape(B * 2, D_CAM, G, G)
        x = self.inp(x) + self.cam.repeat(B, 1, 1, 1)
        return torch.sigmoid(self.out(self.up(x))).view(B, 2, 3, 128, 128)


class Frames(torch.utils.data.Dataset):
    def __init__(self, cache, idx):
        self.tok = np.load(cache / "tok.npy", mmap_mode="r")
        refs = json.load(open(cache / "refs.json")); eps = np.load(cache / "meta.npz")["eps"]
        self.where = np.zeros((len(self.tok), 2), np.int64)  # frame -> (ref, t)
        for r, (s, L) in enumerate(eps):
            self.where[s:s + L, 0] = r; self.where[s:s + L, 1] = np.arange(L)
        self.refs, self.idx, self.files = refs, idx, {}

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        f = self.idx[i]; r, t = self.where[f]; p, k = self.refs[r]
        if p not in self.files:
            self.files[p] = h5py.File(p, "r")
        g = self.files[p]["trajectories"][k]
        img = np.stack([g["observations"][t], g["wrist_observations"][t]])  # (2, 128, 128, 3)
        return torch.from_numpy(np.array(self.tok[f])), torch.from_numpy(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True); dev = "cuda"; torch.manual_seed(0)
    n = len(np.load(a.cache / "tok.npy", mmap_mode="r")); rng = np.random.default_rng(0)
    perm = rng.permutation(n); val, train = perm[:2000], perm[2000:]
    dl = torch.utils.data.DataLoader(Frames(a.cache, train), a.batch, sampler=torch.utils.data.RandomSampler(
        train, replacement=True, num_samples=a.steps * a.batch), num_workers=a.workers, drop_last=True, persistent_workers=True)
    vb = next(iter(torch.utils.data.DataLoader(Frames(a.cache, val), 256, shuffle=False, num_workers=2)))
    dec = TokenDecoder().to(dev)
    opt = torch.optim.AdamW(dec.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    t0 = time.time()
    for step, (tok, img) in enumerate(dl, 1):
        tok = tok.to(dev, non_blocking=True); img = img.to(dev).permute(0, 1, 4, 2, 3).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = dec(tok)
        loss = F.l1_loss(pred.float(), img) + F.mse_loss(pred.float(), img)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % 1000 == 0 or step == a.steps:
            with torch.no_grad():
                vl = np.mean([F.l1_loss(dec(vb[0][j:j + 32].to(dev)), vb[1][j:j + 32].to(dev).permute(0, 1, 4, 2, 3).float() / 255).item()
                              for j in range(0, len(vb[0]), 32)])  # small chunks: a 256-frame pass needs ~20 GB
            print(f"step {step} loss {loss.item():.4f} val_l1 {vl:.4f} ({vl * 255:.1f}/255 per pixel) [{time.time() - t0:.0f}s]", flush=True)
            torch.save(dict(model=dec.state_dict(), cache=str(a.cache), step=step), a.out / "decoder.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
