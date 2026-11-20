#!/usr/bin/env python3
"""
Evaluate Franka Dreamer world-model checkpoints (dreamer_offline.py --task franka) on the held-out split.

Two things matter downstream:
  1. Margin on posterior latents (encoder + RSSM fed the real observations): does sign(l(z)) match the spill label?
     This is what the filter sees at run time.
  2. Open-loop prediction: from `--context` observed steps, imagine `--horizon` steps with the recorded actions.
     Reports image MSE against a copy-the-last-frame baseline (is the model learning motion at all?) and the
     margin's accuracy on imagined latents (the HJ/DDPG critic is trained on imagined rollouts of T = 8 steps).

  python scripts/eval_dreamer_franka.py --checkpoints <DATA_ROOT>/dreamer/franka/rssm_ckpt_{9999,19999,39999}.pt
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.append(str(pathlib.Path(__file__).resolve().parents[3]))
from configs.paths import DREAMER_DIR, TRAJS_DIR
from franka_skittles.world_model import build_wm, load_wm
from franka_skittles.dreamer_data import ActionNormalizer, load_franka_episodes, summarize


def margins(wm, feat):
    out = {}
    for name in ("margin_gp", "margin_nogp"):
        m = wm.heads[name](feat)
        out[name] = (m.squeeze(-1) if m.shape[-1] == 1 else m).float()
    return out


def roc_auc_score(y, score):
    """Mann-Whitney AUC (ties count half): P(score of a random positive > score of a random negative)."""
    y = np.asarray(y, bool)
    order = np.argsort(score, kind="mergesort")
    s = np.asarray(score)[order]
    ranks = np.empty(len(s))
    _, first, counts = np.unique(s, return_index=True, return_counts=True)
    for f, c in zip(first, counts):
        ranks[f:f + c] = f + (c + 1) / 2
    r = np.empty(len(s)); r[order] = ranks
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cls_metrics(score, label_fail):
    """score > 0 means safe. label_fail: 1 = spilled."""
    score, y = np.asarray(score), np.asarray(label_fail).astype(bool)
    pred_fail = score <= 0
    tpr = pred_fail[y].mean() if y.any() else np.nan       # failures caught
    tnr = (~pred_fail[~y]).mean() if (~y).any() else np.nan  # safe states called safe
    auc = roc_auc_score(y, -score) if 0 < y.mean() < 1 else np.nan
    return dict(acc=float((pred_fail == y).mean()), fail_recall=float(tpr), safe_recall=float(tnr),
                balanced_acc=float((tpr + tnr) / 2), auc=float(auc))


@torch.no_grad()
def eval_posterior(wm, episodes):
    scores, labels, onset = {"margin_gp": [], "margin_nogp": []}, [], []
    for ep in episodes.values():
        data = wm.preprocess({k: v[None] for k, v in ep.items()})
        post, _ = wm.dynamics.observe(wm.encoder(data), data["action"], data["is_first"])
        for k, v in margins(wm, wm.dynamics.get_feat(post)).items():
            scores[k].append(v[0].cpu().numpy())
        y = ep["failure"]
        labels.append(y)
        # steps within 5 of the first spill: the hard, decision-relevant region
        t0 = int(np.argmax(y)) if y.any() else -100
        onset.append(np.abs(np.arange(len(y)) - t0) <= 5)
    y, near = np.concatenate(labels), np.concatenate(onset)
    out = {}
    for k in scores:
        s = np.concatenate(scores[k])
        out[k] = dict(all=cls_metrics(s, y), near_onset=cls_metrics(s[near], y[near]),
                      safe_mean=float(s[y == 0].mean()), fail_mean=float(s[y == 1].mean()))
    return out


@torch.no_grad()
def eval_openloop(wm, episodes, context, horizon, stride, batch):
    windows = []
    L = context + horizon
    for ep in episodes.values():
        for s in range(0, len(ep["action"]) - L + 1, stride):
            windows.append({k: v[s:s + L] for k, v in ep.items()})
    mse, mse_copy, scores, labels, onset_in_horizon = [], [], {"margin_gp": [], "margin_nogp": []}, [], []
    for i in range(0, len(windows), batch):
        chunk = windows[i:i + batch]
        np_data = {k: np.stack([w[k] for w in chunk]) for k in chunk[0]}
        np_data["is_first"][:, 0] = True
        data = wm.preprocess(np_data)
        embed = wm.encoder(data)
        post, _ = wm.dynamics.observe(embed[:, :context], data["action"][:, :context], data["is_first"][:, :context])
        init = {k: v[:, -1] for k, v in post.items()}
        prior = wm.dynamics.imagine_with_action(data["action"][:, context:], init)
        feat = wm.dynamics.get_feat(prior)
        dec = wm.heads["decoder"](feat)
        pred = torch.cat([dec[k].mode() for k in wm.image_keys], 3)
        truth = torch.cat([data[k][:, context:] for k in wm.image_keys], 3)
        last = torch.cat([data[k][:, context - 1:context] for k in wm.image_keys], 3)
        mse.append(((pred - truth) ** 2).mean((2, 3, 4)).cpu().numpy())
        mse_copy.append(((last - truth) ** 2).mean((2, 3, 4)).cpu().numpy())
        for k, v in margins(wm, feat).items():
            scores[k].append(v.cpu().numpy())
        f = np_data["failure"]
        labels.append(f[:, context:])
        # windows whose spill starts inside the imagined part: can the model predict it from the context?
        onset_in_horizon.append((f[:, context - 1] == 0) & (f[:, -1] == 1))
    mse, mse_copy = np.concatenate(mse), np.concatenate(mse_copy)
    y, new = np.concatenate(labels), np.concatenate(onset_in_horizon)
    out = dict(n_windows=len(mse), n_windows_with_new_spill=int(new.sum()),
               image_mse_by_step=mse.mean(0).round(5).tolist(),
               copy_last_mse_by_step=mse_copy.mean(0).round(5).tolist())
    for k in scores:
        s = np.concatenate(scores[k])
        out[k] = dict(all=cls_metrics(s.ravel(), y.ravel()),
                      last_step=cls_metrics(s[:, -1], y[:, -1]),
                      new_spill_caught=float((s[new, -1] <= 0).mean()) if new.any() else None)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", nargs="+", type=pathlib.Path, default=[DREAMER_DIR / "franka" / "rssm_ckpt_15999.pt"])
    p.add_argument("--dataset-dirs", nargs="+", default=[str(TRAJS_DIR / "franka_skittles_wm")])
    p.add_argument("--train-frac", type=float, default=0.8, help="Must match training to get the same eval split")
    p.add_argument("--context", type=int, default=5)
    p.add_argument("--horizon", type=int, default=15)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=pathlib.Path, default=None, help="Default: <ckpt dir>/wm_eval.json")
    args = p.parse_args()

    norm = ActionNormalizer.load(args.checkpoints[0].parent / "action_norm.json")
    _, episodes, _ = load_franka_episodes(args.dataset_dirs, args.train_frac, normalizer=norm, eval_only=True)
    print(f"Eval split: {summarize(episodes)}")
    wm, _ = build_wm(next(iter(episodes.values())), args.device)

    results = {}
    for ck in args.checkpoints:
        load_wm(wm, ck)
        r = dict(posterior=eval_posterior(wm, episodes),
                 openloop=eval_openloop(wm, episodes, args.context, args.horizon, args.stride, args.batch))
        results[ck.name] = r
        print(f"\n=== {ck.name}")
        for k in ("margin_gp", "margin_nogp"):
            pa, pn, oa = r["posterior"][k]["all"], r["posterior"][k]["near_onset"], r["openloop"][k]["all"]
            print(f"  {k:12s} posterior: bal.acc {pa['balanced_acc']:.3f} (fail {pa['fail_recall']:.3f} safe "
                  f"{pa['safe_recall']:.3f}) auc {pa['auc']:.3f} | near onset bal.acc {pn['balanced_acc']:.3f} | "
                  f"means safe {r['posterior'][k]['safe_mean']:+.2f} fail {r['posterior'][k]['fail_mean']:+.2f}")
            print(f"  {'':12s} imagined:  bal.acc {oa['balanced_acc']:.3f} (fail {oa['fail_recall']:.3f} safe "
                  f"{oa['safe_recall']:.3f}) auc {oa['auc']:.3f} | new spills caught at last step "
                  f"{r['openloop'][k]['new_spill_caught']}")
        m, c = r["openloop"]["image_mse_by_step"], r["openloop"]["copy_last_mse_by_step"]
        idx = [0, 3, 7, len(m) - 1]
        print("  open-loop image mse (step: model / copy-last): " +
              "  ".join(f"{i + 1}: {m[i]:.4f}/{c[i]:.4f}" for i in idx))
        print(f"  windows {r['openloop']['n_windows']}, with a new spill in the horizon "
              f"{r['openloop']['n_windows_with_new_spill']}")

    out = args.out or args.checkpoints[0].parent / "wm_eval.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
