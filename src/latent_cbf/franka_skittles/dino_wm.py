"""
DINO-WM for the Franka Skittles task (after Zhou et al. 2024, "DINO-WM: World Models on Pre-trained Visual Features
enable Zero-shot Planning", as used by Nakamura et al. 2025 for LatentCBF).

Latent state of a frame = frozen DINOv2 ViT-S/14 patch features of the front and wrist cameras (128x128 renders
upsampled to 224 -> 16x16 patches, 2x2 average-pooled to 8x8 = 64 tokens per camera, 128 tokens x 384 dims), plus the
proprioceptive state. A ViT predictor with frame-level causal attention over a short history predicts the next
frame's tokens and proprio from the history and the action. There is no pixel decoder: the predictor is trained by
regression in DINO feature space only.

Safety margin l(z): attention-pooling head over a frame's tokens (+ proprio), trained on real (encoded) frames with
the same loss as the Dreamer margin_gp head (zero-sum + sign hinge + WGAN-style gradient penalty).

Actions are in world-model units (dreamer_data.ActionNormalizer, the franka_v2 action_norm.json), like Dreamer.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

N_CAM, POOL = 2, 2
P_SIDE = 16 // POOL
N_TOK = N_CAM * P_SIDE * P_SIDE  # 128 tokens / frame
D_DINO = 384


class DinoEncoder(nn.Module):
    """Frozen DINOv2 ViT-S/14 -> (B, N_TOK, 384) pooled patch tokens for (front, wrist) uint8 images."""

    def __init__(self, device="cuda"):
        super().__init__()
        self.net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval().half()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))
        self.device = device
        self.tok_shape = (N_TOK, D_DINO)
        self.src_size, self.h5_keys, self.obs_keys = 128, ("observations", "wrist_observations"), ("image", "wrist_image")

    @torch.no_grad()
    def forward(self, front, wrist):
        out = []
        for x in (front, wrist):
            x = torch.as_tensor(x, device=self.device).permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
            t = self.net.forward_features(((x - self.mean) / self.std).half())["x_norm_patchtokens"]
            g = t.unflatten(1, (16, 16)).permute(0, 3, 1, 2).float()
            out.append(F.avg_pool2d(g, POOL).flatten(2).transpose(1, 2))
        return torch.cat(out, 1).half()  # (B, N_TOK, 384)


class Dino3Encoder(nn.Module):
    """Frozen DINOv3 ViT-S+/16 (franka_skittles/dinov3.py), paper layout: 128 px renders upsampled to 256 -> 16x16 = 256
    patches per camera, front and wrist concatenated along the feature axis -> (B, 256, 768) fp16."""

    def __init__(self, device="cuda", size=256, src_size=128):
        super().__init__()
        from franka_skittles.dinov3 import DINOv3ViT
        # src_size: resolution of the stored / rendered frames fed in (128: the policy's renders, upsampled; 256: native
        # renders, keys observations_256 / image_256)
        self.src_size = src_size
        sfx = "" if src_size == 128 else f"_{src_size}"
        self.h5_keys = ("observations" + sfx, "wrist_observations" + sfx)
        self.obs_keys = ("image" + sfx, "wrist_image" + sfx)
        self.net = DINOv3ViT.from_pretrained().to(device).eval().half()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))
        self.device, self.size = device, size
        self.tok_shape = ((size // 16) ** 2, N_CAM * D_DINO)

    @torch.no_grad()
    def forward(self, front, wrist):
        out = []
        for x in (front, wrist):
            x = torch.as_tensor(x, device=self.device).permute(0, 3, 1, 2).float() / 255
            if x.shape[-1] != self.size:
                x = F.interpolate(x, size=self.size, mode="bicubic", align_corners=False).clamp(0, 1)
            out.append(self.net.patch_tokens(((x - self.mean) / self.std).half()))
        return torch.cat(out, -1)  # (B, 256, 768)


class Block(nn.Module):
    def __init__(self, d, heads, mlp=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))
        self.h = heads

    def forward(self, x, mask):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.n2(x))


class MarginHead(nn.Module):
    """l(z) from one frame: learned-query attention pooling over tokens, + proprio, -> scalar."""

    def __init__(self, d=D_DINO, n_prop=8, q=4, hidden=256, ln_affine=False, n_tok=N_TOK, heads=6):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d))
        self.q = nn.Parameter(torch.randn(1, q, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        # no learnable gain: the feature keeps a fixed norm, so the gradient penalty on it bounds the margin's slope
        # (with a gain, the zero-sum term inflated the features and l became a +-450 step function; run1)
        self.ln = nn.LayerNorm(q * d + n_prop, elementwise_affine=ln_affine)
        self.mlp = nn.Sequential(nn.Linear(q * d + n_prop, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def feature(self, tok, prop):
        """Normalised pooled representation (fixed norm, like a bounded latent); the gradient penalty acts here."""
        t = tok.float() + self.pos
        o, _ = self.attn(self.q.expand(len(t), -1, -1), t, t)
        return self.ln(torch.cat([o.flatten(1), prop.float()], -1))

    def forward(self, tok, prop):
        return self.mlp(self.feature(tok, prop)).squeeze(-1)


class MeanMarginHead(nn.Module):
    """Paper (Nakamura et al. 2025, App. 9.2) margin: average-pool the patch tokens (here per camera, since our cameras
    are stacked along the token axis rather than the feature axis), append proprio, two-layer MLP with LayerNorm +
    ReLU. The gradient penalty acts on the pooled latent itself."""

    def __init__(self, d=D_DINO, n_prop=8, hidden=512, per_cam=True, standardize=False):
        super().__init__()
        self.per_cam = per_cam  # True: cameras stacked on the token axis (DinoWM); False: on the feature axis (DinoWM3)
        n_vis = N_CAM * d if per_cam else d
        n = n_vis + n_prop
        self.standardize = standardize
        if standardize:  # per-dim standardisation of the pooled latent (training-set stats); the GP then acts on unit-
            # scale features, so the margin's range is not set by the raw (tiny) spread of the patch-averaged features
            self.register_buffer("feat_mean", torch.zeros(n_vis))
            self.register_buffer("feat_std", torch.ones(n_vis))
        self.mlp = nn.Sequential(nn.Linear(n, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def feature(self, tok, prop):
        if self.per_cam:
            pooled = tok.float().view(len(tok), N_CAM, -1, tok.shape[-1]).mean(2).flatten(1)
        else:
            pooled = tok.float().mean(1)
        if self.standardize:
            pooled = (pooled - self.feat_mean) / self.feat_std
        return torch.cat([pooled, prop.float()], -1)

    def forward(self, tok, prop):
        return self.mlp(self.feature(tok, prop)).squeeze(-1)


class _PatchMinScore(nn.Module):
    """(B, n_tok * d + n_prop) flat feature -> per-patch score s_i = MLP([token_i, prop, pos_i]) -> smooth min over
    patches, -tau * logsumexp(-s / tau). A single spilled candy (a fraction of one 16 px patch) can pull l below 0."""

    def __init__(self, n_tok, d, n_prop, hidden, pos_dim, tau):
        super().__init__()
        self.n_tok, self.d, self.n_prop, self.tau = n_tok, d, n_prop, tau
        self.pos = nn.Parameter(torch.randn(1, n_tok, pos_dim) * 0.02)
        self.net = nn.Sequential(nn.Linear(d + n_prop + pos_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def scores(self, z):
        B = len(z)
        x, p = z[:, :-self.n_prop].view(B, self.n_tok, self.d), z[:, -self.n_prop:]
        h = torch.cat([x, p[:, None].expand(-1, self.n_tok, -1), self.pos.expand(B, -1, -1)], -1)
        return self.net(h).squeeze(-1)  # (B, n_tok)

    def forward(self, z):
        return -self.tau * torch.logsumexp(-self.scores(z) / self.tau, 1, keepdim=True)


class PatchMinHead(nn.Module):
    """Margin from per-patch scores (smooth min over the 256 patch tokens, front | wrist features stacked as in DinoWM3).
    Tokens are standardised per feature dim (training-set stats); the gradient penalty acts on the standardised
    tokens (+ proprio), i.e. on the same input space as the mean head's."""

    def __init__(self, d=N_CAM * D_DINO, n_tok=256, n_prop=8, hidden=256, pos_dim=32, tau=0.05):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(d))
        self.register_buffer("feat_std", torch.ones(d))
        self.mlp = _PatchMinScore(n_tok, d, n_prop, hidden, pos_dim, tau)

    def feature(self, tok, prop):
        x = (tok.float() - self.feat_mean) / self.feat_std
        return torch.cat([x.flatten(1), prop.float()], -1)

    def forward(self, tok, prop):
        return self.mlp(self.feature(tok, prop)).squeeze(-1)


class DinoWM(nn.Module):
    def __init__(self, n_act=7, n_prop=8, d=384, depth=6, heads=6, hist=3, margin_ln_affine=False, margin_pool="attn"):
        super().__init__()
        # trained on windows of exactly `hist` frames with a causal mask, so a frame's temporal position (tpos)
        # always equals the number of earlier frames it sees, at training and at imagination time
        self.hist, self.n_act, self.n_prop = hist, n_act, n_prop
        self.inp = nn.Linear(D_DINO, d)
        self.pos = nn.Parameter(torch.zeros(1, 1, N_TOK, d))
        self.tpos = nn.Parameter(torch.zeros(1, hist, 1, d))
        self.act = nn.Sequential(nn.Linear(n_act, d), nn.GELU(), nn.Linear(d, d))
        self.prop = nn.Sequential(nn.Linear(n_prop, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.out_tok = nn.Linear(d, D_DINO)
        self.out_prop = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_prop))
        nn.init.trunc_normal_(self.pos, std=0.02); nn.init.trunc_normal_(self.tpos, std=0.02)
        self.margin_pool = margin_pool
        self.margin = (MeanMarginHead(n_prop=n_prop) if margin_pool == "mean"
                       else MarginHead(n_prop=n_prop, ln_affine=margin_ln_affine))
        self.register_buffer("prop_mean", torch.zeros(n_prop))
        self.register_buffer("prop_std", torch.ones(n_prop))

    def norm_prop(self, s):
        return (s - self.prop_mean) / self.prop_std

    def _mask(self, T, device):
        """Frame-causal mask: tokens of frame i attend to all tokens of frames 0..i."""
        f = torch.arange(T, device=device).repeat_interleave(N_TOK)
        return f[None, :] <= f[:, None]

    def forward(self, tok, prop, act):
        """tok (B,T<=hist,N_TOK,384), prop (B,T,n_prop) normalised, act (B,T,n_act): action taken at frame t.
        Returns predictions for frame t+1: tokens (B,T,N_TOK,384), proprio (B,T,n_prop)."""
        B, T = tok.shape[:2]
        assert T <= self.hist
        x = self.inp(tok.float()) + self.pos + self.tpos[:, :T]
        x = x + (self.act(act) + self.prop(prop))[:, :, None]
        x = x.reshape(B, T * N_TOK, -1)
        m = self._mask(T, x.device)
        for b in self.blocks:
            x = b(x, m)
        x = self.norm(x).view(B, T, N_TOK, -1)
        return tok.float() + self.out_tok(x), prop + self.out_prop(x.mean(2))  # residual: predict the change

    @torch.no_grad()
    def step(self, tok_hist, prop_hist, act_hist):
        """One imagined step from a history of up to `hist` frames (B,h,...) whose last action is the one to apply.
        Returns next (tok (B,N_TOK,384), prop (B,n_prop))."""
        h = min(tok_hist.shape[1], self.hist)
        t, p = self.forward(tok_hist[:, -h:], prop_hist[:, -h:], act_hist[:, -h:])
        return t[:, -1], p[:, -1]

    def rollout(self, tok_ctx, prop_ctx, act_ctx, actions, grad=False):
        """Autoregressive imagination. ctx: (B,h,...) real frames with the actions taken at them (act_ctx[:, -1] is
        the first action to imagine, i.e. actions applied after the context); actions (B,H,n_act) are applied after
        that. Returns imagined tokens (B,H+1,N_TOK,384) and proprio (B,H+1,n_prop) for the H+1 frames after ctx."""
        toks, props = [], []
        tk, pp, ac = tok_ctx, prop_ctx, act_ctx
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            for i in range(actions.shape[1] + 1):
                h = min(tk.shape[1], self.hist)
                t, p = self.forward(tk[:, -h:], pp[:, -h:], ac[:, -h:])
                t, p = t[:, -1], p[:, -1]
                toks.append(t); props.append(p)
                if i == actions.shape[1]:
                    break
                tk = torch.cat([tk[:, -(self.hist - 1):], t[:, None].to(tk.dtype)], 1)
                pp = torch.cat([pp[:, -(self.hist - 1):], p[:, None]], 1)
                ac = torch.cat([ac[:, -(self.hist - 1):], actions[:, i:i + 1]], 1)
        return torch.stack(toks, 1), torch.stack(props, 1)

    def margin_value(self, tok, prop):
        return self.margin(tok, prop)


class Block3(nn.Module):
    """DINO-WM predictor block (lucidrains ViT): pre-norm, heads x dim_head attention width independent of d."""

    def __init__(self, d, heads=16, dim_head=64, mlp=2048):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.h, self.dh = heads, dim_head
        self.qkv = nn.Linear(d, 3 * heads * dim_head, bias=False)
        self.proj = nn.Linear(heads * dim_head, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp), nn.GELU(), nn.Linear(mlp, d))

    def forward(self, x, mask):
        B, L, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, -1))
        return x + self.mlp(self.n2(x))


class DinoWM3(DinoWM):
    """Paper-layout DINO-WM (Nakamura et al. 2025, App. 9.2 / Table 6): per patch, [front | wrist] DINOv3 features
    (768), a 10-d action embedding and the 8-d (normalised) proprio state concatenated along the feature axis
    (d = 786); ViT predictor (depth 6, 16 heads, MLP 2048) with learned frame x patch position embeddings and a
    frame-causal mask over a 3-frame history, predicting the next frame's features and proprio directly.
    Same step / rollout / margin interface as DinoWM (the margin is the paper's mean-pooled head)."""

    def __init__(self, n_act=7, n_prop=8, n_tok=256, d_vis=N_CAM * D_DINO, act_emb=10, depth=6, heads=16, mlp=2048,
                 hist=3, margin_std=False, margin_head="mean", act_add=False, prop_res=False):
        """act_emb / act_add are an action-strength test (logs/run_act_strength.sh), not the paper: act_emb is the width
        of the action embedding concatenated to every patch (paper 10; 0 = none); act_add additionally projects the
        action to the full token width d with an MLP and ADDS it to every patch token."""
        nn.Module.__init__(self)
        self.hist, self.n_act, self.n_prop, self.n_tok, self.d_vis = hist, n_act, n_prop, n_tok, d_vis
        d = d_vis + act_emb + n_prop
        self.act_emb = act_emb
        if act_emb > 0:
            self.act_enc = nn.Linear(n_act, act_emb)
        self.act_add = nn.Sequential(nn.Linear(n_act, d), nn.GELU(), nn.Linear(d, d)) if act_add else None
        # prop_res (2026-12-17, not the paper): predict the proprio CHANGE, plus a direct linear action -> change path
        # (zero init), instead of the absolute next proprio through a 10-d action embedding. Learned, no kinematics.
        self.prop_res = prop_res
        if prop_res:
            self.act_prop = nn.Linear(n_act, n_prop)
            nn.init.zeros_(self.act_prop.weight); nn.init.zeros_(self.act_prop.bias)
        self.pos = nn.Parameter(torch.zeros(1, hist, n_tok, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block3(d, heads, 64, mlp) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, d_vis + n_prop)
        self.margin_pool = margin_head
        if margin_head == "mean":
            self.margin = MeanMarginHead(d=d_vis, n_prop=n_prop, per_cam=False, standardize=margin_std)
        elif margin_head == "attn":
            self.margin = MarginHead(d=d_vis, n_prop=n_prop, n_tok=n_tok, heads=8)
        elif margin_head == "patchmin":
            self.margin = PatchMinHead(d=d_vis, n_tok=n_tok, n_prop=n_prop)
        else:
            raise ValueError(margin_head)
        self.register_buffer("prop_mean", torch.zeros(n_prop))
        self.register_buffer("prop_std", torch.ones(n_prop))

    def _mask(self, T, device):
        f = torch.arange(T, device=device).repeat_interleave(self.n_tok)
        return f[None, :] <= f[:, None]

    def forward(self, tok, prop, act):
        """tok (B,T<=hist,256,768), prop (B,T,8) normalised, act (B,T,7): action taken at frame t.
        Returns predictions for frame t+1: tokens (B,T,256,768), proprio (B,T,8)."""
        B, T, N = tok.shape[:3]
        assert T <= self.hist
        parts = [tok.float(), prop.float()[:, :, None].expand(-1, -1, N, -1)]
        if self.act_emb > 0:
            parts.append(self.act_enc(act.float())[:, :, None].expand(-1, -1, N, -1))
        x = torch.cat(parts, -1) + self.pos[:, :T]
        if self.act_add is not None:
            x = x + self.act_add(act.float())[:, :, None]
        x = x.reshape(B, T * N, -1)
        m = self._mask(T, x.device)
        for b in self.blocks:
            x = b(x, m)
        y = self.out(self.norm(x)).view(B, T, N, -1)
        p_out = y[..., self.d_vis:].mean(2)
        if self.prop_res:
            p_out = prop.float() + p_out + self.act_prop(act.float())
        return y[..., :self.d_vis], p_out


def make_encoder(wm, device="cuda"):
    """The frozen image encoder matching a world model."""
    return Dino3Encoder(device, src_size=getattr(wm, "img_src", 128)) if isinstance(wm, DinoWM3) else DinoEncoder(device)


def margin_loss(head, tok, prop, fail, zs_weight=0.1, relu_weight=1.0, gp_weight=10.0, grad_thresh=0.1):
    """Same objective as dreamer_offline._margin_gp_step, on (tokens, proprio) inputs. Safe -> positive."""
    safe, unsafe = ~fail, fail
    if safe.sum() == 0 or unsafe.sum() == 0:
        return None, {}
    zp, zn = head.feature(tok[safe], prop[safe]), head.feature(tok[unsafe], prop[unsafe])
    pos, neg = head.mlp(zp).squeeze(-1), head.mlp(zn).squeeze(-1)
    N = max(len(pos), len(neg))
    ip = torch.randint(0, len(zp), (N,), device=tok.device)
    ineg = torch.randint(0, len(zn), (N,), device=tok.device)
    # WGAN-style gradient penalty on interpolates of the normalised pooled features (as Dreamer's margin_gp does on
    # its latent features)
    a = torch.rand(N, 1, device=tok.device)
    zi = (a * zp[ip].detach() + (1 - a) * zn[ineg].detach()).requires_grad_(True)
    g = torch.autograd.grad(head.mlp(zi).sum(), zi, create_graph=True)[0]
    gp = ((torch.sqrt(g.pow(2).sum(1) + 1e-12) - grad_thresh) ** 2).mean()
    zs = neg.mean() - pos.mean()
    relu = F.relu(neg).mean() + F.relu(-pos).mean()
    loss = zs_weight * zs + relu_weight * relu + gp_weight * gp
    acc = 0.5 * ((pos > 0).float().mean() + (neg <= 0).float().mean())
    return loss, dict(m_loss=loss.item(), m_zs=zs.item(), m_relu=relu.item(), m_gp=gp.item(), m_bacc=acc.item())


# ----------------------------------------------------------------------------------------------------------------------
# HJ / filter interface

HJ_OBS_DIM = 4 * D_DINO + 8 + N_CAM * D_DINO + 2 * 8  # attn head: margin feature (+prop), mean token / camera, prop(t), prop(t-1)
HJ_OBS_DIM_MEAN = N_CAM * D_DINO + 2 * 8               # mean head (paper): mean token / camera (DinoWM3: mean
                                                        # [front | wrist] token, same size), prop(t), prop(t-1)


def hj_obs_dim(wm: DinoWM):
    if isinstance(wm, DinoWM3) and wm.margin_pool == "attn":  # margin feature (q pooled tokens + prop), prop(t-1)
        return wm.margin.q.shape[1] * wm.d_vis + 2 * wm.n_prop
    if isinstance(wm, DinoWM3) and wm.margin_pool == "patchmin":  # std. mean token, per-patch scores, prop(t), prop(t-1)
        return wm.d_vis + wm.n_tok + 2 * wm.n_prop
    return HJ_OBS_DIM_MEAN if wm.margin_pool == "mean" else HJ_OBS_DIM


@torch.no_grad()
def hj_obs_and_margin(wm: DinoWM, tok, prop_n, prop_prev_n):
    """Compact state for the HJ actor / critic from one frame (B,N_TOK,384) and normalised proprio at t and t-1, and
    the margin l of that frame (sharing the pooled feature). attn head: the margin head's normalised pooled feature,
    the mean DINO token of each camera, both proprio vectors. mean head (paper): the average-pooled latent (mean token
    per camera + proprio) and the previous proprio (velocities; the WM itself conditions on a 3-frame history)."""
    f = wm.margin.feature(tok, prop_n)
    if isinstance(wm, DinoWM3) and wm.margin_pool == "patchmin":
        sc = wm.margin.mlp.scores(f)
        l = -wm.margin.mlp.tau * torch.logsumexp(-sc / wm.margin.mlp.tau, 1)
        tm = (tok.float().mean(1) - wm.margin.feat_mean) / wm.margin.feat_std
        return torch.cat([tm, sc, prop_n.float(), prop_prev_n.float()], -1), l
    l = wm.margin.mlp(f).squeeze(-1)
    if isinstance(wm, DinoWM3) and wm.margin_pool == "attn":
        return torch.cat([f, prop_prev_n.float()], -1), l
    if wm.margin_pool == "mean":
        return torch.cat([f, prop_prev_n.float()], -1), l
    cams = tok.float().view(len(tok), N_CAM, -1, D_DINO).mean(2).flatten(1)
    return torch.cat([f, cams, prop_n.float(), prop_prev_n.float()], -1), l


def hj_obs(wm: DinoWM, tok, prop_n, prop_prev_n):
    return hj_obs_and_margin(wm, tok, prop_n, prop_prev_n)[0]


def imagine_env_actions(wm, tok_ctx, prop_ctx, act_ctx, env_acts):
    """Imagine through `wm` with env-rate normalised actions env_acts (B, T, 7), for any frameskip F (wm.frameskip):
    one WM step per F env actions (concatenated). tok_ctx / prop_ctx: (B, hist, ...) context frames F env steps apart;
    act_ctx: (B, hist-1, 7F) the (concatenated) actions between them. Yields (env step reached, tok, prop, prev prop)
    after each WM step; prev prop is the frame F env steps earlier."""
    F = getattr(wm, "frameskip", 1); H = wm.hist
    tok, prop, act = tok_ctx, prop_ctx, act_ctx
    for j in range(env_acts.shape[1] // F):
        a = env_acts[:, j * F:(j + 1) * F].reshape(len(env_acts), 1, 7 * F)
        acts = torch.cat([act, a], 1)[:, -H:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t_, p_ = wm.step(tok[:, -H:], prop[:, -H:], acts)
        tok = torch.cat([tok, t_[:, None].to(tok.dtype)], 1)[:, -H:]
        prop = torch.cat([prop, p_[:, None].float()], 1)[:, -H:]; act = acts[:, -(H - 1):]
        yield (j + 1) * F, tok[:, -1], prop[:, -1], prop[:, -2]


@torch.no_grad()
def h5_context(wm, enc, g, p, norm, device="cuda"):
    """WM context at frame p of an HDF5 trajectory group g for any frameskip F: frames p-(hist-1)F .. p (F apart;
    frames before 0 = frame 0 with zero actions, as at an episode start), the concatenated normalised actions between
    them, and the previous-proprio frame p-F used by hj_obs. Returns tok (1,hist,..), prop (1,hist,8), act (1,hist-1,7F),
    env-rate normalised actions from p on (1,T-p,7)."""
    import numpy as np
    F, H = getattr(wm, "frameskip", 1), wm.hist
    fk, wk = enc.h5_keys
    idx = [max(p - F * (H - 1 - i), 0) for i in range(H)]
    u, inv = np.unique(idx, return_inverse=True)  # h5py needs strictly increasing indices (frame 0 may repeat)
    tok = enc(g[fk][u][inv], g[wk][u][inv])[None]
    prop = wm.norm_prop(torch.as_tensor(g["states"][u][inv].astype(np.float32), device=device))[None]
    A = norm.normalize(g["actions"][:]).astype(np.float32)
    z = norm.normalize(np.zeros(7, np.float32)).astype(np.float32)
    acts = []
    for i in range(H - 1):
        t0 = p - F * (H - 1 - i)
        acts.append(np.concatenate([A[t] if t >= 0 else z for t in range(t0, t0 + F)]))
    act = torch.as_tensor(np.stack(acts), device=device)[None]
    return tok, prop, act, torch.as_tensor(A[p:], device=device)[None]


def load_dino_wm(run_dir, device="cuda"):
    """DinoWM from a dino_wm_train.py run directory, plus its margin scale (median |l| over real training frames,
    written by wm_ddpg.py: HJ rewards are tanh(l / scale), so they are not saturated at +-1 like tanh(l))."""
    import json, pathlib
    run_dir = pathlib.Path(run_dir)
    ck = torch.load(run_dir / "dino_wm.pt", map_location=device, weights_only=False)
    if ck["args"].get("arch") == "dino3":
        wm = DinoWM3(depth=int(ck["args"].get("depth", 6)), margin_std=bool(ck["args"].get("margin_std", False)),
                     margin_head=ck["args"].get("margin_head", "mean"),
                     act_emb=int(ck["args"].get("act_emb", 10)), act_add=bool(ck["args"].get("act_add", False)),
                     prop_res=bool(ck["args"].get("prop_res", False)),
                     n_act=7 * int(ck["args"].get("frameskip", 1))).to(device)
        wm.img_src = int(ck["args"].get("img_src", 128))  # stored frame resolution the encoder reads
        wm.frameskip = int(ck["args"].get("frameskip", 1))  # env steps per WM step; action = F env actions concatenated
        wm.load_state_dict(ck["model"]); wm.eval()
        p = run_dir / "margin_scale.json"
        return wm, (json.load(open(p))["scale"] if p.exists() else None)
    wm = DinoWM(depth=int(ck["args"].get("depth", 6)),
                margin_ln_affine=bool(ck["args"].get("margin_ln_affine", True)),  # run1: affine
                margin_pool=ck["args"].get("margin_pool", "attn")).to(device)
    wm.load_state_dict(ck["model"]); wm.eval()
    p = run_dir / "margin_scale.json"
    scale = json.load(open(p))["scale"] if p.exists() else None
    return wm, scale
