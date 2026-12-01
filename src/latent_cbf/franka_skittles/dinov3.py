"""
Minimal pure-PyTorch DINOv3 ViT (inference only), loading the Hugging Face checkpoint
(e.g. facebook/dinov3-vits16plus-pretrain-lvd1689m: model.safetensors + config.json) without `transformers`
(its huggingface_hub>=0.34 requirement conflicts with our pinned diffusers 0.25).

Mirrors transformers' DINOv3ViTModel in eval mode: conv patch embedding, [CLS] + register tokens (no absolute
position embedding), 2D rotary position embedding on the patch tokens only (patch-centre coordinates in [-1, 1],
inv_freq = 1 / theta ** arange(0, 1, 4 / head_dim)), pre-norm blocks with LayerScale and a gated SiLU MLP, final
LayerNorm. Checked against transformers' implementation by logs/check_dinov3.py.
"""
import json
import math
import pathlib

import torch
import torch.nn as nn
import torch.nn.functional as F

DINOV3_REPO = "facebook/dinov3-vits16plus-pretrain-lvd1689m"


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class _Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, self.h = c["hidden_size"], c["num_attention_heads"]
        eps = c["layer_norm_eps"]
        self.norm1, self.norm2 = nn.LayerNorm(d, eps=eps), nn.LayerNorm(d, eps=eps)
        self.q_proj = nn.Linear(d, d, bias=c["query_bias"])
        self.k_proj = nn.Linear(d, d, bias=c["key_bias"])
        self.v_proj = nn.Linear(d, d, bias=c["value_bias"])
        self.o_proj = nn.Linear(d, d, bias=c["proj_bias"])
        self.ls1 = nn.Parameter(torch.ones(d)); self.ls2 = nn.Parameter(torch.ones(d))
        assert c["use_gated_mlp"] and c["hidden_act"] == "silu"
        i = c["intermediate_size"]
        self.gate_proj = nn.Linear(d, i, bias=c["mlp_bias"])
        self.up_proj = nn.Linear(d, i, bias=c["mlp_bias"])
        self.down_proj = nn.Linear(i, d, bias=c["mlp_bias"])

    def forward(self, x, cos, sin):
        B, L, D = x.shape
        y = self.norm1(x)
        q, k, v = (p(y).view(B, L, self.h, D // self.h).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        n = cos.shape[0]  # rotary embedding on the patch tokens only (prefix: CLS + registers)
        q = torch.cat([q[:, :, :L - n], q[:, :, L - n:] * cos + _rotate_half(q[:, :, L - n:]) * sin], 2)
        k = torch.cat([k[:, :, :L - n], k[:, :, L - n:] * cos + _rotate_half(k[:, :, L - n:]) * sin], 2)
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.ls1 * self.o_proj(a.transpose(1, 2).reshape(B, L, D))
        y = self.norm2(x)
        return x + self.ls2 * self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))


class DINOv3ViT(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        c = self.config = config
        d, self.patch = c["hidden_size"], c["patch_size"]
        self.n_reg = c["num_register_tokens"]
        self.patch_embed = nn.Conv2d(c["num_channels"], d, self.patch, self.patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.register_tokens = nn.Parameter(torch.zeros(1, self.n_reg, d))
        self.blocks = nn.ModuleList([_Block(c) for _ in range(c["num_hidden_layers"])])
        self.norm = nn.LayerNorm(d, eps=c["layer_norm_eps"])
        hd = d // c["num_attention_heads"]
        self.register_buffer("inv_freq", 1 / c["rope_theta"] ** torch.arange(0, 1, 4 / hd, dtype=torch.float32),
                             persistent=False)

    def _rope(self, h, w, device):
        ch = (torch.arange(0.5, h, device=device) / h)
        cw = (torch.arange(0.5, w, device=device) / w)
        coords = torch.stack(torch.meshgrid(ch, cw, indexing="ij"), -1).flatten(0, 1) * 2 - 1  # (hw, 2) in [-1, 1]
        ang = (2 * math.pi * coords[:, :, None] * self.inv_freq[None, None]).flatten(1, 2).tile(2)  # (hw, head_dim)
        return ang.cos(), ang.sin()

    def forward(self, x):
        """x: (B, 3, H, W) ImageNet-normalised. Returns the final-LayerNorm'd tokens (B, 1 + n_reg + hw, D)."""
        B, _, H, W = x.shape
        p = self.patch_embed(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls_token.expand(B, -1, -1), self.register_tokens.expand(B, -1, -1), p], 1)
        cos, sin = self._rope(H // self.patch, W // self.patch, x.device)
        cos, sin = cos.to(t.dtype), sin.to(t.dtype)
        for b in self.blocks:
            t = b(t, cos, sin)
        return self.norm(t)

    def patch_tokens(self, x):
        return self.forward(x)[:, 1 + self.n_reg:]

    @classmethod
    def from_pretrained(cls, repo_or_dir: str = DINOV3_REPO):
        from safetensors.torch import load_file
        d = pathlib.Path(repo_or_dir)
        if not d.is_dir():
            from huggingface_hub import snapshot_download
            d = pathlib.Path(snapshot_download(repo_or_dir))
        m = cls(json.load(open(d / "config.json")))
        sd = load_file(d / "model.safetensors")
        new = {"cls_token": sd.pop("embeddings.cls_token"), "register_tokens": sd.pop("embeddings.register_tokens"),
               "patch_embed.weight": sd.pop("embeddings.patch_embeddings.weight"),
               "patch_embed.bias": sd.pop("embeddings.patch_embeddings.bias"),
               "norm.weight": sd.pop("norm.weight"), "norm.bias": sd.pop("norm.bias")}
        sd.pop("embeddings.mask_token")  # only used for masked training
        for k in list(sd):
            parts = k.split(".")  # layer.{i}.(attention.x_proj | mlp.x_proj | norm1/2 | layer_scale1/2.lambda1).{w,b}
            i, rest = parts[1], parts[2:]
            if rest[0] in ("attention", "mlp"):
                rest = rest[1:]
            elif rest[0].startswith("layer_scale"):
                rest = ["ls" + rest[0][-1]]
            new[f"blocks.{i}." + ".".join(rest)] = sd.pop(k)
        assert not sd, sd.keys()
        m.load_state_dict(new, strict=True)
        return m.eval()
