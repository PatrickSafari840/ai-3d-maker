# Stand-in for flash_attn.modules.mha.MHA with the same weight names (Wqkv, or Wq + Wkv for cross-attention, and out_proj),
# so UniRig's trained weights load unchanged.
import torch
import torch.nn as nn
import torch.nn.functional as F


class MHA(nn.Module):
    def __init__(self, embed_dim, num_heads, num_heads_kv=None, cross_attn=False, qkv_proj_bias=True, out_proj_bias=True,
                 dropout=0.0, softmax_scale=None, causal=False, device=None, dtype=None, **kwargs):
        super().__init__()
        kw = dict(device=device, dtype=dtype)
        self.embed_dim, self.num_heads, self.cross_attn, self.causal = embed_dim, num_heads, cross_attn, causal
        self.num_heads_kv = num_heads_kv or num_heads
        self.head_dim = embed_dim // num_heads
        self.softmax_scale, self.dropout = softmax_scale, dropout
        kv_dim = 2 * self.head_dim * self.num_heads_kv
        if cross_attn:
            self.Wq = nn.Linear(embed_dim, embed_dim, bias=qkv_proj_bias, **kw)
            self.Wkv = nn.Linear(embed_dim, kv_dim, bias=qkv_proj_bias, **kw)
        else:
            self.Wqkv = nn.Linear(embed_dim, embed_dim + kv_dim, bias=qkv_proj_bias, **kw)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=out_proj_bias, **kw)

    def forward(self, x, x_kv=None, key_padding_mask=None, **kwargs):
        b, s, _ = x.shape
        h, hk, d = self.num_heads, self.num_heads_kv, self.head_dim
        if self.cross_attn:
            src = x if x_kv is None else x_kv
            q = self.Wq(x).view(b, s, h, d)
            kv = self.Wkv(src).view(b, src.shape[1], 2, hk, d)
        else:
            qkv = self.Wqkv(x)
            q = qkv[..., :h * d].view(b, s, h, d)
            kv = qkv[..., h * d:].view(b, s, 2, hk, d)
        k, v = kv.unbind(2)
        if hk != h:
            k = k.repeat_interleave(h // hk, dim=2)
            v = v.repeat_interleave(h // hk, dim=2)
        mask = None
        if key_padding_mask is not None:
            mask = key_padding_mask[:, None, None, :].bool()
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.0,
                                           is_causal=self.causal and mask is None, scale=self.softmax_scale)
        return self.out_proj(o.transpose(1, 2).reshape(b, s, h * d))
