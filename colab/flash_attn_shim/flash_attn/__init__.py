# A small stand-in for the flash-attn package, for GPUs it does not support (the free Colab T4).
# UniRig only uses two pieces of it: flash_attn_varlen_qkvpacked_func (point encoder) and modules.mha.MHA (skin model).
# Both are done here with PyTorch's own scaled_dot_product_attention: same maths, a bit slower, works on any GPU.
import torch
import torch.nn.functional as F

__version__ = '2.0.0-shim'


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen=None, dropout_p=0.0, softmax_scale=None,
                                     causal=False, **kwargs):
    # qkv: (total, 3, heads, head_dim); cu_seqlens: (n + 1,) start of each sequence
    total, _, h, d = qkv.shape
    lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    out = torch.empty(total, h, d, dtype=qkv.dtype, device=qkv.device)
    if len(set(lens)) == 1 and lens[0] * len(lens) == total:
        # all sequences the same length (UniRig's point patches): one batched call
        k_len = lens[0]
        x = qkv.reshape(-1, k_len, 3, h, d).permute(2, 0, 3, 1, 4)   # (3, n, h, L, d)
        o = F.scaled_dot_product_attention(x[0], x[1], x[2], dropout_p=dropout_p, is_causal=causal, scale=softmax_scale)
        return o.permute(0, 2, 1, 3).reshape(total, h, d)
    starts = cu_seqlens.tolist()
    for a, b in zip(starts[:-1], starts[1:]):
        x = qkv[a:b].permute(1, 2, 0, 3)                                # (3, h, L, d)
        o = F.scaled_dot_product_attention(x[0], x[1], x[2], dropout_p=dropout_p, is_causal=causal, scale=softmax_scale)
        out[a:b] = o.permute(1, 0, 2)
    return out
