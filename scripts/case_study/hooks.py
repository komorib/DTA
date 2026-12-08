"""Read-only reconstruction of attention; the original forward runs unchanged."""
import math
import torch
from torch.nn import functional as F


class AttentionCapture:
    def __init__(self, model, geometry_name, cross=False):
        self.handles = []
        self.geometry = []
        self.cross = None
        self.blocks = getattr(model, geometry_name)
        if len(self.blocks) != 4:
            raise ValueError('expected four geometry layers')
        for i, block in enumerate(self.blocks):
            self.handles.append(block.register_forward_pre_hook(self.geometry_hook(i)))
        if cross:
            self.handles.append(model.fullchain_attention.register_forward_pre_hook(self.cross_hook))

    def clear(self):
        self.geometry = [None]*len(self.blocks)
        self.cross = None

    def close(self):
        for h in self.handles:
            h.remove()

    def geometry_hook(self, i):
        def capture(module, arguments):
            states, bias, mask = arguments
            b, n, _ = states.shape
            qkv = module.qkv(module.norm1(states)).reshape(b, n, 3, module.heads, module.head_width)
            q, k, _ = qkv.unbind(2)
            scores = torch.matmul(q.transpose(1, 2), k.transpose(1, 2).transpose(-1, -2))/math.sqrt(module.head_width)
            scores = scores + bias*module.pair_scale[None, :, None, None]
            scores = scores.masked_fill(~mask[:, None, None, :], -1e4)
            # Exact pre-dropout expression in the fixed block; dropout is disabled.
            self.geometry[i] = torch.softmax(scores.float(), -1).detach().cpu()
        return capture

    def cross_hook(self, module, arguments):
        query, key, value = arguments
        b, nq, width = query.shape
        nk, h = key.shape[1], module.num_heads
        wq, wk, wv = module.in_proj_weight.chunk(3)
        bq, bk, bv = module.in_proj_bias.chunk(3)
        q = F.linear(query, wq, bq).reshape(b, nq, h, width//h).transpose(1, 2)
        k = F.linear(key, wk, bk).reshape(b, nk, h, width//h).transpose(1, 2)
        v = F.linear(value, wv, bv).reshape(b, nk, h, width//h).transpose(1, 2)
        # Masks are supplied by the caller, without touching MHA kwargs/output.
        # SDPA uses float intermediates for low precision inputs. Disable
        # autocast here to avoid an extra BF16 rounding of the score matrix.
        with torch.autocast(device_type=query.device.type, enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-1, -2))/math.sqrt(width//h)
        scores = scores.masked_fill(~self.memory_mask[:, None, None, :], float('-inf'))
        alpha = scores.float().softmax(-1)
        weighted = alpha*v.float().norm(dim=-1)[:, :, None, :]
        weighted = weighted/weighted.sum(-1, keepdim=True).clamp_min(1e-30)
        self.cross = (alpha.detach().cpu(), weighted.detach().cpu())
