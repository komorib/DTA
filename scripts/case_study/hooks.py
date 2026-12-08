"""Capture executed geometry weights and reconstruct cross-modal attention."""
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
        # Full wraps AttentionUpdate in block.attention; 3D-only keeps the
        # attention operators directly on its block. Read the tensor actually
        # passed to attention dropout in either implementation.
        targets = []
        for block in self.blocks:
            attention = getattr(block, 'attention', block)
            dropout = getattr(attention, 'dropout', None)
            heads = getattr(attention, 'heads', None)
            if (not isinstance(dropout, torch.nn.Dropout) or heads != 8
                    or block.training or dropout.training):
                raise ValueError('unsupported or non-eval geometry attention: %s' % type(block))
            targets.append(dropout)
        for i, dropout in enumerate(targets):
            self.handles.append(dropout.register_forward_pre_hook(self.geometry_hook(i)))
        if cross:
            self.handles.append(model.fullchain_attention.register_forward_pre_hook(self.cross_hook))
        self.clear()

    def clear(self):
        self.geometry = [None]*len(self.blocks)
        self.cross = None

    def close(self):
        for h in self.handles:
            h.remove()

    def geometry_hook(self, i):
        def capture(module, arguments):
            attention = arguments[0]
            # The same dropout is also used on 3-D state updates. Only its
            # [batch, heads, query, key] input is an attention distribution.
            if attention.ndim == 4:
                if attention.shape[1] != 8 or attention.shape[2] != attention.shape[3]:
                    raise ValueError('unexpected geometry attention shape')
                if self.geometry[i] is not None:
                    raise ValueError('geometry layer attention executed more than once; call clear() before another forward')
                self.geometry[i] = attention.detach().float().cpu()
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
