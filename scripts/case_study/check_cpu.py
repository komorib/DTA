"""CPU checks of real loaders/checkpoints and attention reconstruction."""
import argparse
import importlib.util
import sys

from common import *


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=('full', '1d', '3d'), required=True)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(8)
    spec = importlib.util.spec_from_file_location('extract', Path(__file__).with_name('01_extract_backbone_interp.py'))
    extract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extract)
    model, data, loader, mean, std = extract.full_setup() if args.model=='full' else extract.ablation_setup(args.model)
    try:
        original = next(iter(loader))
        if args.model=='full':
            batch = dict(original)
            batch.pop('labels')
            require(len(batch['keys'])==6 and batch['fullchain_mask'].any(1).all(), 'invalid full batch')
        else:
            batch, _, keys = original
            require(len(keys)==6, 'invalid ablation batch')
        require('labels' not in batch and 'label' not in batch, 'label entered model batch')
        print(json.dumps({'model': args.model, 'checkpoint_load': 'strict_pass', 'real_batch': 'pass',
              'label_mean': mean, 'label_std': std,
              'tensor_shapes': {k: list(v.shape) for k, v in batch.items() if torch.is_tensor(v)}}, indent=2))
    finally:
        if getattr(loader, '_iterator', None) is not None:
            loader._iterator._shutdown_workers()
        data.close()
    if args.model!='full':
        return
    from hooks import AttentionCapture
    from dta.msa_pocket_expert_v9.model import GeometryAttentionBlock
    from torch import nn
    class Fixture(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(GeometryAttentionBlock(32, 8, .2) for _ in range(4))
            self.fullchain_attention = nn.MultiheadAttention(32, 8, batch_first=True)
    torch.manual_seed(20261001)
    fixture = Fixture().eval()
    states = torch.randn(2, 9, 32)
    memory = torch.randn(2, 11, 32)
    mask = torch.ones(2, 9, dtype=torch.bool)
    memory_mask = torch.ones(2, 11, dtype=torch.bool)
    memory_mask[0, 5:10] = False
    bias = torch.randn(2, 8, 9, 9)
    with torch.inference_mode():
        plain = fixture.blocks[0](states, bias, mask)
        capture = AttentionCapture(fixture, 'blocks', cross=True)
        capture.clear()
        capture.memory_mask = memory_mask
        hooked = fixture.blocks[0](states, bias, mask)
        require(torch.equal(plain, hooked), 'geometry hooks changed prediction')
        # dropout receives the executed block attention as input.
        recorded = []
        def save_attention(module, arguments):
            if arguments[0].ndim==4:
                recorded.append(arguments[0].clone())
        handle = fixture.blocks[0].dropout.register_forward_pre_hook(save_attention)
        fixture.blocks[0](states, bias, mask)
        handle.remove()
        require(torch.equal(capture.geometry[0], recorded[0]), 'geometry reconstruction differs')
        _, expected = fixture.fullchain_attention(states, memory, memory,
                key_padding_mask=~memory_mask, need_weights=True, average_attn_weights=False)
        require(torch.allclose(capture.cross[0], expected, atol=1e-6, rtol=1e-5), 'cross reconstruction differs')
        require(torch.allclose(capture.cross[1].sum(-1), torch.ones(2, 8, 9), atol=1e-6), 'value-weighted mass lost')
        require(torch.count_nonzero(capture.cross[0][0, :, :, 5:10])==0, 'padding has attention mass')
        capture.close()
    print('attention reconstruction, padding, normalization and unchanged-forward checks: PASS')


if __name__=='__main__':
    main()
