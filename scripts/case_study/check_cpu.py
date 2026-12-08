"""CPU checks of real loaders/checkpoints and attention reconstruction."""
import argparse
import importlib.util
import inspect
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
    model.eval()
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
        if args.model != '1d':
            from hooks import AttentionCapture
            blocks = model.blocks if args.model=='full' else model.geometry_trunk
            require(len(blocks)==4, 'unexpected real geometry layer count')
            state_before = {k: v.detach().clone() for k,v in model.state_dict().items()}
            direct_records = []
            with torch.inference_mode():
                for dtype in (torch.float32,):
                    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=dtype==torch.bfloat16):
                        plain = model(batch).prediction.detach().clone()
                    capture = AttentionCapture(model, 'blocks' if args.model=='full' else 'geometry_trunk', cross=args.model=='full')
                    if args.model=='full':
                        capture.memory_mask = torch.cat((batch['fullchain_mask'],torch.ones((6,1),dtype=torch.bool)),1)
                    recorded = [None]*4
                    geometry_inputs = [None]*4
                    handles = []
                    def save_attention(index):
                        def hook(module, arguments):
                            if arguments[0].ndim==4:
                                recorded[index] = arguments[0].detach().float().clone()
                        return hook
                    def save_inputs(index):
                        def hook(module, arguments):
                            geometry_inputs[index] = tuple(v.detach().clone() for v in arguments)
                        return hook
                    for i, block in enumerate(blocks):
                        attention = getattr(block,'attention',block)
                        handles.append(attention.dropout.register_forward_pre_hook(save_attention(i)))
                        handles.append(block.register_forward_pre_hook(save_inputs(i)))
                    try:
                        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=dtype==torch.bfloat16):
                            hooked = model(batch).prediction.detach().clone()
                        require(torch.equal(plain,hooked), 'real-model hooks changed final prediction')
                        require(all(a is not None and torch.equal(a,b) for a,b in zip(capture.geometry,recorded)), 'real geometry weights differ from executed attention')
                        for i, attention in enumerate(capture.geometry):
                            mask = torch.cat((torch.ones((6,1),dtype=torch.bool),batch['pocket_mask'],batch['ligand_mask']),1)
                            require(torch.count_nonzero(attention.masked_select(~mask[:,None,None,:]))==0, 'padded geometry keys received attention')
                        # Exercise the exact downstream slicing code, too.
                        interface = extract.geometry_arrays(capture,batch,0)
                        require(interface.shape==(4,int(batch['pocket_mask'][0].sum()),int(batch['ligand_mask'][0].sum())), 'interface slicing shape mismatch')
                        if args.model=='full':
                            curves = extract.cross_arrays(capture,batch,0)
                            require(curves['cm_raw'].shape==(3,int(batch['fullchain_mask'][0].sum())+1), 'cross-modal slicing shape mismatch')
                        direct_records.append({'dtype': str(dtype), 'prediction_bitwise_equal':True,
                            'four_executed_attention_tensors_equal':True,'padding_and_slicing':'passed'})
                    finally:
                        capture.close()
                        for handle in handles:
                            handle.remove()
                # This installed PyTorch's CPU MHA/encoder fastpaths reject
                # mixed BF16/FP32 masks/states in the unmodified full models.
                # Check the actual four geometry blocks in CPU BF16 using the
                # real layer inputs above. Whole-model BF16 prediction equality
                # remains checked by the original GPU extraction path.
                geometry_records = []
                for i, (block, inputs) in enumerate(zip(blocks,geometry_inputs)):
                    require(inputs is not None,'missing real geometry inputs')
                    with torch.autocast('cpu',dtype=torch.bfloat16):
                        plain_block = block(*inputs).detach().clone()
                    capture = AttentionCapture(model,'blocks' if args.model=='full' else 'geometry_trunk')
                    recorded = [None]*4
                    attention = getattr(block,'attention',block)
                    handle = attention.dropout.register_forward_pre_hook(save_attention(i))
                    try:
                        with torch.autocast('cpu',dtype=torch.bfloat16):
                            hooked_block = block(*inputs).detach().clone()
                        require(torch.equal(plain_block,hooked_block),'BF16 geometry hook changed block output')
                        require(recorded[i] is not None and torch.equal(capture.geometry[i],recorded[i]),'BF16 executed attention differs')
                        require(torch.count_nonzero(capture.geometry[i].masked_select(~inputs[2][:,None,None,:]))==0,'BF16 padded keys received attention')
                        geometry_records.append({'layer':i+1,'dtype':'torch.bfloat16',
                          'block_output_bitwise_equal':True,'executed_attention_equal':True})
                    finally:
                        capture.close()
                        handle.remove()
            require(all(torch.equal(v,state_before[k]) for k,v in model.state_dict().items()), 'real model state changed')
            print(json.dumps({'model':args.model,'real_forward_checks':direct_records,'geometry_block_checks':geometry_records,
                'geometry_class':type(blocks[0]).__module__+'.'+type(blocks[0]).__name__,
                'geometry_source':inspect.getsourcefile(type(blocks[0]))},indent=2),flush=True)
        print(json.dumps({'model': args.model, 'checkpoint_load': 'strict_pass', 'real_batch': 'pass',
              'label_mean': mean, 'label_std': std,
              'tensor_shapes': {k: list(v.shape) for k, v in batch.items() if torch.is_tensor(v)}}, indent=2))
    finally:
        if getattr(loader, '_iterator', None) is not None:
            loader._iterator._shutdown_workers()
        data.close()
    proof = {'status':'passed','model':args.model,
             'checkpoint_and_real_six_sample_batch':'passed',
             'hooks_sha256':sha(Path(__file__).with_name('hooks.py'))}
    if args.model!='1d':
        proof.update(real_forward_checks=direct_records,
                     geometry_block_checks=geometry_records,
                     whole_model_cpu_bf16='unsupported by installed CPU MHA/encoder dtype handling; whole-model GPU BF16 equality check remains enabled',
                     geometry_class=type(blocks[0]).__module__+'.'+type(blocks[0]).__name__,
                     geometry_source=inspect.getsourcefile(type(blocks[0])),
                     model_state_unchanged=True)
    if args.model!='full':
        write(OUT/('cpu_hook_check_'+args.model+'.json'),proof)
        return
    from hooks import AttentionCapture
    # Build the small fixture with the actual Full model's block class, so an
    # unrelated implementation with the same class name cannot mask a bug.
    GeometryAttentionBlock = type(model.blocks[0])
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
        attention_module = getattr(fixture.blocks[0],'attention',fixture.blocks[0])
        handle = attention_module.dropout.register_forward_pre_hook(save_attention)
        capture.clear()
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
    proof['cross_modal_reconstruction_fixture']='passed'
    write(OUT/'cpu_hook_check_full.json',proof)


if __name__=='__main__':
    main()
