"""Pure GPU-7 inference. Original batch composition and forward are preserved.

Run three separate processes (full, 1d, 3d) to keep each frozen source's
import namespace intact. No mechanistic statistics run before all gates pass.
"""
import argparse
import os
import sys
import time

from common import *


def full_setup():
    sys.path.insert(0, str(SNAPSHOT))
    from dta.lp_pdbbind_fullchain_molformer_early_kv_v1.model import FullChainMoLFormerEarlyKVV1
    from dta.lp_pdbbind_fullchain_molformer_branch_v1.model import MoLFormerBranchConfig
    from dta.lp_pdbbind_fullchain_molformer_branch_v1.dataset import MoLFormerCollator
    from dta.lp_pdbbind_fullchain_molformer_branch_v1.training import validate_checkpoint
    from dta.lp_pdbbind_fullchain_molformer_branch_v1.common import identity
    from dta.lp_pdbbind_fullchain_molformer_early_kv_v1 import VERSION
    from dta.lp_pdbbind_original_molformer_test_v1.dataset import OriginalTestDataset
    from dta.lp_pdbbind_random_molformer_v1.molecules import RandomMoleculeCache
    from dta.lp_pdbbind_fullchain_esm_msa_cross_v1.run_training import _loader
    import torch
    payload = torch.load(str(TRAIN / 'aligned_msa/best.pt'), map_location='cpu')
    summary, plan = read(TRAIN/'summary.json'), read(TRAIN/'plan.json')
    validate_checkpoint(payload, dict(plan, identity=identity(TRAIN/'plan.json'),
                        molecule_cache_signature=summary['molecule_cache_signature']), version=VERSION)
    require(payload['selected_variant'] == 'ema', 'Full checkpoint must be selected EMA')
    model = FullChainMoLFormerEarlyKVV1(**payload['model_kwargs'])
    model.load_state_dict(payload['model_state'], strict=True)
    data = OriginalTestDataset(ROOT, MANIFEST, RandomMoleculeCache(MOLECULES))
    loader, _ = _loader(data, MoLFormerBranchConfig(**payload['config']), False, collator_type=MoLFormerCollator)
    return model, data, loader, float(payload['label_mean']), float(payload['label_std'])


def ablation_setup(name):
    sys.path.insert(0, str(ROOT))
    import torch
    from torch.utils.data import DataLoader
    from functools import partial
    from dta.lp_pdbbind_modality_ablation_lp_v1.run import _build_model, EVAL_BATCH_SIZE
    from dta.lp_pdbbind_modality_ablation_lp_v1.dataset import OfficialLPDataset, collate_ablation
    arm = name+'_only'
    payload = torch.load(str(ABLATION/arm/'best.pt'), map_location='cpu')
    require(payload['readiness_sha256'] == sha(READINESS), 'ablation readiness changed')
    model = _build_model(arm)
    model.load_state_dict(payload['model_state'], strict=True)
    data = OfficialLPDataset('test', arm)
    loader = DataLoader(data, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=4,
                        pin_memory=True, persistent_workers=True,
                        collate_fn=partial(collate_ablation, arm=arm))
    cfg = read(READINESS)['training_config']
    return model, data, loader, float(cfg['label_mean_from_train_only']), float(cfg['label_std_from_train_only'])


def move(batch, device):
    import torch
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def cross_arrays(capture, batch, row):
    pm = batch['pocket_mask'][row].cpu().numpy().astype(bool)
    lm = batch['ligand_mask'][row].cpu().numpy().astype(bool)
    fm = batch['fullchain_mask'][row].cpu().numpy().astype(bool)
    length = int(fm.sum())
    padded_p = len(pm)
    # t_mol is appended after the padded full-chain length, not after sample L.
    memory = np.r_[np.flatnonzero(fm), len(fm)]
    groups = [np.array([0]), 1+np.flatnonzero(pm), 1+padded_p+np.flatnonzero(lm)]
    result = {}
    pocket = ~batch['fullchain_nonpocket_mask'][row, :length].cpu().numpy().astype(bool)
    require(pocket.any(), 'empty pocket mapping')
    result['memory_in_pocket'] = pocket
    for kind, tensor in zip(('raw', 'value_weighted'), capture.cross):
        a = tensor[row].numpy()[:, :, memory]
        curves = np.stack([a[:, g, :].mean((0, 1)) for g in groups])
        require(np.allclose(curves.sum(-1), 1., atol=1e-5), 'cross-modal attention mass lost')
        result['cm_'+kind] = curves.astype(np.float32)
    return result


def geometry_arrays(capture, batch, row):
    pm = batch['pocket_mask'][row].cpu().numpy().astype(bool)
    lm = batch['ligand_mask'][row].cpu().numpy().astype(bool)
    pi, li = 1+np.flatnonzero(pm), 1+len(pm)+np.flatnonzero(lm)
    scores = []
    for a in capture.geometry:
        require(a is not None, 'missing geometry hook')
        a = a[row].mean(0).numpy()
        scores.append(.5*(a[np.ix_(pi, li)]+a[np.ix_(li, pi)].T))
    return np.asarray(scores, np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=('full', '1d', '3d'))
    args = parser.parse_args()
    name = args.model
    audit = read(OUT/'environment_audit.json')
    require(audit['count_common'] == 4291, 'CPU audit did not pass')
    for p, digest in audit['input_sha256'].items():
        require(sha(p) == digest, 'audited input changed: '+p)
    require(sha(audit['models'][name]['checkpoint']) == audit['models'][name]['sha256'], 'checkpoint changed')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '7', 'only GPU 7 may be visible')
    import torch
    from hooks import AttentionCapture
    require(torch.cuda.is_available() and torch.cuda.device_count()==1, 'GPU 7 is unavailable')
    # CPU arithmetic threads are explicit to avoid excessive small-op overhead.
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    target = OUT/'inference'/name
    require(not (target/'complete.json').exists(), 'model inference already complete: '+name)
    target.mkdir(parents=True, exist_ok=True)
    model, data, loader, mean, std = full_setup() if name=='full' else ablation_setup(name)
    device = torch.device('cuda:0')
    model.to(device).eval()
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    common = set(pd.read_parquet(OUT/'archived_predictions.parquet').pdb_id)
    reference = load_npz(PATHS[name])
    predicted, keys, max_difference = [], [], 0.
    started = time.monotonic()
    scales = None
    if name != '1d':
        blocks = model.blocks if name=='full' else model.geometry_trunk
        scales = [b.pair_scale.detach().cpu().tolist() for b in blocks]
    try:
        with torch.inference_mode():
            for i, original in enumerate(loader):
                if name=='full':
                    batch = dict(original)
                    batch.pop('labels')
                    batch_keys = list(original['keys'])
                else:
                    batch, _labels, batch_keys = original
                    batch_keys = list(batch_keys)
                batch = move(batch, device)
                # Reference forward is untouched. This also checks reconstruction
                # side computations cannot perturb the executed model output.
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    plain = model(batch).prediction.float().detach()
                if name != '1d':
                    capture = AttentionCapture(model, 'blocks' if name=='full' else 'geometry_trunk', cross=name=='full')
                    capture.clear()
                    if name=='full':
                        capture.memory_mask = torch.cat((batch['fullchain_mask'], torch.ones((len(batch_keys), 1), dtype=torch.bool, device=device)), 1)
                    try:
                        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                            hooked = model(batch).prediction.float().detach()
                        require(torch.equal(plain, hooked), 'hooks changed final predictions')
                        for row, key in enumerate(batch_keys):
                            pid = pdb(key)
                            if pid not in common:
                                continue
                            arrays = {'interface_attention': geometry_arrays(capture, batch, row)}
                            if name=='full':
                                arrays.update(cross_arrays(capture, batch, row))
                            # Temporary per-complex arrays; Phase 2/3 reduce these
                            # to the analysis cohort plus selected candidates.
                            np.savez_compressed(target/(pid+'.npz'), **arrays)
                    finally:
                        capture.close()
                values = plain.cpu().numpy().astype(float)*std+mean
                for key, value in zip(batch_keys, values):
                    max_difference = max(max_difference, abs(value-float(reference.loc[pdb(key), 'prediction'])))
                predicted.extend(values.tolist())
                keys.extend(batch_keys)
                if i%25==0:
                    print(json.dumps({'model': name, 'completed': len(keys), 'total': len(data)}), flush=True)
        require(tuple(keys)==tuple(data.keys), 'test order changed')
        require(max_difference <= 1e-5, 'fresh predictions differ from frozen archive: '+str(max_difference))
        require(all(torch.equal(v.cpu(), before[k]) for k, v in model.state_dict().items()), 'model state changed')
        labels = np.asarray(data.labels, float)
        selected = np.array([pdb(k) in common for k in keys])
        values = metrics(labels[selected], np.asarray(predicted)[selected])
        if name=='full':
            sanity(values)
        np.savez_compressed(target/'predictions.npz', keys=np.asarray(keys), labels=labels, predictions=predicted)
        write(target/'complete.json', {'status': 'passed', 'metrics': values, 'count_common': int(selected.sum()),
              'prediction_sha256': sha(target/'predictions.npz'), 'checkpoint_sha256': audit['models'][name]['sha256'],
              'max_abs_difference_vs_archive': float(max_difference), 'hooks_prediction_equal': True,
              'model_state_unchanged': True, 'label_mean': mean, 'label_std': std,
              'geometry_head_scales': scales,
              'geometry_capture': 'executed softmax tensor at attention dropout input' if scales is not None else None,
              'geometry_block_classes': [type(b).__module__+'.'+type(b).__name__ for b in blocks] if scales is not None else [],
              'hooks_sha256': sha(Path(__file__).with_name('hooks.py')),
              'wall_seconds': time.monotonic()-started})
        print(json.dumps(read(target/'complete.json'), indent=2), flush=True)
    finally:
        if getattr(loader, '_iterator', None) is not None:
            loader._iterator._shutdown_workers()
        data.close()


if __name__ == '__main__':
    main()
