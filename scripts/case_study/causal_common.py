"""Stage 1B paths, frozen-model loading, interventions and final-output statistics."""
import contextlib
import hashlib
import importlib.util
import os

from common import *

STAGE1 = OUT
CAUSAL = STAGE1 / 'stage1b_causal'
CHECKPOINT_SHA256 = 'f5ecc499732ad62503b73b64d1488b1aa19032c052208d33ee6db4c2dee437ad'
CASE_A = ('3zm6', '4gkh', '4mq6')
CASE_B = (('1o37', '1ghz'), ('1k1j', '1pph'))
CASES = CASE_A + tuple(p for pair in CASE_B for p in pair)
ARMS = ('baseline_intact', 'mask_distal_protein_memory', 'mask_in_pocket_protein_memory',
        'mask_tmol_memory', 'zero_B_cross', 'zero_all_3d_bias')
OCCLUSIONS = ('transformer_token_occlusion', 'mpn_plus_transformer_occlusion')
PATHWAY_SCOPE = {
    'baseline_intact': 'Original forward, original batches, GPU BF16 autocast.',
    'mask_distal_protein_memory': 'fullchain_attention.key_padding_mask: remove valid non-pocket protein keys only.',
    'mask_in_pocket_protein_memory': 'fullchain_attention.key_padding_mask: remove valid in-pocket protein keys only.',
    'mask_tmol_memory': 'fullchain_attention.key_padding_mask: remove the final molecule key at the padded protein length.',
    'zero_B_cross': 'Zero outputs of evolutionary_summary_bias and interface_pair_bias; remove their symmetric P-L additions in all four geometry blocks. Preserve distance_bias, pair_type_bias, bond_bias, sequence_bias and evolutionary_pair_bias.',
    'zero_all_3d_bias': 'As zero_B_cross, also zero distance_bias output over the full complex token-pair matrix. Preserve all other bias modules and upstream MPN geometry features.'}
OCCLUSION_SCOPE = {
    'transformer_token_occlusion': 'Set mask[b,1+i]=False at entry to each of model.blocks[0:4]. Original batch pocket_mask, MPN, cross-modal retrieval, final pooling masks and full-chain memory remain intact. The original final_norm can introduce a constant at a zeroed token before original pooling.',
    'mpn_plus_transformer_occlusion': 'Set batch[pocket_mask][b,i]=False before forward. The MPN same-chain/pair/interface masks, complex validity mask and local pooling masks all inherit it; fullchain_mask and fullchain_nonpocket_mask remain intact.'}


def load_extract():
    spec = importlib.util.spec_from_file_location('stage1b_extract', Path(__file__).with_name('01_extract_backbone_interp.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup():
    require(sha(TRAIN / 'aligned_msa/best.pt') == CHECKPOINT_SHA256, 'Full checkpoint changed')
    return load_extract().full_setup()


def close_data(data, loader):
    if getattr(loader, '_iterator', None) is not None:
        loader._iterator._shutdown_workers()
    data.close()


def to_device(batch, device):
    import torch
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items() if k != 'labels'}


def original_case_batch(data, loader, pid):
    target = data.keys.index(pid + '_protein')
    indices = next(list(ids) for ids in loader.batch_sampler if target in ids)
    return loader.collate_fn([data[i] for i in indices])


def original_output(model, batch, mean, std, gpu=True):
    import torch
    context = torch.autocast(device_type='cuda', dtype=torch.bfloat16) if gpu else contextlib.nullcontext()
    with torch.inference_mode(), context:
        output = model(batch).prediction.float().detach().cpu().numpy().astype(float)
    return output * std + mean


class Intervention:
    """Scoped tensor hooks; checkpoint tensors and the original model source are untouched."""
    def __init__(self, model, batch, arm='baseline_intact', residue_indices=None,
                 occlusion=None, observe=False):
        self.model, self.batch, self.arm = model, batch, arm
        self.residue_indices, self.occlusion = residue_indices or {}, occlusion
        self.handles, self.observations = [], {}
        self.observe = observe

    def __enter__(self):
        import torch
        require(self.arm in ARMS, 'unknown pathway intervention')
        require(self.occlusion in (None,) + OCCLUSIONS, 'unknown occlusion')
        if self.arm.startswith('mask_') or self.observe:
            def memory_hook(module, args, kwargs):
                padding = kwargs['key_padding_mask']
                protein = self.batch['fullchain_mask']
                nonpocket = self.batch['fullchain_nonpocket_mask'] & protein
                require(padding.dtype == torch.bool and padding.shape[1] == protein.shape[1] + 1,
                        'unexpected joint memory mask layout')
                changed = padding.clone()
                if self.arm == 'mask_distal_protein_memory':
                    changed[:, :-1] |= nonpocket
                elif self.arm == 'mask_in_pocket_protein_memory':
                    changed[:, :-1] |= protein & ~nonpocket
                elif self.arm == 'mask_tmol_memory':
                    changed[:, -1] = True
                require(bool((~changed).any(1).all()), 'intervention removed every memory key')
                if self.observe:
                    self.observations['memory_mask'] = (~changed).detach().cpu()
                if not self.arm.startswith('mask_'):
                    return None
                updated = dict(kwargs, key_padding_mask=changed)
                return args, updated
            self.handles.append(self.model.fullchain_attention.register_forward_pre_hook(memory_hook, with_kwargs=True))
        zero = set()
        if self.arm in ('zero_B_cross', 'zero_all_3d_bias'):
            zero.update(('evolutionary_summary_bias', 'interface_pair_bias'))
        if self.arm == 'zero_all_3d_bias':
            zero.add('distance_bias')
        for name in ('pair_type_bias', 'distance_bias', 'bond_bias', 'sequence_bias',
                     'evolutionary_pair_bias', 'evolutionary_summary_bias', 'interface_pair_bias',
                     'evolutionary_cross_gate'):
            if name not in zero and not self.observe:
                continue
            def bias_hook(module, args, output, name=name):
                changed = torch.zeros_like(output) if name in zero else output
                if self.observe:
                    self.observations[name] = changed.detach().cpu()
                return changed if name in zero else None
            self.handles.append(getattr(self.model, name).register_forward_hook(bias_hook))
        if self.occlusion == 'transformer_token_occlusion' or self.observe:
            for layer, block in enumerate(self.model.blocks):
                def block_hook(module, args, layer=layer):
                    states, bias, mask = args
                    changed = mask
                    if self.occlusion == 'transformer_token_occlusion':
                        changed = mask.clone()
                        for row, residue in self.residue_indices.items():
                            require(bool(self.batch['pocket_mask'][row, residue]), 'occluding a padded residue')
                            changed[row, 1 + residue] = False
                    if self.observe:
                        self.observations['block_mask_' + str(layer)] = changed.detach().cpu()
                        self.observations['block_bias_' + str(layer)] = bias.detach().cpu()
                    return (states, bias, changed) if self.occlusion == 'transformer_token_occlusion' else None
                self.handles.append(block.register_forward_pre_hook(block_hook))
        if self.observe:
            def encoder_hook(module, args):
                self.observations['mpn_residue_mask'] = args[0]['pocket_mask'].detach().cpu()
            self.handles.append(self.model.msa_pair_encoder.register_forward_pre_hook(encoder_hook))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()


def occluded_batch(batch, row, residue, method):
    require(method in OCCLUSIONS, 'unknown occlusion method')
    changed = dict(batch)
    if method == 'mpn_plus_transformer_occlusion':
        changed['pocket_mask'] = batch['pocket_mask'].clone()
        changed['pocket_mask'][row, residue] = False
    return changed


def stage1_seal():
    paths = [p for p in STAGE1.iterdir() if p.is_file()]
    paths += [p for p in (STAGE1 / 'previews').iterdir() if p.is_file()]
    for pid in CASES:
        paths.append(STAGE1 / 'detailed_npz' / (pid + '.npz'))
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def verify_seal():
    seal = read(CAUSAL / 'stage1_seal.json')
    require(all(sha(ROOT / p) == digest for p, digest in seal.items()), 'sealed Stage 1 file changed')


def table_statistics(frame):
    from scipy.stats import wilcoxon
    rows = []
    groups = [('all_common_test', np.ones(len(frame), bool)),
              ('protein_lt040', frame.train_max_seq_id.to_numpy() < .4),
              ('ligand_lt040', frame.train_max_tanimoto.to_numpy() < .4),
              ('both_lt040', (frame.train_max_seq_id.to_numpy() < .4) & (frame.train_max_tanimoto.to_numpy() < .4))]
    for group, selected in groups:
        y = frame.loc[selected, 'y_true'].to_numpy(float)
        base = frame.loc[selected, 'baseline_intact'].to_numpy(float)
        base_metrics = finite_metrics(y, base)
        for arm in ARMS:
            p = frame.loc[selected, arm].to_numpy(float)
            row = dict(subset=group, condition=arm, N=len(y))
            if not len(y):
                row.update({key: None for key in base_metrics})
                row.update({'delta_' + key: None for key in base_metrics})
                row.update(mean_abs_prediction_shift=None, fraction_shift_gt025=None,
                           mean_abs_error_change=None, p_wilcoxon_two_sided=None,
                           statistics_status='unavailable: empty subset')
            else:
                values = finite_metrics(y, p)
                errors = np.abs(p - y) - np.abs(base - y)
                shifts = np.abs(p - base)
                pvalue = 1. if not np.any(errors) else float(wilcoxon(errors, zero_method='wilcox', alternative='two-sided').pvalue)
                row.update(values)
                row.update({'delta_' + key: values[key] - base_metrics[key]
                            if values[key] is not None and base_metrics[key] is not None else None for key in values})
                row.update(mean_abs_prediction_shift=float(shifts.mean()), fraction_shift_gt025=float((shifts > .25).mean()),
                           mean_abs_error_change=float(errors.mean()), p_wilcoxon_two_sided=pvalue,
                           statistics_status='computed')
            rows.append(row)
    return pd.DataFrame(rows)


def finite_metrics(y, prediction):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    result = dict(CI=None, RMSE=None, MAE=None, Pearson=None, Spearman=None)
    if not len(y):
        return result
    result.update(RMSE=float(np.sqrt(np.mean((y-prediction)**2))), MAE=float(np.mean(np.abs(y-prediction))))
    if len(y) > 1 and np.ptp(y) > 1e-8:
        values = metrics(y, prediction)
        result.update({k: float(v) if np.isfinite(v) else None for k, v in values.items()})
    return result
