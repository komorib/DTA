"""Frozen Stage 1C inputs, scoped interventions and common statistics."""
import contextlib
import importlib

from causal_common import *

SUPPLEMENT = STAGE1 / 'stage1c_supplement'
NEW_ARMS = ('zero_mpn_interface', 'mask_all_cross_modal_memory')
NEW_SCOPE = {
    'zero_mpn_interface': 'Forward hooks on every msa_pair_encoder.interface_layers block return its unchanged residue/ligand inputs and a zero interface_pair. Thus every MPN interface update, interface_pair, interface_summary and ligand_summary is zero. Base single/pair/pair_summary, full-chain memory and all input masks are retained. Downstream affine biases and direct distance/chemical features remain; this does not remove all 3D information.',
    'mask_all_cross_modal_memory': 'fullchain_attention receives zero K/V with all original keys unavailable; one zero dummy key avoids an empty-softmax NaN. Its returned context (including output-projection bias) is forced to zero before the original residual addition/nonpocket_norm. Local MPN inputs and geometry are retained.'}


def initialize():
    SUPPLEMENT.mkdir(parents=True, exist_ok=True)
    require(read(CAUSAL / 'stage1b_status.json')['status'] == 'complete', 'complete Stage 1B required')
    require(sha(CAUSAL / 'causal_pathway_preds.parquet') == read(CAUSAL / 'pathway_complete.json')['predictions_sha256'], 'Stage 1B predictions changed')
    path = SUPPLEMENT / 'sealed_inputs.json'
    if not path.exists():
        files = [p for p in CAUSAL.iterdir() if p.is_file() and p.suffix != '.lock']
        write(path, {str(p.relative_to(ROOT)): sha(p) for p in files})
    verify_inputs()


def verify_inputs():
    verify_seal()
    require(all(sha(ROOT / p) == digest for p, digest in read(SUPPLEMENT / 'sealed_inputs.json').items()), 'sealed Stage 1B output changed')


class SupplementIntervention:
    def __init__(self, model, arm):
        require(arm in NEW_ARMS, 'unknown Stage 1C intervention')
        self.model, self.arm, self.handles = model, arm, []

    def __enter__(self):
        import torch
        if self.arm == 'zero_mpn_interface':
            require(len(self.model.msa_pair_encoder.interface_layers) > 0, 'missing MPN interface blocks')
            def block_hook(module, args, output):
                return args[0], args[1], torch.zeros_like(output[2])
            for block in self.model.msa_pair_encoder.interface_layers:
                self.handles.append(block.register_forward_hook(block_hook))
        else:
            def memory_pre(module, args, kwargs):
                require(len(args) == 3, 'unexpected attention argument layout')
                padding = torch.ones_like(kwargs['key_padding_mask'])
                padding[:, 0] = False
                dummy = torch.zeros_like(args[1])
                return (args[0], dummy, dummy), dict(kwargs, key_padding_mask=padding)
            def memory_post(module, args, output):
                return torch.zeros_like(output[0]), None if output[1] is None else torch.zeros_like(output[1])
            self.handles.append(self.model.fullchain_attention.register_forward_pre_hook(memory_pre, with_kwargs=True))
            self.handles.append(self.model.fullchain_attention.register_forward_hook(memory_post))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()


def state_digest(model):
    return importlib.import_module('06_causal_pathway_ablation').state_digest(model)


def paired_p(differences):
    from scipy.stats import wilcoxon
    differences = np.asarray(differences, float)
    require(len(differences) > 0 and np.isfinite(differences).all(), 'invalid paired observations')
    return 1. if not np.any(differences) else float(wilcoxon(differences, zero_method='wilcox', alternative='two-sided').pvalue)


def new_statistics(frame):
    rows = []
    masks = {'all_common_test': np.ones(len(frame), bool),
             'protein_lt040': frame.train_max_seq_id.lt(.4),
             'ligand_lt040': frame.train_max_tanimoto.lt(.4),
             'both_lt040': frame.train_max_seq_id.lt(.4) & frame.train_max_tanimoto.lt(.4)}
    for group, selected in masks.items():
        f = frame.loc[selected]
        y, base = f.y_true.to_numpy(float), f.baseline_intact.to_numpy(float)
        original = finite_metrics(y, base)
        for arm in NEW_ARMS:
            p = f[arm].to_numpy(float)
            values = finite_metrics(y, p)
            shift, error = np.abs(p-base), np.abs(p-y)-np.abs(base-y)
            row = dict(subset=group, condition=arm, N=len(f), **values)
            row.update({'delta_'+k: values[k]-original[k] if values[k] is not None and original[k] is not None else None for k in values})
            row.update(mean_abs_prediction_shift=float(shift.mean()), fraction_shift_gt025=float((shift>.25).mean()),
                       mean_abs_error_change=float(error.mean()), p_wilcoxon_two_sided=paired_p(error), statistics_status='computed')
            rows.append(row)
    return pd.DataFrame(rows)


def describe(values):
    a = np.asarray(values, float)
    return dict(N=len(a), mean=float(a.mean()), sd=float(a.std(ddof=1)), median=float(np.median(a)))


def cohort_statistics(frame):
    require(len(frame) == 100 and frame.pdb_id.is_unique, 'exactly 100 evaluated complexes required')
    result = dict(N=100, method='mpn_plus_transformer_occlusion', AUROC=describe(frame.AUROC),
                  random_expected_fraction=describe(frame.random_expected_fraction),
                  p_AUROC_vs_050=paired_p(frame.AUROC.to_numpy()-.5),
                  wilcoxon='Two-sided signed-rank, zero_method=wilcox; no multiple-comparison correction; p=1 for all-zero differences.',
                  SD='Sample SD (ddof=1); each complex has equal weight.',
                  EF_at5=describe(frame.top5_hit_fraction/frame.random_expected_fraction))
    for k in (5, 10):
        values = frame['top%d_hit_fraction' % k]
        result['top%d_hit_fraction' % k] = describe(values)
        result['p_top%d_vs_own_random' % k] = paired_p(values-frame.random_expected_fraction)
    return result


def run_identity(*scripts):
    return dict(checkpoint_sha256=CHECKPOINT_SHA256,
                stage1b_prediction_sha256=sha(CAUSAL / 'causal_pathway_preds.parquet'),
                code_sha256={n: sha(Path(__file__).with_name(n)) for n in ('supplement_common.py',)+scripts})
