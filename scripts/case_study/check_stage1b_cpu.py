"""Real-checkpoint CPU integration checks for scoped pathway and residue-mask hooks."""
from importlib import import_module

from causal_common import *


def main():
    import torch
    state_digest = import_module('06_causal_pathway_ablation').state_digest
    # A single arithmetic thread is appropriate while the host is oversubscribed;
    # the actual GPU scripts keep their original data/batch configuration.
    torch.set_num_threads(max(1, min(8, math_free_cpus())))
    require_inference()
    verify_seal()
    model, data, loader, mean, std = setup()
    model.eval().requires_grad_(False)
    before = state_digest(model)
    original = original_case_batch(data, loader, '4gkh')
    batch = to_device(original, 'cpu')
    row = list(original['keys']).index('4gkh_protein')
    residue = int(torch.nonzero(batch['pocket_mask'][row], as_tuple=False)[0, 0])
    results = []
    try:
        plain = original_output(model, batch, mean, std, gpu=False)
        with Intervention(model, batch, observe=True) as observer:
            baseline = original_output(model, batch, mean, std, gpu=False)
        require(np.array_equal(plain, baseline), 'observation hooks changed CPU final predictions')
        base = observer.observations
        expected_memory = torch.cat((batch['fullchain_mask'], torch.ones((len(plain), 1), dtype=torch.bool)), 1)
        require(torch.equal(base['memory_mask'], expected_memory), 'joint protein/molecule memory layout differs')
        pocket_count = batch['pocket_mask'].shape[1]
        cross = (base['evolutionary_summary_bias'][:, :, None, :] * base['evolutionary_cross_gate']
                 + base['interface_pair_bias']).permute(0, 3, 1, 2)
        for arm in ARMS[1:]:
            with Intervention(model, batch, arm, observe=True) as intervention:
                predictions = original_output(model, batch, mean, std, gpu=False)
            seen = intervention.observations
            expected = expected_memory.clone()
            protein = batch['fullchain_mask']
            nonpocket = batch['fullchain_nonpocket_mask'] & protein
            if arm == 'mask_distal_protein_memory':
                expected[:, :-1] &= ~nonpocket
            elif arm == 'mask_in_pocket_protein_memory':
                expected[:, :-1] &= ~(protein & ~nonpocket)
            elif arm == 'mask_tmol_memory':
                expected[:, -1] = False
            require(torch.equal(seen['memory_mask'], expected), 'incorrect memory intervention: ' + arm)
            zero = set(('evolutionary_summary_bias', 'interface_pair_bias')) if arm.startswith('zero_') else set()
            if arm == 'zero_all_3d_bias':
                zero.add('distance_bias')
            for name in ('pair_type_bias', 'distance_bias', 'bond_bias', 'sequence_bias',
                         'evolutionary_pair_bias', 'evolutionary_summary_bias', 'interface_pair_bias', 'evolutionary_cross_gate'):
                if name in zero:
                    require(torch.count_nonzero(seen[name]).item() == 0, 'target bias was not zeroed: ' + name)
                else:
                    require(torch.equal(seen[name], base[name]), 'retained bias component changed: ' + name)
            expected_bias = base['block_bias_0'].clone()
            if arm.startswith('zero_'):
                expected_bias[:, :, 1:1+pocket_count, 1+pocket_count:] -= cross
                expected_bias[:, :, 1+pocket_count:, 1:1+pocket_count] -= cross.transpose(2, 3)
            if arm == 'zero_all_3d_bias':
                expected_bias -= base['distance_bias'].permute(0, 3, 1, 2)
            difference = max(float((seen['block_bias_' + str(i)] - expected_bias).abs().max()) for i in range(4))
            require(difference <= 2e-5, 'scoped pair-bias removal differs from independent subtraction')
            for i in range(4):
                require(torch.equal(seen['block_mask_' + str(i)], base['block_mask_' + str(i)]), 'pathway hook changed validity mask')
            results.append(dict(condition=arm, exact_memory_mask=True, retained_bias_outputs_equal=True,
                max_pair_bias_difference_vs_independent_subtraction=difference,
                finite_final_predictions=bool(np.isfinite(predictions).all())))
        for method in OCCLUSIONS:
            changed = occluded_batch(batch, row, residue, method)
            with Intervention(model, changed, residue_indices={row: residue}, occlusion=method, observe=True) as intervention:
                predictions = original_output(model, changed, mean, std, gpu=False)
            seen = intervention.observations
            expected = base['block_mask_0'].clone()
            expected[row, 1 + residue] = False
            require(all(torch.equal(seen['block_mask_' + str(i)], expected) for i in range(4)), 'residue was not masked in every geometry layer')
            expected_mpn = batch['pocket_mask'].clone()
            if method == 'mpn_plus_transformer_occlusion':
                expected_mpn[row, residue] = False
            require(torch.equal(seen['mpn_residue_mask'], expected_mpn), 'incorrect MPN residue mask scope')
            require(torch.equal(seen['memory_mask'], base['memory_mask']), 'local occlusion changed full-chain memory availability')
            require(torch.equal(batch['pocket_mask'], base['mpn_residue_mask']), 'original batch was mutated')
            require(np.isfinite(predictions).all(), 'nonfinite occlusion output')
            results.append(dict(condition=method, all_four_geometry_masks_correct=True, exact_mpn_mask=True,
                                fullchain_memory_mask_unchanged=True, original_batch_unchanged=True))
        restored = original_output(model, batch, mean, std, gpu=False)
        require(np.array_equal(restored, plain), 'temporary hooks were not removed cleanly')
        require(state_digest(model) == before, 'model state changed during CPU check')
        verify_seal()
        write(CAUSAL / 'cpu_intervention_check.json', dict(status='passed', checkpoint_sha256=CHECKPOINT_SHA256,
            precision='CPU FP32 integration diagnostic only; formal inference must pass the separate GPU baseline gate.',
            test_complex='4gkh', native_batch_keys=list(original['keys']), checked_residue_index=residue,
            observation_hooks_prediction_equal=True, restored_prediction_equal=True, model_state_unchanged=True,
            stage1_seal_unchanged=True, checks=results,
            scope=PATHWAY_SCOPE, occlusion_scope=OCCLUSION_SCOPE,
            code_sha256={n: sha(Path(__file__).with_name(n)) for n in ('causal_common.py', 'check_stage1b_cpu.py')}))
        print('PASS: actual frozen model, memory masks, all retained/removed bias components, both residue-mask scopes, state and hook restoration.', flush=True)
    finally:
        close_data(data, loader)


def math_free_cpus():
    import math
    return (os.cpu_count() or 1) - math.ceil(os.getloadavg()[0])


if __name__ == '__main__':
    main()
