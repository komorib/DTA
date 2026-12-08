"""Both prescribed one-residue masks for all seven fixed case-study complexes."""
import time

from causal_common import *


def main():
    import torch
    from sklearn.metrics import roc_auc_score
    from importlib import import_module
    state_digest = import_module('06_causal_pathway_ablation').state_digest
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '7', 'use the agreed GPU 7')
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'exactly GPU 7 must be visible')
    complete = read(CAUSAL / 'pathway_complete.json')
    require(complete['status'] == 'passed' and complete['predictions_sha256'] == sha(CAUSAL / 'causal_pathway_preds.parquet'), 'pathway inference incomplete')
    require(complete['code_sha256']['causal_common.py'] == sha(Path(__file__).with_name('causal_common.py')),
            'intervention code differs between pathway and occlusion runs')
    verify_seal()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    model, data, loader, mean, std = setup()
    model.to('cuda:0').eval().requires_grad_(False)
    before = state_digest(model)
    pathway = pd.read_parquet(CAUSAL / 'causal_pathway_preds.parquet').set_index('pdb_id')
    identity = dict(checkpoint_sha256=CHECKPOINT_SHA256, pathway_sha256=sha(CAUSAL / 'causal_pathway_preds.parquet'),
        code_sha256={name: sha(Path(__file__).with_name(name)) for name in ('causal_common.py', '07_case_causal_occlusion.py')},
        label_mean=mean, label_std=std, precision='Original native batch composition and CUDA BF16 autocast for every single-residue forward.')
    identity_path = CAUSAL / 'occlusion_run_identity.json'
    if identity_path.exists():
        require(read(identity_path) == identity, 'occlusion resume inputs/code differ')
    else:
        write(identity_path, identity)
    directory = CAUSAL / 'occlusion_shards'
    directory.mkdir(exist_ok=True)
    summaries = []
    started = time.monotonic()
    try:
        for pid in CASES:
            original = original_case_batch(data, loader, pid)
            batch = to_device(original, 'cuda:0')
            row = list(original['keys']).index(pid + '_protein')
            metadata = pd.read_csv(CAUSAL / ('residue_metadata_' + pid + '.csv'), keep_default_na=False)
            valid = torch.nonzero(batch['pocket_mask'][row], as_tuple=False).flatten().cpu().numpy()
            require(np.array_equal(valid, metadata.pocket_index.to_numpy()), 'residue occlusion order differs: ' + pid)
            require(np.array_equal(batch['pocket_chain'][row, valid].cpu().numpy(), metadata.cache_chain_index.to_numpy()), 'pocket chains differ')
            require(np.array_equal(batch['pocket_position'][row, valid].cpu().numpy(), metadata.chain_sequence_position.to_numpy()), 'pocket positions differ')
            intact = float(original_output(model, batch, mean, std)[row])
            require(abs(intact - float(pathway.loc[pid, 'baseline_intact'])) <= 1e-5, 'original case batch baseline differs: ' + pid)
            results = []
            for method in OCCLUSIONS:
                for residue in valid:
                    path = directory / ('%s_%s_%04d.json' % (pid, method, residue))
                    if path.exists():
                        saved = read(path)
                        require(saved['run_identity_sha256'] == sha(identity_path) and saved['baseline_intact'] == intact, 'stale occlusion shard')
                        value = saved['y_occluded']
                    else:
                        changed = occluded_batch(batch, row, int(residue), method)
                        with Intervention(model, changed, residue_indices={row: int(residue)}, occlusion=method):
                            value = float(original_output(model, changed, mean, std)[row])
                        require(np.isfinite(value), 'nonfinite occluded final prediction')
                        write(path, dict(pdb_id=pid, method=method, pocket_index=int(residue), y_occluded=value,
                            baseline_intact=intact, run_identity_sha256=sha(identity_path)))
                    item = metadata.iloc[int(residue)].to_dict()
                    item.update(method=method, y_intact=intact, y_occluded=value, delta_y=intact-value, abs_delta_y=abs(intact-value))
                    results.append(item)
                print(json.dumps(dict(pdb_id=pid, method=method, residues=len(valid))), flush=True)
            frame = pd.DataFrame(results)
            frame.to_csv(CAUSAL / ('occlusion_' + pid + '.csv'), index=False)
            for method, group in frame.groupby('method', sort=False):
                truth = group.has_geometric_interaction.astype(str).str.lower().eq('true').to_numpy()
                require(len(group) == len(valid), 'incomplete residue mask coverage')
                ranked = group.sort_values(['abs_delta_y', 'pocket_index'], ascending=[False, True])
                summary = dict(pdb_id=pid, method=method, pocket_residues=len(group), interaction_residues=int(truth.sum()),
                               random_expected_fraction=float(truth.mean()),
                               AUROC=float(roc_auc_score(truth, group.abs_delta_y)) if truth.any() and not truth.all() else None)
                for k in (5, 10):
                    top = ranked.head(k)
                    hits = int(top.has_geometric_interaction.astype(str).str.lower().eq('true').sum())
                    summary.update({'top%d_n' % k: len(top), 'top%d_hits' % k: hits,
                                    'top%d_hit_fraction' % k: hits/len(top),
                                    'top%d_boundary_abs_delta_tied' % k: bool(len(ranked)>k and ranked.iloc[k-1].abs_delta_y == ranked.iloc[k].abs_delta_y)})
                summaries.append(summary)
        pd.DataFrame(summaries).to_csv(CAUSAL / 'occlusion_summary.csv', index=False)
        require(state_digest(model) == before, 'frozen model state changed')
        verify_seal()
        write(CAUSAL / 'occlusion_complete.json', dict(status='passed', cases=list(CASES), methods=list(OCCLUSIONS),
            model_state_unchanged=True, stage1_seal_unchanged=True, scope=OCCLUSION_SCOPE,
            output_sha256={pid: sha(CAUSAL / ('occlusion_' + pid + '.csv')) for pid in CASES},
            summary_sha256=sha(CAUSAL / 'occlusion_summary.csv'),
            top_k_method='Descending absolute final-prediction change; pocket index ascending breaks ties; boundary ties are flagged.',
            wall_seconds=time.monotonic()-started, **identity))
        print('All seven complexes and both occlusion definitions complete', flush=True)
    finally:
        close_data(data, loader)


if __name__ == '__main__':
    main()
