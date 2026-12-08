"""CPU audit. Archived agreement is separate from the fresh-inference gate."""
import importlib.util
import sys
import time

from common import *


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [str(p) for p in list(PATHS.values()) + [MANIFEST, READINESS,
               TRAIN / 'aligned_msa/best.pt', ABLATION / '1d_only/best.pt', ABLATION / '3d_only/best.pt'] if not p.exists()]
    write(OUT / 'missing_inputs.json', missing)
    require(not missing, 'missing inputs: '+str(missing))
    table = archived_table()
    table.to_parquet(OUT / 'archived_predictions.parquet', index=False)
    import torch
    full = torch.load(str(TRAIN / 'aligned_msa/best.pt'), map_location='cpu')
    models = {}
    for name, path in [('full', TRAIN / 'aligned_msa/best.pt'), ('1d', ABLATION / '1d_only/best.pt'), ('3d', ABLATION / '3d_only/best.pt')]:
        payload = full if name == 'full' else torch.load(str(path), map_location='cpu')
        state = payload['model_state']
        prefix = 'blocks' if name == 'full' else 'geometry_trunk'
        scales = {k: v.tolist() for k, v in state.items() if k.startswith(prefix+'.') and k.endswith('.pair_scale')}
        models[name] = {'checkpoint': str(path), 'sha256': sha(path), 'geometry_scales': scales,
                        'has_four_geometry_layers': len(scales) == 4}
    require(models['full']['has_four_geometry_layers'], 'Full does not have the expected four geometry layers')
    require(all(len(v)==8 for v in models['full']['geometry_scales'].values()), 'Full head count mismatch')
    train_summary = read(TRAIN / 'summary.json')
    require(train_summary['aligned_msa']['selected_variant'] == 'ema', 'checkpoint is not selected EMA')
    require(sha(TRAIN / 'aligned_msa/best.pt') == train_summary['aligned_msa']['checkpoint']['sha256'], 'Full checkpoint identity changed')
    comparison = read(ROOT / '.codex_runtime/modality-ablation-lp-v1-test-gpu7/comparison.json')
    for name in ('1d', '3d'):
        require(models[name]['sha256'] == comparison['arms'][name+'_only']['checkpoint_sha256'], 'ablation checkpoint changed')
    test_summary = read(PATHS['full'].with_name('summary.json'))
    require(sha(PATHS['full']) == test_summary['prediction_sha256'], 'Full prediction identity changed')
    record = {'status': 'cpu_audit_passed_fresh_inference_pending', 'models': models,
              'python': sys.executable, 'dependencies': {n: importlib.util.find_spec(n) is not None for n in
              ('plip', 'rdkit', 'Bio', 'scipy', 'matplotlib', 'seaborn', 'pymol', 'pyarrow')},
              'metrics_archived': {n: metrics(table.y_true, table['y_'+n]) for n in ('full', '1d', '3d')},
              'input_sha256': {str(p): sha(p) for p in list(PATHS.values()) + [MANIFEST, READINESS, ROOT/'CASE_STUDY_PLAN.md']},
              'full_label_mean': float(full['label_mean']), 'full_label_std': float(full['label_std']),
              'normalization_policy': 'Use exact checkpoint values; manuscript decimals are rounded.',
              'full_model_source': str(SNAPSHOT), 'ablation_model_source': str(ROOT/'dta/lp_pdbbind_modality_ablation_lp_v1'),
              'interaction_source': str(ROOT/'data/PDBbind_chain_lmdb_esm_gernabind_v2'),
              'similarity_metadata_reference': 'Supplied coldness CSV uses all official training rows; model-train similarities must be computed separately.',
              'count_common': len(table), 'native_test_count': len(read(MANIFEST)['samples'])}
    write(OUT / 'environment_audit.json', record)
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
