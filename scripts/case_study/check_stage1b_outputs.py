"""Isolated software fixtures for the report/package chain; no scientific results emitted."""
import importlib
import shutil
import tempfile
import zipfile

from causal_common import *


def main():
    verify_seal()
    workspace = Path(tempfile.mkdtemp(prefix='stage1b-output-check-', dir='/tmp'))
    root = workspace / 'project'
    output = root / 'results/case_study/stage1b_causal'
    output.mkdir(parents=True)
    # Only formatting/statistical fixtures below. Keep every generated numerical
    # table under /tmp, never in the formal experiment output directory.
    for pattern in ('residue_metadata_*.csv', 'author_mapping_*.csv'):
        for path in CAUSAL.glob(pattern):
            shutil.copy2(str(path), str(output / path.name))
    for name in ('case_a_cross_modal_fractions.csv', 'case_a_distal_windows.csv', 'case_input_audit.json', 'README_STAGE1B.md'):
        shutil.copy2(str(CAUSAL / name), str(output / name))
    reference = pd.read_parquet(STAGE1 / 'all_test_predictions.parquet')
    predictions = reference[['pdb_id', 'y_true']].copy()
    for arm in ARMS:
        predictions[arm] = reference.y_full
    predictions.to_parquet(output / 'causal_pathway_preds.parquet', index=False)
    full = read(STAGE1 / 'inference/full/complete.json')
    write(output / 'pathway_complete.json', dict(status='passed', predictions_sha256=sha(output / 'causal_pathway_preds.parquet'),
        label_mean=full['label_mean'], label_std=full['label_std']))
    similarities = reference[['pdb_id']].copy()
    similarities['train_max_seq_id'] = .39
    similarities['train_max_tanimoto'] = .41
    similarities.to_parquet(output / 'actual_train_similarities.parquet', index=False)
    write(output / 'actual_train_similarity_provenance.json', dict(status='passed',
        signature=dict(engine='ISOLATED SOFTWARE FIXTURE: no experimental inference or measured OOD similarities'),
        ligand_method='ISOLATED SOFTWARE FIXTURE', output_sha256=sha(output / 'actual_train_similarities.parquet')))
    summaries, hashes = [], {}
    for pid in CASES:
        metadata = pd.read_csv(output / ('residue_metadata_' + pid + '.csv'), keep_default_na=False)
        rows = []
        for method in OCCLUSIONS:
            for row in metadata.to_dict('records'):
                delta = (row['pocket_index'] + 1) / len(metadata) * (.01 if method == OCCLUSIONS[0] else -.02)
                rows.append(dict(row, method=method, y_intact=1., y_occluded=1.-delta, delta_y=delta, abs_delta_y=abs(delta)))
            summaries.append(dict(pdb_id=pid, method=method, pocket_residues=len(metadata), interaction_residues=1,
                random_expected_fraction=1/len(metadata), AUROC=.5,
                top5_n=5, top5_hits=1, top5_hit_fraction=.2, top5_boundary_abs_delta_tied=False,
                top10_n=10, top10_hits=1, top10_hit_fraction=.1, top10_boundary_abs_delta_tied=False))
        pd.DataFrame(rows).to_csv(output / ('occlusion_' + pid + '.csv'), index=False)
        hashes[pid] = sha(output / ('occlusion_' + pid + '.csv'))
    pd.DataFrame(summaries).to_csv(output / 'occlusion_summary.csv', index=False)
    write(output / 'occlusion_complete.json', dict(status='passed', output_sha256=hashes))
    report = importlib.import_module('08_build_causal_feedback')
    report.CAUSAL = output
    report.main()
    text = (output / 'FEEDBACK_FOR_WRITING_V2.md').read_text(encoding='utf-8')
    require(all('## Section %d:' % i in text for i in range(1, 6)), 'missing V2 report section')
    stats = pd.read_csv(output / 'causal_pathway_metrics.csv')
    require(len(stats) == 24 and stats[stats.N.gt(0)].delta_MAE.eq(0).all(), 'null-effect fixture statistics differ')
    require(stats[stats.subset.eq('both_lt040')].N.eq(0).all(), 'empty OOD subset handling differs')
    require(len(pd.read_csv(output / 'case_pathway_predictions.csv')) == 42, 'case prediction coverage differs')
    require(len(pd.read_csv(output / 'case_b_pathway_gaps.csv')) == 12, 'paired gap coverage differs')
    scripts = root / 'scripts/case_study'
    scripts.mkdir(parents=True)
    names = ('causal_common.py', 'prepare_stage1b_cpu.py', 'check_stage1b_cpu.py', 'check_stage1b_outputs.py',
             '06_causal_pathway_ablation.py', '07_case_causal_occlusion.py', '08_build_causal_feedback.py',
             'package_stage1b.py', 'run_stage1b_gpu7.sh')
    for name in names:
        shutil.copy2(str(Path(__file__).with_name(name)), str(scripts / name))
    shutil.copy2(str(ROOT / 'stage_1b_case_study_plan.md'), str(root / 'stage_1b_case_study_plan.md'))
    base = root / 'handoff/software_fixture_base.zip'
    base.parent.mkdir(parents=True)
    prior_bytes = (STAGE1 / 'FEEDBACK_FOR_WRITING.md').read_bytes()
    manifest = dict(files={'FEEDBACK_FOR_WRITING.md': dict(bytes=len(prior_bytes), sha256=hashlib.sha256(prior_bytes).hexdigest())})
    with zipfile.ZipFile(base, 'w') as archive:
        archive.writestr('fixture/FEEDBACK_FOR_WRITING.md', prior_bytes)
        archive.writestr('fixture/PACKAGE_MANIFEST.json', json.dumps(manifest))
    write(root / 'handoff/case_study_all_completed_20261208/ARCHIVE_RECEIPT.json', dict(bytes=base.stat().st_size, sha256=sha(base)))
    package = importlib.import_module('package_stage1b')
    package.ROOT, package.CAUSAL, package.BASE = root, output, base
    package.main()
    receipt = read(output / 'archive_receipt.json')
    with zipfile.ZipFile(receipt['archive']) as archive:
        require(archive.testzip() is None, 'fixture ZIP CRC failure')
        require(archive.read(package.STEM + '/FEEDBACK_FOR_WRITING.md') == prior_bytes, 'sealed old report changed')
        require(archive.read(package.STEM + '/FEEDBACK_FOR_WRITING_V2.md').decode('utf-8') == text, 'root V2 report differs')
        require(len(archive.namelist()) == len(set(archive.namelist())) == receipt['entries'], 'fixture delivery inventory differs')
    verify_seal()
    write(CAUSAL / 'output_pipeline_check.json', dict(status='passed',
        scope='Software fixtures only, isolated under /tmp; no GPU inference and no fixture numerical table published as an experiment result.',
        workspace=str(workspace), five_report_sections=True, case_prediction_rows=42, paired_gap_rows=12,
        statistics_rows=24, empty_subset_and_null_effect_handling=True,
        merged_archive_crc_hash_inventory_and_root_report=True, sealed_stage1_unchanged=True,
        code_sha256={n: sha(Path(__file__).with_name(n)) for n in names if n.endswith('.py')}))
    print('PASS: isolated report and single-package pipeline; all fixture tables remain under /tmp.', flush=True)


if __name__ == '__main__':
    main()
