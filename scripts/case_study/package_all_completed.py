"""Create one verified archive of all existing case-study deliverables."""
import csv
import hashlib
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/case_study'
OLD_DOCS = ROOT / 'handoff/case_study_stage1_20261208'
DOCS = ROOT / 'handoff/case_study_all_completed_20261208'
STEM = 'LP_PDBBind_case_study_ALL_COMPLETED_20261208'
BLOCK = 2 ** 20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + '\n').encode('utf-8')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(BLOCK), b''):
            digest.update(block)
    return digest.hexdigest()


def include_tree(sources, directory, script_files=False):
    for path in sorted(directory.rglob('*')):
        if not path.is_file():
            continue
        if '__pycache__' in path.parts or path.suffix == '.pyc':
            continue
        if script_files and path.suffix not in ('.py', '.sh', '.md'):
            continue
        sources[str(path.relative_to(ROOT))] = path


def gather():
    sources = {}
    include_tree(sources, OUT)
    include_tree(sources, ROOT / 'scripts/case_study', script_files=True)
    include_tree(sources, OLD_DOCS)
    include_tree(sources, DOCS, script_files=True)
    for name in ('CASE_STUDY_PLAN.md', 'AGENTS.md', 'data/LP_PDBBind.csv',
                 'test_complex_coldness (1).csv'):
        sources[name] = ROOT / name
    for split in ('train', 'valid', 'test'):
        name = 'data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/' + split + '_manifest.json'
        sources[name] = ROOT / name
    for name in ('README_TRANSFER.md', 'CONTINUE_IN_NEW_CHAT.md'):
        sources[name] = DOCS / name
    sources['ENVIRONMENT_SNAPSHOT.json'] = OLD_DOCS / 'ENVIRONMENT_SNAPSHOT.json'
    for name in ('FEEDBACK_FOR_WRITING.md', 'mechanistic_stats.json', 'case_b_candidates.csv'):
        sources[name] = OUT / name
    sources['CASE_A_AUDIT.md'] = OUT / 'case_a_audit/CASE_A_AUDIT.md'
    require(all(path.is_file() for path in sources.values()), 'missing package input')
    require(not any(path.is_symlink() for path in sources.values()), 'unexpected linked input')
    return sources


def write_source(archive, name, path):
    before = path.stat()
    info = zipfile.ZipInfo.from_file(str(path), arcname=STEM + '/' + name)
    # NPZ arrays already contain compressed payloads.
    info.compress_type = zipfile.ZIP_STORED if path.suffix == '.npz' else zipfile.ZIP_DEFLATED
    digest, count = hashlib.sha256(), 0
    with path.open('rb') as reader, archive.open(info, 'w', force_zip64=True) as writer:
        for block in iter(lambda: reader.read(BLOCK), b''):
            writer.write(block)
            digest.update(block)
            count += len(block)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            'source changed during packaging: ' + name)
    require(count == before.st_size, 'source size changed: ' + name)
    return {'bytes': count, 'sha256': digest.hexdigest()}


def verify_archive(path, expected):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) == len(expected), 'duplicate or missing ZIP entry')
        require(set(names) == {STEM + '/' + name for name in expected}, 'ZIP inventory differs')
        for index, (name, record) in enumerate(sorted(expected.items()), 1):
            digest, count = hashlib.sha256(), 0
            # Reading to EOF also validates each entry's ZIP CRC.
            with archive.open(STEM + '/' + name) as reader:
                for block in iter(lambda: reader.read(BLOCK), b''):
                    digest.update(block)
                    count += len(block)
            require(count == record['bytes'] and digest.hexdigest() == record['sha256'],
                    'archive content differs from source: ' + name)
            if index % 3000 == 0:
                print('Verified %d / %d files' % (index, len(expected)), flush=True)


def main():
    inference = read(OUT / 'inference_complete.json')
    status = read(OUT / 'stage1_status.json')
    selection = read(OUT / 'case_selection.json')
    audit = read(OUT / 'case_a_audit/selection_and_structure_audit.json')
    cpu = read(OUT / 'case_a_audit/independent_cpu_forward.json')
    require(inference['status'] == 'passed' and inference['count_common'] == 4291,
            'formal inference gate has not passed')
    for name, digest in inference['output_sha256'].items():
        require(sha(OUT / name) == digest, 'sealed inference output changed: ' + name)
    require(status['feedback_sha256'] == sha(OUT / 'FEEDBACK_FOR_WRITING.md'),
            'formal feedback does not match status')
    require(audit['status'] == cpu['status'] == 'passed', 'Case A audits have not passed')
    require(audit['source_predictions_sha256'] == sha(OUT / 'all_test_predictions.parquet'),
            'audit input prediction hash differs')

    sources = gather()
    details = [n for n in sources if n.startswith('results/case_study/detailed_npz/') and n.endswith('.npz')]
    captures = [n for n in sources if n.startswith(('results/case_study/inference/full/',
                                                  'results/case_study/inference/3d/'))
                and n.endswith('.npz') and not n.endswith('/predictions.npz')]
    require(len(details) == 4291 and len(captures) == 8582, 'incomplete detailed/capture coverage')
    with (OUT / 'case_b_candidates.csv').open(encoding='utf-8') as reader:
        case_b_count = len(list(csv.DictReader(reader)))
    require(case_b_count == status['case_b_saved'] == 15, 'Case B coverage differs')
    report = (OUT / 'FEEDBACK_FOR_WRITING.md').read_text(encoding='utf-8')
    for heading in ('## Section B:', '## Section C:', '## Section E:',
                    '| all_heads_nonzero | heads | layer |'):
        require(heading in report, 'missing core report section: ' + heading)

    target = ROOT / 'handoff' / (STEM + '.zip')
    partial = target.with_suffix('.zip.partial')
    require(not target.exists() and not partial.exists(), 'archive snapshot already exists')
    records = {}
    print('Packaging %d source entries, including 4291 details and 8582 captures' % len(sources), flush=True)
    with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for index, (name, path) in enumerate(sorted(sources.items()), 1):
            records[name] = write_source(archive, name, path)
            if index % 3000 == 0:
                print('Packed %d / %d source entries' % (index, len(sources)), flush=True)

        # Every payload file from the earlier three packages must be present.
        legacy = read(OLD_DOCS / 'PACKAGE_MANIFEST.json')
        legacy_unique = {}
        for group in legacy['payload'].values():
            for name, record in group.items():
                if name in ('README_TRANSFER.md', 'CONTINUE_IN_NEW_CHAT.md', 'ENVIRONMENT_SNAPSHOT.json'):
                    name = str(OLD_DOCS.relative_to(ROOT) / name)
                require(name in records, 'previous package file omitted: ' + name)
                require(records[name] == record, 'previous package bytes changed: ' + name)
                legacy_unique[name] = record
        for name in ('FEEDBACK_FOR_WRITING.md', 'mechanistic_stats.json', 'case_b_candidates.csv'):
            require(records[name] == records['results/case_study/' + name],
                    'root convenience copy differs: ' + name)
        manifest = {
            'date': '2026-12-08', 'format': 'One merged directory in one ZIP; no split archives required.',
            'repository': 'git@github.com:komorib/DTA.git',
            'branch': 'results/experiment-archive-20261120',
            'prior_published_commit': '327323d',
            'stage1_status': status, 'inference_metrics': inference['metrics'],
            'hit_counts': selection['hit_counts'], 'case_a_audit_status': audit['status'],
            'source_predictions_sha256': sha(OUT / 'all_test_predictions.parquet'),
            'counts': {'source_entries': len(records), 'result_files': sum(n.startswith('results/case_study/') for n in records),
                       'detail_npz': len(details), 'capture_npz': len(captures), 'case_b_pairs_saved': case_b_count,
                       'previous_package_unique_files_verified': len(legacy_unique)},
            'files': records,
            'manifest_scope': 'Source payload entries only; PACKAGE_MANIFEST.json and TRANSFER_CHECK.json are generated package metadata.',
            'excluded_inputs': 'Model checkpoints, feature/pocket LMDB stores, runtime model snapshots and full Conda environment.'}
        manifest_bytes = encode(manifest)
        (DOCS / 'PACKAGE_MANIFEST.json').write_bytes(manifest_bytes)
        archive.writestr(STEM + '/PACKAGE_MANIFEST.json', manifest_bytes)

    expected = dict(records)
    expected['PACKAGE_MANIFEST.json'] = {'bytes': len(manifest_bytes),
                                         'sha256': hashlib.sha256(manifest_bytes).hexdigest()}
    verify_archive(partial, expected)
    check = {
        'status': 'passed', 'source_inference_gate': 'passed',
        'source_predictions_sha256': manifest['source_predictions_sha256'],
        'source_payload_files': len(records), 'verified_files_before_check_record': len(expected),
        'final_archive_entries': len(expected) + 1,
        'detail_npz_count': len(details), 'capture_npz_count': len(captures),
        'case_b_pairs_saved': case_b_count,
        'previous_three_package_payloads_all_present_and_byte_identical': True,
        'current_result_directory_fully_included': True,
        'core_sections_B_C_lambda_E_present': True,
        'root_core_copies_byte_identical': True,
        'case_a_audits_included': True,
        'verification': 'Every payload entry and the manifest was read to EOF, validated by ZIP CRC, source byte length and SHA256. The subsequently appended check record was read back and matched byte for byte.'}
    check_bytes = encode(check)
    with zipfile.ZipFile(partial, 'a', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr(STEM + '/TRANSFER_CHECK.json', check_bytes)
    with zipfile.ZipFile(partial) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) == len(expected) + 1, 'final ZIP inventory differs')
        require(set(names) == {STEM + '/' + n for n in expected} | {STEM + '/TRANSFER_CHECK.json'},
                'final ZIP entries differ')
        require(archive.read(STEM + '/TRANSFER_CHECK.json') == check_bytes, 'check record differs')
    (DOCS / 'TRANSFER_CHECK.json').write_bytes(check_bytes)
    partial.replace(target)
    archive_digest = sha(target)
    checksum = ROOT / 'handoff' / (STEM + '_SHA256SUMS.txt')
    checksum.write_text(archive_digest + '  ' + target.name + '\n', encoding='ascii')
    receipt = {'archive': str(target.relative_to(ROOT)), 'bytes': target.stat().st_size,
               'sha256': archive_digest, 'archive_entries': check['final_archive_entries'],
               'verification': 'passed', 'stage1_status': status['status']}
    (DOCS / 'ARCHIVE_RECEIPT.json').write_bytes(encode(receipt))
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main()
