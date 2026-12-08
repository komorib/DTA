"""One complete Stage 1 + Stage 1B delivery, after every Stage 1B requirement passes."""
import fcntl
import importlib.metadata
import zipfile

from causal_common import *

STEM = 'LP_PDBBind_case_study_STAGE1B_ALL_COMPLETED_20261208'
BASE = ROOT / 'handoff/LP_PDBBind_case_study_ALL_COMPLETED_20261208.zip'
BLOCK = 2 ** 20


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def source_files():
    files = {}
    excluded = {'stage1b_package_manifest.json', 'stage1b_package_check.json', 'archive_receipt.json'}
    for path in sorted(CAUSAL.rglob('*')):
        if not path.is_file() or 'transfer' in path.relative_to(CAUSAL).parts:
            continue
        if path.name in excluded or path.suffix in ('.lock', '.partial') or '__pycache__' in path.parts:
            continue
        files[str(path.relative_to(ROOT))] = path
    names = ['causal_common.py', 'prepare_stage1b_cpu.py', 'check_stage1b_cpu.py', 'check_stage1b_outputs.py',
             '06_causal_pathway_ablation.py', '07_case_causal_occlusion.py',
             '08_build_causal_feedback.py', 'package_stage1b.py', 'run_stage1b_gpu7.sh']
    for name in names:
        path = ROOT / 'scripts/case_study' / name
        files[str(path.relative_to(ROOT))] = path
    files['stage_1b_case_study_plan.md'] = ROOT / 'stage_1b_case_study_plan.md'
    for name in ('FEEDBACK_FOR_WRITING_V2.md', 'causal_pathway_preds.parquet',
                 'causal_pathway_metrics.csv', 'occlusion_summary.csv', 'README_STAGE1B.md'):
        files[name] = CAUSAL / name
    require(all(p.is_file() for p in files.values()), 'missing Stage 1B delivery input')
    return files


def record_stream(archive, name, reader, compression):
    info = zipfile.ZipInfo(STEM + '/' + name)
    info.compress_type = compression
    digest, count = hashlib.sha256(), 0
    with archive.open(info, 'w', force_zip64=True) as writer:
        for block in iter(lambda: reader.read(BLOCK), b''):
            writer.write(block)
            digest.update(block)
            count += len(block)
    return {'bytes': count, 'sha256': digest.hexdigest()}


def main():
    verify_seal()
    status = read(CAUSAL / 'stage1b_status.json')
    require(status['status'] == 'complete' and status['feedback_sha256'] == sha(CAUSAL / 'FEEDBACK_FOR_WRITING_V2.md'),
            'all Stage 1B experiments and report must complete before packaging')
    packages = {}
    for package in ('torch', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'biopython', 'rdkit', 'parasail', 'pyarrow'):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    write(CAUSAL / 'stage1b_environment.json', dict(packages=packages, checkpoint_sha256=CHECKPOINT_SHA256))
    receipt = read(ROOT / 'handoff/case_study_all_completed_20261208/ARCHIVE_RECEIPT.json')
    require(BASE.is_file() and BASE.stat().st_size == receipt['bytes'] and sha(BASE) == receipt['sha256'],
            'verified complete Stage 1 delivery is missing or changed')
    destination = CAUSAL / 'transfer'
    destination.mkdir(exist_ok=True)
    target = destination / (STEM + '.zip')
    sources = source_files()
    if target.exists():
        existing = read(CAUSAL / 'archive_receipt.json')
        require(existing['sha256'] == sha(target), 'existing Stage 1B delivery changed')
        manifest = read(CAUSAL / 'stage1b_package_manifest.json')
        require(set(sources) == set(manifest['stage1b_files']) and all(sha(p) == manifest['stage1b_files'][n]['sha256'] for n,p in sources.items()),
                'existing delivery is stale relative to current Stage 1B outputs')
        print('Verified existing complete delivery: ' + str(target), flush=True)
        return
    partial = target.with_suffix('.zip.partial')
    # Packaging has a dedicated lock; only an abandoned private partial is removed.
    if partial.exists():
        partial.unlink()
    records, new_records = {}, {}
    with zipfile.ZipFile(BASE) as base, zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        root = base.namelist()[0].split('/')[0]
        old_manifest = json.loads(base.read(root + '/PACKAGE_MANIFEST.json'))
        for index, info in enumerate(base.infolist(), 1):
            name = info.filename.split('/', 1)[1]
            require(name not in records, 'duplicate base payload')
            with base.open(info) as reader:
                record = record_stream(archive, name, reader, info.compress_type)
            if name in old_manifest['files']:
                require(record == old_manifest['files'][name], 'base payload hash differs: ' + name)
            records[name] = record
            if index % 4000 == 0:
                print('Merged %d prior delivery entries' % index, flush=True)
        for name, path in sorted(sources.items()):
            require(name not in records, 'Stage 1B would replace a sealed Stage 1 entry: ' + name)
            before = path.stat()
            with path.open('rb') as reader:
                record = record_stream(archive, name, reader, zipfile.ZIP_STORED if path.suffix == '.npz' else zipfile.ZIP_DEFLATED)
            after = path.stat()
            require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'source changed while packaging: ' + name)
            records[name] = new_records[name] = record
        manifest = dict(status='complete', experiment_status=status, prior_complete_archive_sha256=receipt['sha256'],
                        preserved_stage1_entries=len(base.infolist()), stage1b_files=new_records, all_payload_files=records,
                        scope='All prior Stage 1 deliverables plus every completed Stage 1B output and script; one merged directory.',
                        excluded='Model checkpoint, feature LMDB stores, runtime model snapshots and full Conda environment.')
        manifest_bytes = encoded(manifest)
        (CAUSAL / 'stage1b_package_manifest.json').write_bytes(manifest_bytes)
        archive.writestr(STEM + '/STAGE1B_PACKAGE_MANIFEST.json', manifest_bytes)
    expected = dict(records)
    expected['STAGE1B_PACKAGE_MANIFEST.json'] = dict(bytes=len(manifest_bytes), sha256=hashlib.sha256(manifest_bytes).hexdigest())
    with zipfile.ZipFile(partial) as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())) == len(expected), 'duplicate/missing archive entries')
        require(set(archive.namelist()) == {STEM + '/' + n for n in expected}, 'archive inventory differs')
        for index, (name, record) in enumerate(sorted(expected.items()), 1):
            digest, count = hashlib.sha256(), 0
            with archive.open(STEM + '/' + name) as reader:
                for block in iter(lambda: reader.read(BLOCK), b''):
                    digest.update(block)
                    count += len(block)
            require(count == record['bytes'] and digest.hexdigest() == record['sha256'], 'archive content mismatch: ' + name)
            if index % 4000 == 0:
                print('Verified %d / %d entries' % (index, len(expected)), flush=True)
    check = dict(status='passed', verified_payload_and_manifest_entries=len(expected),
                 final_archive_entries=len(expected)+1, all_prior_stage1_entries_preserved=True,
                 all_stage1b_outputs_included=True, root_v2_report_present=True,
                 verification='All payload files and manifest read to EOF; ZIP CRC, source byte lengths and SHA256 validated. Appended check record separately read back.')
    check_bytes = encoded(check)
    with zipfile.ZipFile(partial, 'a', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(STEM + '/STAGE1B_TRANSFER_CHECK.json', check_bytes)
    with zipfile.ZipFile(partial) as archive:
        require(archive.read(STEM + '/STAGE1B_TRANSFER_CHECK.json') == check_bytes, 'final check record differs')
    (CAUSAL / 'stage1b_package_check.json').write_bytes(check_bytes)
    partial.replace(target)
    archive_hash = sha(target)
    target.with_name(STEM + '_SHA256SUMS.txt').write_text(archive_hash + '  ' + target.name + '\n', encoding='ascii')
    write(CAUSAL / 'archive_receipt.json', dict(status='passed', archive=str(target), bytes=target.stat().st_size,
        sha256=archive_hash, entries=check['final_archive_entries']))
    print('COMPLETE SINGLE DELIVERY: ' + str(target), flush=True)


if __name__ == '__main__':
    CAUSAL.mkdir(parents=True, exist_ok=True)
    with (CAUSAL / 'packaging.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
