"""Package the existing Stage-1 results; no inference or analysis is executed."""
import hashlib
import importlib.metadata
import platform
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

from common import *

STEM = 'LP_PDBBind_case_study_20261208'
SOURCE_COMMIT = '7a33a8c61d8e491843cb99e645e6d18b11dbfaa9'


def describe(path):
    return {'bytes':path.stat().st_size, 'sha256':sha(path)}


def verify_archive(path, expected):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names)==len(set(names))==len(expected), 'duplicate/missing archive entries: '+path.name)
        require(set(names)=={STEM+'/'+name for name in expected}, 'archive inventory changed: '+path.name)
        for name, record in expected.items():
            info = archive.getinfo(STEM+'/'+name)
            require(info.file_size==record['bytes'], 'archive size mismatch: '+name)
            digest = hashlib.sha256()
            with archive.open(info) as reader:
                for block in iter(lambda:reader.read(2**20),b''):
                    digest.update(block)
            require(digest.hexdigest()==record['sha256'], 'archive content mismatch: '+name)
    return {'status':'passed', 'verified_files':len(expected), **describe(path)}


def write_archive(target, sources, compression):
    require(not target.exists(), 'archive already exists; keep the previous snapshot: '+str(target))
    partial = target.with_suffix(target.suffix+'.partial')
    require(not partial.exists(), 'unfinished archive already exists: '+str(partial))
    records = {}
    with zipfile.ZipFile(partial,'w',compression=compression,compresslevel=6 if compression==zipfile.ZIP_DEFLATED else None) as archive:
        for name, source in sorted(sources.items()):
            info = zipfile.ZipInfo.from_file(str(source),arcname=STEM+'/'+name)
            info.compress_type = compression
            digest, count = hashlib.sha256(), 0
            with source.open('rb') as reader, archive.open(info,'w',force_zip64=True) as writer:
                for block in iter(lambda:reader.read(2**20),b''):
                    writer.write(block)
                    digest.update(block)
                    count += len(block)
            records[name] = {'bytes':count, 'sha256':digest.hexdigest()}
    check = verify_archive(partial,records)
    partial.replace(target)
    print('Verified %s: %d files, %.2f MiB' % (target.name,len(records),check['bytes']/2**20),flush=True)
    return records, check


def main():
    inference = require_inference()
    selection, status = read(OUT/'case_selection.json'), read(OUT/'stage1_status.json')
    require(status['feedback_sha256']==sha(OUT/'FEEDBACK_FOR_WRITING.md'), 'feedback and status differ')
    docs = ROOT/'handoff/case_study_stage1_20261208'
    destination = ROOT/'handoff'
    for name in ('README_TRANSFER.md','CONTINUE_IN_NEW_CHAT.md'):
        require((docs/name).exists(), 'missing handoff document: '+name)
    environment = {'python':sys.version, 'platform':platform.platform(), 'packages':{}}
    for package in ('numpy','pandas','scipy','scikit-learn','pyarrow','rdkit','rdkit-pypi','biopython','matplotlib','Pillow','lmdb','torch'):
        try:
            environment['packages'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            environment['packages'][package] = None
    write(docs/'ENVIRONMENT_SNAPSHOT.json',environment)

    # Keep the project-relative paths so the two existing CPU plotting/report
    # entry points can consume the same sealed files after unpacking.
    core = {name:ROOT/name for name in ('CASE_STUDY_PLAN.md','AGENTS.md','data/LP_PDBBind.csv','test_complex_coldness (1).csv')}
    for split in ('train','valid','test'):
        path = MANIFEST.with_name(split+'_manifest.json')
        core[str(path.relative_to(ROOT))] = path
    for path in (ROOT/'scripts/case_study').iterdir():
        if path.is_file() and path.suffix in ('.py','.sh','.md'):
            core[str(path.relative_to(ROOT))] = path
    for path in OUT.iterdir():
        if path.is_file():
            core[str(path.relative_to(ROOT))] = path
    for path in (OUT/'previews').iterdir():
        if path.is_file():
            core[str(path.relative_to(ROOT))] = path
    cb = pd.read_csv(OUT/'case_b_candidates.csv')
    candidate_ids = set(cb.pdb_A)|set(cb.pdb_B)
    ca = pd.read_csv(OUT/'case_a_candidates.csv')
    candidate_ids.update(ca.pdb_id)
    for pid in sorted(candidate_ids):
        path = OUT/'detailed_npz'/(pid+'.npz')
        core[str(path.relative_to(ROOT))] = path
    for model in ('full','1d','3d'):
        for name in ('predictions.npz','complete.json'):
            path = OUT/'inference'/model/name
            core[str(path.relative_to(ROOT))] = path
    for name in ('README_TRANSFER.md','CONTINUE_IN_NEW_CHAT.md','ENVIRONMENT_SNAPSHOT.json'):
        core[name] = docs/name
    details = {str(p.relative_to(ROOT)):p for p in (OUT/'detailed_npz').glob('*.npz')}
    captures = {str(p.relative_to(ROOT)):p for model in ('full','3d')
                for p in (OUT/'inference'/model).glob('*.npz') if p.name!='predictions.npz'}
    require(len(details)==4291 and len(captures)==8582, 'full attention array coverage is incomplete')
    require(all(p.is_file() for p in core.values()), 'missing core package input')
    arrays = {'details':details,'captures':captures}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {group:pool.submit(write_archive,destination/(STEM+'_'+group+'.zip'),sources,zipfile.ZIP_STORED)
                   for group,sources in arrays.items()}
        packed = {group:future.result() for group,future in futures.items()}
    core_records = {name:describe(path) for name,path in sorted(core.items())}
    payload = {'core':core_records, **{group:result[0] for group,result in packed.items()}}
    # A few selected arrays are present in both main and detailed packages.
    # Their bytes must agree when the packages are merged on extraction.
    for group in ('details','captures'):
        for name in set(core_records)&set(payload[group]):
            require(core_records[name]==payload[group][name], 'overlapping package entries differ: '+name)
    manifest = {'date':'2026-12-08','source_results_commit':SOURCE_COMMIT,
                'source_workspace':str(ROOT),'repository':'git@github.com:komorib/DTA.git',
                'branch':'results/experiment-archive-20261120','stage1_status':status,
                'inference_metrics':inference['metrics'],'hit_counts':selection['hit_counts'],
                'selected_candidate_complexes':sorted(candidate_ids),
                'payload':payload,'array_archives':{group:{'filename':STEM+'_'+group+'.zip',**result[1]} for group,result in packed.items()},
                'excluded':'Model checkpoints, feature LMDB stores, raw structure stores, runtime model snapshots and full Conda environment.',
                'manifest_scope':'Per-file inventory excludes PACKAGE_MANIFEST.json itself; its bytes are also verified in the archive integrity check.'}
    write(docs/'PACKAGE_MANIFEST.json',manifest)
    core['PACKAGE_MANIFEST.json'] = docs/'PACKAGE_MANIFEST.json'
    expected_core = dict(core_records, **{'PACKAGE_MANIFEST.json':describe(docs/'PACKAGE_MANIFEST.json')})
    actual_core, core_check = write_archive(destination/(STEM+'.zip'),core,zipfile.ZIP_DEFLATED)
    require(actual_core==expected_core, 'source files changed during main-package creation')
    checks = {STEM+'.zip':core_check, **{STEM+'_'+group+'.zip':result[1] for group,result in packed.items()}}
    checksum_path = destination/(STEM+'_SHA256SUMS.txt')
    checksum_path.write_text(''.join(v['sha256']+'  '+name+'\n' for name,v in sorted(checks.items())))
    write(docs/'TRANSFER_CHECK.json',{'status':'passed','source_inference_gate':'passed',
        'source_predictions_sha256':sha(OUT/'all_test_predictions.parquet'),
        'case_a_saved':len(ca),'case_b_saved':len(cb),'detail_npz_count':len(details),'capture_npz_count':len(captures),
        'verification':'Every archive entry was read to completion (ZIP CRC) and matched to its source SHA-256 and byte length.',
        'archives':checks,'checksum_file':str(checksum_path.relative_to(ROOT))})
    print('Transfer packages complete; original Stage-1 outputs were not modified.',flush=True)


if __name__=='__main__':
    main()
