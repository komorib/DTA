"""One compact results-only package, including earlier formal results and new previews."""
import zipfile
from supplement_common import *


def main():
    initialize()
    status=read(SUPPLEMENT/'stage1c_status.json')
    require(status['status']=='complete' and status['feedback_sha256']==sha(SUPPLEMENT/'FEEDBACK_FOR_WRITING_V3.md'),'complete Stage 1C required')
    base=CAUSAL/'transfer/LP_PDBBind_case_study_RESULTS_ONLY_20261209.zip'
    expected=(base.with_name(base.stem+'_SHA256SUMS.txt')).read_text(encoding='ascii').split()[0]
    require(sha(base)==expected,'earlier compact result package changed')
    stem='LP_PDBBind_case_study_STAGE1C_RESULTS_ONLY_20261209'
    destination=SUPPLEMENT/'transfer';destination.mkdir(exist_ok=True)
    target=destination/(stem+'.zip');partial=target.with_suffix('.zip.partial')
    files={str(p.relative_to(SUPPLEMENT)):p for p in SUPPLEMENT.glob('*.csv')}
    for name in ['pathway_predictions_v2.parquet','cohort_residue_occlusion.parquet','cohort_occlusion_summary.json',
        'sampling_audit.json','preview_manifest.json','preview_ligand_mcs.json','pathway_complete.json','cohort_complete.json','stage1c_status.json']:
        files[name]=SUPPLEMENT/name
    for p in sorted((SUPPLEMENT/'previews').iterdir()):
        if p.suffix in ('.png','.pdf','.pml'):files[str(p.relative_to(SUPPLEMENT))]=p
    records={}
    with zipfile.ZipFile(base) as previous,zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for info in previous.infolist():
            name=info.filename.split('/',1)[1]
            if name in ('README.md','MANIFEST.json'):continue
            data=previous.read(info)
            archive.writestr(stem+'/'+name,data)
            records[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        for name,p in sorted(files.items()):
            data=p.read_bytes();key='stage1c/'+name
            archive.writestr(stem+'/'+key,data)
            records[key]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        data=(SUPPLEMENT/'FEEDBACK_FOR_WRITING_V3.md').read_bytes()
        archive.writestr(stem+'/FEEDBACK_FOR_WRITING_V3.md',data)
        records['FEEDBACK_FOR_WRITING_V3.md']=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        readme=('Stage 1 + Stage 1B + Stage 1C formal results only.\n'
            'Start with FEEDBACK_FOR_WRITING_V3.md; all five 300-DPI PNG/vector PDF previews and two portable PyMOL scripts are in stage1c/previews/.\n'
            'Includes complete prediction/statistical/residue result tables. No inference caches, intermediate tensors, model weights or training inputs.\n').encode('utf-8')
        archive.writestr(stem+'/README.md',readme)
        records['README.md']=dict(bytes=len(readme),sha256=hashlib.sha256(readme).hexdigest())
        manifest=(json.dumps(dict(status='complete',files=records,stage1c=status),sort_keys=True,indent=2)+'\n').encode()
        archive.writestr(stem+'/MANIFEST.json',manifest)
    with zipfile.ZipFile(partial) as archive:
        require(archive.testzip() is None,'results ZIP CRC failure')
        require(len(archive.namelist())==len(set(archive.namelist()))==len(records)+1,'result package inventory differs')
        for name,record in records.items():
            data=archive.read(stem+'/'+name)
            require(len(data)==record['bytes'] and hashlib.sha256(data).hexdigest()==record['sha256'],'result file mismatch: '+name)
    partial.replace(target)
    digest=sha(target)
    target.with_name(stem+'_SHA256SUMS.txt').write_text(digest+'  '+target.name+'\n',encoding='ascii')
    write(destination/(stem+'_RECEIPT.json'),dict(status='passed',archive=str(target),bytes=target.stat().st_size,sha256=digest,entries=len(records)+1))
    print('COMPLETE RESULTS-ONLY DELIVERY: '+str(target),flush=True)


if __name__=='__main__':main()
