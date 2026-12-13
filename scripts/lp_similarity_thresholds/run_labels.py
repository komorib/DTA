"""Certify LP test similarity labels against the frozen model's actual train set."""
import concurrent.futures
import hashlib
import json
import math
import os
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import Bio
import parasail

from alignment import *

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/lp_pdbbind_similarity_thresholds_20261213'
MANIFEST=ROOT/'data/PDBbind_chain_esm_residue_DTA/lp_pdbbind'
PRED_DIR=ROOT/'.codex_runtime/early-kv-full-model-test-gpu7-20261117'
EXPECTED={
    'data/LP_PDBBind.csv':'121ca090fede90ec87b214ddae939f2c37803b2ab7b36be6933819b29216f93a',
    'data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/train_manifest.json':'def47b0307750099bcd8accc17ac5c6960d4d92ffc789daac2cadb10faf55213',
    'data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/test_manifest.json':'f8741d40837568c552ca0bd3725e0b079ba855d56d2a663c0bb95c4bc09c95b8',
    '.codex_runtime/early-kv-full-model-test-gpu7-20261117/test_predictions.npz':'66136961dca14d5a16b85d0096abd12861206bdfdf2c8e83b7aee98d5cc5ea46',
    'external_benchmarks/imported_index_20260721/index.pkl':'b89eeb580aa7727502be55fdb0222eac25b9f21a74488b6d1ef1f9fe674b112b'}
CHECKPOINT='f5ecc499732ad62503b73b64d1488b1aa19032c052208d33ee6db4c2dee437ad'


def read(path):return json.loads(Path(path).read_bytes())


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_suffix(path.suffix+'.partial')
    partial.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    partial.replace(path)


def key(k):return str(k).lower().replace('_protein','')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for name,expected in EXPECTED.items():
        assert digest(ROOT/name)==expected,'Frozen input changed: '+name
    summary=read(PRED_DIR/'summary.json')
    assert summary['checkpoint']['sha256']==CHECKPOINT
    assert digest(Path(summary['checkpoint']['path']))==CHECKPOINT
    assert summary['model_state_unchanged'] and not summary['test_used_for_selection']
    assert digest(Path(summary['training_plan']['path']))==summary['training_plan']['sha256']
    plan=read(summary['training_plan']['path'])
    assert plan['training_config']['manifests']['train']['sha256']==EXPECTED['data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/train_manifest.json']
    check=read(OUT/'alignment_check.json')
    assert check['status']=='passed'
    for name,expected in check['code_sha256'].items():assert digest(HERE/name)==expected
    data=pd.read_csv(ROOT/'data/LP_PDBBind.csv').set_index('Unnamed: 0')
    assert data.index.is_unique
    train_ids=sorted(key(s['lmdb_key']) for s in read(MANIFEST/'train_manifest.json')['samples'])
    test_ids=[key(s['lmdb_key']) for s in read(MANIFEST/'test_manifest.json')['samples']]
    raw_ids=sorted(data[data.new_split.eq('test')].index)
    assert len(train_ids)==len(set(train_ids))==11037
    assert len(test_ids)==len(set(test_ids))==4751 and len(raw_ids)==4860
    assert data.loc[train_ids,'new_split'].eq('train').all() and set(test_ids)<=set(raw_ids)
    with np.load(PRED_DIR/'test_predictions.npz',allow_pickle=False) as a:
        pred_ids=[key(k) for k in a['keys']]
        assert pred_ids==test_ids and np.isfinite(a['predictions']).all()
        assert np.allclose(a['labels'],data.loc[test_ids,'value'],rtol=0,atol=1e-5)
    train_sequences={p:sanitize(data.loc[p,'seq']) for p in train_ids}
    query_sequences={p:sanitize(data.loc[p,'seq']) for p in raw_ids}
    assert all(train_sequences.values()) and all(query_sequences.values())
    train_representatives={}
    for p,s in train_sequences.items():train_representatives.setdefault(s,p)
    entries=sorted((p,s) for s,p in train_representatives.items())
    queries=defaultdict(list)
    for p,s in query_sequences.items():queries[s].append(p)
    assert len(entries)==7493 and len(queries)==2633
    # A prior local-alignment witness is used only to ORDER exact global checks.
    # No prior similarity number is reused, and no candidate is dropped by it.
    hints=ROOT/'results/case_study/stage1b_causal/actual_train_similarities.parquet'
    preferred=defaultdict(list)
    if hints.exists():
        for r in pd.read_parquet(hints).itertuples(index=False):
            p=str(r.pdb_id);w=str(r.protein_witness_train_pdb_id)
            if p in query_sequences and w in train_sequences:
                representative=train_representatives[train_sequences[w]]
                preferred[query_sequences[p]].append(representative)
    code={n:digest(HERE/n) for n in ['alignment.py','firstpath.c','run_labels.py']}
    signature=dict(inputs=EXPECTED,checkpoint_sha256=CHECKPOINT,code_sha256=code,
        biopython=Bio.__version__,parasail=parasail.__version__,
        ordering_hints_sha256=digest(hints) if hints.exists() else None)
    signature_hash=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    identity=OUT/'label_run_identity.json'
    if identity.exists():assert read(identity)==signature,'Resume code/inputs changed'
    else:write(identity,signature)
    official='https://github.com/THGLab/LP-PDBBind/blob/543d8acdc203f2d22dab0f6acc385686bc417804/'
    write(OUT/'protocol.json',dict(threshold_percent=list(THRESHOLDS),comparison='<=',
        training_reference='The fixed existing Full checkpoint actual train manifest; historical LP split.',
        protein_similarity='First optimal Needleman-Wunsch global alignment; BLOSUM62; gap open -10, extend -0.5; exact matches / aligned length including gaps.',
        direction='test sequence first, train sequence second; Biopython 1.79 first-optimal tie convention',
        normalization="Remove ':' chain separators; map non-BLOSUM62 characters to X, as in official cross-category code.",
        labels='Maximum similarity to all 11037 actual train samples is <= threshold; four cumulative nested subsets.',
        ligand='Keep historical LP split membership and its original ligand rule (Morgan/Dice <0.99); no new ligand threshold or split cleanup.',
        current_official_update='The 2026-12-13 removal of train/val samples is documented but is not substituted for the frozen checkpoint training set.',
        exact_computation='Deduplicate normalized sequences; exact AA-composition upper bounds; SIMD global score max_A(10*matches-3*aligned_length)<=0 certifies every alignment identity<=0.30; otherwise official first-path C kernel. A verified identity>0.45 can stop since it excludes all four subsets.',
        bound_output='Continuous maxima are reported only when exact; other rows explicitly provide certified lower/upper bounds. All four membership labels are exact.',
        source_urls=[official+'dataset_creation/calc_similarities.ipynb',official+'dataset_creation/create_splitting.ipynb',official+'dataset_creation/filter_cross_category_leakage.py'],
        model_inference='Reuse sealed Full predictions; no training or GPU inference.',**signature))
    missing_keys=read(MANIFEST/'split_summary.json')['missing_lmdb_keys']['test']
    missing_lmdb={key(p) for p in missing_keys}
    absent=set(raw_ids)-set(test_ids)
    assert len(absent)==109 and len(absent&missing_lmdb)==34
    with (ROOT/'external_benchmarks/imported_index_20260721/index.pkl').open('rb') as handle:
        imported=pickle.load(handle)
    imported_test={key(r['lmdb_key']) for r in imported if r['split']=='test'}
    assert len(imported_test)==4785 and set(raw_ids)-imported_test==absent-missing_lmdb
    assert imported_test-set(test_ids)==missing_lmdb
    write(OUT/'input_audit.json',dict(status='passed',raw_train=int(data.new_split.eq('train').sum()),
        actual_train=len(train_ids),unique_train_sequences=len(entries),raw_test=len(raw_ids),
        model_test=len(test_ids),unique_query_sequences=len(queries),
        no_prediction=109,no_prediction_missing_lmdb=34,no_prediction_not_in_imported_index=75,
        missing_reason_note='75 raw test entries absent from the pre-existing imported index; their original per-entry exclusion cause was not recovered. 34 further entries are listed as missing LMDB keys.',
        checkpoint_sha256=CHECKPOINT,source_prediction_sha256=EXPECTED[str((PRED_DIR/'test_predictions.npz').relative_to(ROOT))],
        inputs_unchanged=True,training_reference_unchanged=True,signature=signature))
    engine=AlignmentEngine(compile_kernel(OUT/'runtime'))
    reference=TrainingReference(entries,engine)
    shards=OUT/'label_shards';shards.mkdir(exist_ok=True)
    results={};started=time.monotonic()
    # Background CPU work yields scheduling priority to existing lab jobs.
    try:os.nice(5)
    except OSError:pass
    def one(query):
        qhash=hashlib.sha256(query.encode()).hexdigest();path=shards/(qhash+'.json')
        if path.exists():
            result=read(path)
            assert result['signature_sha256']==signature_hash and result['query_sha256']==qhash
        else:
            result=classify(query,reference,engine,preferred[query])
            result.update(signature_sha256=signature_hash,query_sha256=qhash)
            write(path,result)
        return query,result
    cores=len(os.sched_getaffinity(0));process=psutil.Process()
    host=psutil.cpu_percent(interval=.3);process.cpu_percent(None)
    capacity=max(1,min(cores,int(math.floor(cores*(1-host/100)))))
    last_probe=time.monotonic()
    last_log=0.;worker_max=1
    # Prefer short queries to produce useful results early; every query is run.
    todo=iter(sorted(queries,key=lambda q:(q not in reference.index,len(q),q)))
    exhausted=False;pending={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=cores) as pool:
        while pending or not exhausted:
            if time.monotonic()-last_probe>=2:
                host=psutil.cpu_percent(None);own=process.cpu_percent(None)/100
                capacity=max(1,min(cores,int(math.floor(cores*(1-host/100)+own))))
                last_probe=time.monotonic()
            worker_max=max(worker_max,capacity)
            while len(pending)<capacity and not exhausted:
                q=next(todo,None)
                if q is None:exhausted=True;break
                pending[pool.submit(one,q)]=q
            done,_=concurrent.futures.wait(pending,timeout=2,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                pending.pop(future);q,result=future.result();results[q]=result
            now=time.monotonic()
            if now-last_log>=30 or len(results)==len(queries):
                snapshot=dict(completed_unique_sequences=len(results),total_unique_sequences=len(queries),
                    completed_test_samples=sum(len(queries[q]) for q in results),active=len(pending),
                    adaptive_worker_capacity=capacity,host_cpu_percent=host,elapsed_seconds=now-started)
                write(OUT/'progress.json',snapshot);print(json.dumps(snapshot),flush=True);last_log=now
    test_set=set(test_ids);rows=[]
    for p in raw_ids:
        q=query_sequences[p];r=results[q]
        row=dict(pdb_id=p,sequence_sha256=r['query_sha256'],sequence_length=len(q),
            **{k:r[k] for k in ['identity_lower_bound','identity_upper_bound','max_identity_exact','similarity_status',
                               'witness_train_pdb_id','witness_matches','witness_alignment_length']},
            **{f'le_{t}':r[f'le_{t}'] for t in THRESHOLDS},prediction_available=p in test_set,
            prediction_exclusion_reason='' if p in test_set else ('missing_lmdb' if p in missing_lmdb else 'absent_from_imported_index_original_reason_unavailable'))
        assert all(not row[f'le_{a}'] or row[f'le_{b}'] for a,b in zip(THRESHOLDS,THRESHOLDS[1:]))
        rows.append(row)
    output=OUT/'test_similarity_labels.csv';pd.DataFrame(rows).to_csv(output,index=False)
    for name,expected in EXPECTED.items():assert digest(ROOT/name)==expected
    write(OUT/'label_complete.json',dict(status='passed',labels_sha256=digest(output),raw_test=4860,
        model_test=4751,unique_query_sequences=len(queries),unique_train_sequences=len(entries),
        signature_sha256=signature_hash,wall_seconds=time.monotonic()-started,
        maximum_adaptive_worker_capacity=worker_max,
        official_alignments=sum(r['official_alignments'] for r in results.values()),
        threshold_bound_alignments=sum(r['threshold_bound_alignments'] for r in results.values()),
        threshold_bound_pruned=sum(r['threshold_bound_pruned'] for r in results.values()),
        length_composition_pruned=sum(r['length_composition_pruned'] for r in results.values()),
        membership_certificates_exact=True,inputs_unchanged=True,checkpoint_sha256=CHECKPOINT))
    print('All 4860 original test samples have certified similarity labels',flush=True)


if __name__=='__main__':main()
