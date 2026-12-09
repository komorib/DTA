"""Every pocket residue of the fixed affinity-stratified N=100 cohort."""
import time
from supplement_common import *


def main():
    import torch
    from sklearn.metrics import roc_auc_score
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='7' and torch.cuda.is_available(), 'run on agreed GPU 7')
    initialize()
    check=read(SUPPLEMENT/'cpu_intervention_check.json')
    require(check['status']=='passed' and check['code_sha256']['supplement_common.py']==sha(Path(__file__).with_name('supplement_common.py')), 'CPU intervention check required')
    audit=read(SUPPLEMENT/'sampling_audit.json')
    require(audit['sample_sha256']==sha(SUPPLEMENT/'cohort_sample_100.csv') and audit['labels_sha256']==sha(SUPPLEMENT/'cohort_residue_labels.parquet'),'cohort changed')
    labels=pd.read_parquet(SUPPLEMENT/'cohort_residue_labels.parquet')
    sample=pd.read_csv(SUPPLEMENT/'cohort_sample_100.csv')
    reference=pd.read_parquet(CAUSAL/'causal_pathway_preds.parquet').set_index('pdb_id')
    identity=dict(sample_sha256=audit['sample_sha256'],**run_identity('09_cohort_occlusion_100.py'))
    identity_path=SUPPLEMENT/'cohort_run_identity.json'
    if identity_path.exists(): require(read(identity_path)==identity,'cohort resume inputs/code changed')
    else: write(identity_path,identity)
    torch.set_num_threads(min(8,os.cpu_count() or 1))
    model,data,loader,mean,std=setup()
    model.to('cuda:0').eval().requires_grad_(False)
    before,started=state_digest(model),time.monotonic()
    directory=SUPPLEMENT/'cohort_shards';directory.mkdir(exist_ok=True)
    summaries,all_rows=[],[]
    try:
        for number,record in enumerate(sample.itertuples(index=False),1):
            pid=record.pdb_id
            original=original_case_batch(data,loader,pid)
            row=list(original['keys']).index(pid+'_protein')
            batch=to_device(original,'cuda:0')
            metadata=labels[labels.pdb_id.eq(pid)].sort_values('pocket_index')
            valid=torch.nonzero(batch['pocket_mask'][row],as_tuple=False).flatten().cpu().numpy()
            require(np.array_equal(valid,metadata.pocket_index.to_numpy()),'cohort pocket order differs: '+pid)
            require(np.array_equal(batch['pocket_chain'][row,valid].cpu().numpy(),metadata.pocket_chain_index.to_numpy()) and np.array_equal(batch['pocket_position'][row,valid].cpu().numpy(),metadata.pocket_sequence_position.to_numpy()),'cohort label mapping differs')
            intact=float(original_output(model,batch,mean,std)[row])
            require(abs(intact-float(reference.loc[pid,'baseline_intact']))<=1e-5,'cohort intact batch prediction differs: '+pid)
            shard=directory/(pid+'.csv');receipt=directory/(pid+'.json')
            if shard.exists() and receipt.exists():
                saved=read(receipt)
                require(saved['identity_sha256']==sha(identity_path) and saved['sha256']==sha(shard) and saved['baseline_intact']==intact,'stale cohort shard')
                frame=pd.read_csv(shard)
            else:
                rows=[]
                for residue in valid:
                    changed=occluded_batch(batch,row,int(residue),OCCLUSIONS[1])
                    value=float(original_output(model,changed,mean,std)[row])
                    require(np.isfinite(value),'nonfinite cohort prediction')
                    rows.append(dict(pdb_id=pid,pocket_index=int(residue),y_intact=intact,y_occluded=value,delta_y=intact-value,abs_delta_y=abs(intact-value)))
                frame=pd.DataFrame(rows).merge(metadata,on=['pdb_id','pocket_index'],validate='one_to_one')
                frame.to_csv(shard,index=False)
                write(receipt,dict(identity_sha256=sha(identity_path),sha256=sha(shard),baseline_intact=intact))
            require(len(frame)==len(valid),'incomplete cohort residue coverage')
            truth=frame.has_geometric_interaction.astype(str).str.lower().eq('true')
            require(truth.any() and not truth.all(),'degenerate cohort contact labels')
            ranked=frame.sort_values(['abs_delta_y','pocket_index'],ascending=[False,True])
            summary=dict(pdb_id=pid,affinity_decile=int(record.affinity_decile),y_true=float(record.y_true),y_intact=intact,
                pocket_residues=len(valid),interaction_residues=int(truth.sum()),random_expected_fraction=float(truth.mean()),AUROC=float(roc_auc_score(truth,frame.abs_delta_y)))
            for k in (5,10):
                top=ranked.head(k)
                hits=int(top.has_geometric_interaction.astype(str).str.lower().eq('true').sum())
                summary.update({'top%d_n'%k:len(top),'top%d_hits'%k:hits,'top%d_hit_fraction'%k:hits/len(top),
                    'top%d_boundary_tied'%k:bool(len(ranked)>k and ranked.iloc[k-1].abs_delta_y==ranked.iloc[k].abs_delta_y)})
            summary['EF_at5']=summary['top5_hit_fraction']/summary['random_expected_fraction']
            summaries.append(summary);all_rows.append(frame)
            print(json.dumps(dict(completed=number,total=100,pdb_id=pid,residues=len(valid))),flush=True)
        result=pd.DataFrame(summaries)
        result.to_csv(SUPPLEMENT/'cohort_occlusion_100.csv',index=False)
        pd.concat(all_rows,ignore_index=True).to_parquet(SUPPLEMENT/'cohort_residue_occlusion.parquet',index=False)
        write(SUPPLEMENT/'cohort_occlusion_summary.json',cohort_statistics(result))
        require(state_digest(model)==before,'frozen model state changed')
        verify_inputs()
        write(SUPPLEMENT/'cohort_complete.json',dict(status='passed',N=100,residue_interventions=sum(len(f) for f in all_rows),
            result_sha256=sha(SUPPLEMENT/'cohort_occlusion_100.csv'),summary_sha256=sha(SUPPLEMENT/'cohort_occlusion_summary.json'),
            model_state_unchanged=True,sealed_inputs_unchanged=True,wall_seconds=time.monotonic()-started,**identity))
        print('All 100 cohort complexes complete',flush=True)
    finally: close_data(data,loader)


if __name__=='__main__': main()
