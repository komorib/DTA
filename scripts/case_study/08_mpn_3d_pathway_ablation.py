"""The two requested Stage 1C conditions; reuse the sealed six-condition baseline."""
import time
from supplement_common import *


def main():
    import torch
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '7' and torch.cuda.is_available(), 'run on agreed GPU 7')
    initialize()
    check = read(SUPPLEMENT / 'cpu_intervention_check.json')
    require(check['status']=='passed' and check['code_sha256']['supplement_common.py']==sha(Path(__file__).with_name('supplement_common.py')), 'CPU-validated intervention code required')
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    identity = run_identity('08_mpn_3d_pathway_ablation.py')
    identity_path = SUPPLEMENT / 'pathway_run_identity.json'
    if identity_path.exists():
        require(read(identity_path)==identity, 'pathway resume code/inputs changed')
    else:
        write(identity_path, identity)
    original = pd.read_parquet(CAUSAL / 'causal_pathway_preds.parquet').set_index('pdb_id')
    model, data, loader, mean, std = setup()
    model.to('cuda:0').eval().requires_grad_(False)
    before, started = state_digest(model), time.monotonic()
    directory = SUPPLEMENT / 'pathway_shards'
    directory.mkdir(exist_ok=True)
    frames = []
    try:
        for index, native in enumerate(loader):
            selected = [(i,pdb(k)) for i,k in enumerate(native['keys']) if pdb(k) in original.index]
            if not selected:
                continue
            batch = to_device(native, 'cuda:0')
            if not frames:
                intact = original_output(model,batch,mean,std)
                maximum = max(abs(float(intact[i])-float(original.loc[pid,'baseline_intact'])) for i,pid in selected)
                require(maximum<=1e-5, 'fresh original-batch sanity differs from sealed baseline')
            shard = directory / ('batch_%05d.parquet' % index)
            receipt = shard.with_suffix('.json')
            if shard.exists() and receipt.exists():
                record = read(receipt)
                require(record['identity_sha256']==sha(identity_path) and record['sha256']==sha(shard) and record['keys']==list(native['keys']), 'stale pathway shard')
                frame = pd.read_parquet(shard)
            else:
                frame = pd.DataFrame(dict(pdb_id=[pid for i,pid in selected]))
                for arm in NEW_ARMS:
                    with SupplementIntervention(model,arm):
                        predictions = original_output(model,batch,mean,std)
                    frame[arm] = [float(predictions[i]) for i,pid in selected]
                require(np.isfinite(frame[list(NEW_ARMS)].to_numpy()).all(), 'nonfinite perturbed predictions')
                frame.to_parquet(shard,index=False)
                write(receipt,dict(sha256=sha(shard),identity_sha256=sha(identity_path),keys=list(native['keys'])))
            require(frame.pdb_id.tolist()==[pid for i,pid in selected], 'pathway shard order differs')
            frames.append(frame)
            if index%50==0:
                print(json.dumps(dict(native_batches=index+1,completed=sum(len(f) for f in frames),conditions=NEW_ARMS)),flush=True)
        new = pd.concat(frames).set_index('pdb_id')
        require(new.index.is_unique and set(new.index)==set(original.index), 'new pathway cohort differs')
        result = original.join(new).reset_index()
        result.to_parquet(SUPPLEMENT/'pathway_predictions_v2.parquet',index=False)
        result.to_csv(SUPPLEMENT/'pathway_predictions_v2.csv',index=False)
        similarities = pd.read_parquet(CAUSAL/'actual_train_similarities.parquet')
        stats = new_statistics(result.merge(similarities,on='pdb_id',validate='one_to_one'))
        require(dict(stats.groupby('subset').N.first())==dict(all_common_test=4291,protein_lt040=1234,ligand_lt040=2590,both_lt040=723),'OOD counts differ')
        combined = pd.concat([pd.read_csv(CAUSAL/'causal_pathway_metrics.csv'),stats],ignore_index=True)
        combined.to_csv(SUPPLEMENT/'pathway_ablation_v2.csv',index=False)
        rows=[]
        for pid in CASES:
            r=result.set_index('pdb_id').loc[pid]
            for arm in NEW_ARMS:
                rows.append(dict(pdb_id=pid,condition=arm,y_true=float(r.y_true),y_pred=float(r[arm]),absolute_error=abs(float(r[arm]-r.y_true)),absolute_error_change=abs(float(r[arm]-r.y_true))-abs(float(r.baseline_intact-r.y_true))))
        pd.DataFrame(rows).to_csv(SUPPLEMENT/'case_new_pathway_predictions.csv',index=False)
        require(state_digest(model)==before, 'frozen model state changed')
        verify_inputs()
        write(SUPPLEMENT/'pathway_complete.json',dict(status='passed',N=4291,new_conditions=NEW_ARMS,scope=NEW_SCOPE,
            prediction_sha256=sha(SUPPLEMENT/'pathway_predictions_v2.parquet'),statistics_sha256=sha(SUPPLEMENT/'pathway_ablation_v2.csv'),
            model_state_unchanged=True,sealed_inputs_unchanged=True,wall_seconds=time.monotonic()-started,**identity))
        print('Stage 1C two-condition pathway inference complete',flush=True)
    finally:
        close_data(data,loader)


if __name__=='__main__': main()
