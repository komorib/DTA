"""Real frozen-checkpoint CPU diagnostics for the two new intervention scopes."""
from supplement_common import *


def main():
    import torch
    initialize()
    torch.set_num_threads(max(1,min(8,(os.cpu_count() or 1)-int(os.getloadavg()[0]))))
    model,data,loader,mean,std=setup()
    model.eval().requires_grad_(False)
    before=state_digest(model)
    native=original_case_batch(data,loader,'4gkh')
    batch=to_device(native,'cpu')
    def captured():
        result={}
        def encoder(module,args,output):
            for name in ('single','pair','pair_summary','interface_pair','interface_summary','ligand_summary'):
                result[name]=getattr(output,name).detach().clone()
        def memory(module,args,kwargs):
            result['K'],result['V']=args[1].detach().clone(),args[2].detach().clone()
            result['padding']=kwargs['key_padding_mask'].detach().clone()
        def attention(module,args,output): result['context']=output[0].detach().clone()
        handles=[model.msa_pair_encoder.register_forward_hook(encoder),
                 model.fullchain_attention.register_forward_pre_hook(memory,with_kwargs=True),
                 model.fullchain_attention.register_forward_hook(attention)]
        try: prediction=original_output(model,batch,mean,std,gpu=False)
        finally:
            for h in handles:h.remove()
        return prediction,result
    try:
        plain=original_output(model,batch,mean,std,gpu=False)
        baseline,base=captured()
        require(np.array_equal(plain,baseline),'observation hooks changed final CPU predictions')
        with SupplementIntervention(model,NEW_ARMS[0]):
            prediction,zero=captured()
        require(np.isfinite(prediction).all(),'nonfinite MPN-perturbed final output')
        for name in ('single','pair','pair_summary','K','V','padding'):
            require(torch.equal(base[name],zero[name]),'retained tensor changed: '+name)
        for name in ('interface_pair','interface_summary','ligand_summary'):
            require(torch.count_nonzero(zero[name]).item()==0,'MPN interface tensor not zero: '+name)
        with SupplementIntervention(model,NEW_ARMS[1]):
            prediction,memory=captured()
        require(np.isfinite(prediction).all(),'nonfinite no-memory final output')
        for name in ('single','pair','pair_summary','interface_pair','interface_summary','ligand_summary'):
            require(torch.equal(base[name],memory[name]),'memory intervention changed local MPN: '+name)
        require(all(torch.count_nonzero(memory[name]).item()==0 for name in ('K','V','context')),'no-memory context not zero')
        expected=torch.ones_like(memory['padding']);expected[:,0]=False
        require(torch.equal(memory['padding'],expected),'unsafe dummy memory mask')
        restored=original_output(model,batch,mean,std,gpu=False)
        require(np.array_equal(restored,plain),'hooks were not restored')
        require(state_digest(model)==before,'model state changed')
        fixture=pd.DataFrame(dict(pdb_id=['a','b','c','d'],y_true=[0.,0.,0.,0.],baseline_intact=[0.,0.,0.,0.],
            train_max_seq_id=[.39,.40,.39,.5],train_max_tanimoto=[.39,.39,.40,.5]))
        for arm in NEW_ARMS:fixture[arm]=.25
        stats=new_statistics(fixture)
        require(stats.fraction_shift_gt025.eq(0).all(),'prediction-shift threshold must be strict')
        require(stats[stats.subset.eq('both_lt040')].N.eq(1).all(),'OOD threshold must be strict')
        require(paired_p(np.zeros(100))==1.,'all-zero Wilcoxon handling differs')
        verify_inputs()
        write(SUPPLEMENT/'cpu_intervention_check.json',dict(status='passed',precision='CPU FP32 scope diagnostic; not a formal intervention result.',
            original_batch_keys=list(native['keys']),test_complex='4gkh',
            observation_prediction_equal=True,mpn_interface_features_zero=True,base_node_and_protein_pair_features_unchanged=True,
            full_memory_unchanged_for_mpn_intervention=True,local_mpn_unchanged_for_memory_intervention=True,
            no_memory_K_V_and_context_zero=True,no_empty_softmax=True,hook_restoration_exact=True,model_state_unchanged=True,
            statistical_boundary_checks=True,scope=NEW_SCOPE,**run_identity('check_stage1c_cpu.py')))
        print('PASS: actual frozen model, both intervention scopes, finite final outputs, restoration, state and statistics boundaries',flush=True)
    finally:close_data(data,loader)


if __name__=='__main__':main()
