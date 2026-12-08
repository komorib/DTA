"""Independent CPU geometry-attention check on the original 3MSL test batch."""
import importlib.util
import math
import os

from common import *
from audit_case_a import win_probability_auc


def main():
    require_inference()
    import torch
    from scipy.stats import spearmanr
    from hooks import AttentionCapture
    torch.set_num_threads(max(1,(os.cpu_count() or 1)-math.ceil(os.getloadavg()[0])))
    spec = importlib.util.spec_from_file_location('extract',Path(__file__).with_name('01_extract_backbone_interp.py'))
    extract = importlib.util.module_from_spec(spec);spec.loader.exec_module(extract)
    model, data, loader, mean, std = extract.full_setup()
    model.eval()
    pid = '3msl'
    target_index = data.keys.index(pid+'_protein')
    indices = next(list(i) for i in loader.batch_sampler if target_index in i)
    original = loader.collate_fn([data[i] for i in indices])
    batch = dict(original);batch.pop('labels')
    row = list(batch['keys']).index(pid+'_protein')
    with np.load(OUT/'detailed_npz'/(pid+'.npz'),allow_pickle=False) as saved:
        arrays = {k:saved[k] for k in saved.files}
    npocket, nligand = len(arrays['pocket_chain_index']),len(arrays['ligand_atomic_number'])
    require(np.array_equal(batch['pocket_chain'][row,:npocket].numpy(),arrays['pocket_chain_index']), 'actual model residue chain order differs')
    require(np.array_equal(batch['pocket_position'][row,:npocket].numpy(),arrays['pocket_sequence_position']), 'actual model residue sequence order differs')
    require(np.array_equal(batch['ligand_categorical'][row,:nligand,0].numpy(),arrays['ligand_atomic_number']), 'actual model ligand atom order differs')
    require(np.allclose(batch['ligand_coords'][row,:nligand].numpy(),arrays['ligand_coords'],rtol=0,atol=.02), 'actual model ligand coordinates differ')
    require(np.allclose(batch['residue_ligand_distance'][row,:npocket,:nligand].numpy(),np.clip(arrays['distance'],0,32),rtol=0,atol=.025), 'actual model distance mapping differs')
    records, expected, geometry_masks = [], {}, {}
    token_types = []
    handles = [model.token_type_embedding.register_forward_pre_hook(lambda module,args:token_types.append(args[0].detach().clone()))]

    def independently_reconstruct(index):
        def hook(block,args):
            states, bias, mask = args
            attention = block.attention
            b,n,_ = states.shape
            qkv = attention.qkv(attention.norm(states)).reshape(b,n,3,attention.heads,attention.head_width)
            q,k,v = qkv.unbind(2)
            logits = torch.matmul(q.transpose(1,2),k.transpose(1,2).transpose(-1,-2))/math.sqrt(attention.head_width)
            logits = logits+bias*block.pair_scale[None,:,None,None]
            logits = logits.masked_fill(~mask[:,None,None,:],-1e4)
            expected[index] = logits.float().softmax(-1).detach()
            geometry_masks[index] = mask.detach()
        return hook

    for i,block in enumerate(model.blocks):
        handles.append(block.register_forward_pre_hook(independently_reconstruct(i)))
    capture = AttentionCapture(model,'blocks')
    try:
        with torch.inference_mode():
            final_prediction = model(batch).prediction.detach().numpy().astype(float)*std+mean
        require(len(token_types)==1,'unexpected number of token-type layouts')
        for i in range(4):
            maximum = float(torch.max(torch.abs(expected[i]-capture.geometry[i])))
            require(maximum<1e-6,'QK+geometry-bias reconstruction differs from executed Softmax')
            ids = token_types[0][row]
            mask = geometry_masks[i][row]
            pi = torch.nonzero((ids==1)&mask,as_tuple=False).flatten().numpy()
            li = torch.nonzero((ids==2)&mask,as_tuple=False).flatten().numpy()
            require(len(pi)==npocket and len(li)==nligand,'actual node-type slicing differs')
            attention = expected[i][row].mean(0).numpy()
            independent = .5*(attention[np.ix_(pi,li)]+attention[np.ix_(li,pi)].T)
            production_cpu = extract.geometry_arrays(capture,batch,row)[i]
            require(np.array_equal(independent,production_cpu),'independent node-type slice differs from production extraction')
            mask6 = arrays['distance']<=6
            truth = arrays['interaction_types'][mask6]>0
            gpu = arrays['interface_attention'][i]
            records.append({'layer':i+1,'manual_qk_softmax_max_abs_difference_vs_executed':maximum,
                'node_type_derived_slice_equal':True,
                'cpu_fp32_pair_auroc':win_probability_auc(truth,independent[mask6]),
                'saved_gpu_bf16_pair_auroc':win_probability_auc(truth,gpu[mask6]),
                'cpu_vs_saved_gpu_pair_score_spearman':float(spearmanr(independent[mask6],gpu[mask6])[0]),
                'cpu_vs_saved_gpu_attention_max_abs_difference':float(np.max(np.abs(independent-gpu)))})
    finally:
        capture.close()
        for handle in handles:handle.remove()
        data.close()
    archived = load_npz(PATHS['full'])
    directory = OUT/'case_a_audit';directory.mkdir(exist_ok=True)
    write(directory/'independent_cpu_forward.json',{'status':'passed','pdb_id':pid,
        'batch_keys':list(batch['keys']),'source_checkpoint_sha256':sha(TRAIN/'aligned_msa/best.pt'),
        'cpu_threads':torch.get_num_threads(),'precision':'CPU FP32 diagnostic; formal GPU BF16 results were not overwritten',
        'cpu_final_prediction':float(final_prediction[row]),'archived_gpu_final_prediction':float(archived.loc[pid,'prediction']),
        'actual_model_residue_chain_sequence_atom_and_distance_mapping':'passed',
        'geometry_layers':records,'scope':'Real original batch and fixed checkpoint; independent QK/geometry Softmax and node-type slicing only.'})
    print(json.dumps(records,indent=2),flush=True)
    print('PASS: independent real-model CPU geometry, residue/atom order and interface slicing.',flush=True)


if __name__=='__main__':
    main()
