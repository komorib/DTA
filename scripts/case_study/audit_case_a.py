"""Trace the existing Case-A gates and independently verify saved AUROCs."""
import pickle
import sys

from common import *


def win_probability_auc(labels, scores):
    """P(positive > negative) + half ties, without the production ROC helper."""
    labels, scores = np.asarray(labels,bool), np.asarray(scores,float)
    positive, negative = scores[labels], scores[~labels]
    require(len(positive)>0 and len(negative)>0, 'degenerate binary labels')
    wins = 0.
    for start in range(0,len(positive),128):
        values = positive[start:start+128,None]
        wins += np.count_nonzero(values>negative[None,:])
        wins += .5*np.count_nonzero(values==negative[None,:])
    return float(wins/(len(positive)*len(negative)))


def main():
    require_inference()
    import lmdb
    sys.path.insert(0,str(ROOT))
    from structures import annotate, ordered_chains
    directory = OUT/'case_a_audit'
    directory.mkdir(exist_ok=True)
    table = pd.read_parquet(OUT/'all_test_predictions.parquet').set_index('pdb_id',drop=False)
    scores = pd.read_parquet(OUT/'interaction_per_complex.parquet')
    selection = read(OUT/'case_selection.json')
    chosen = selection['selected_geometry_scorer']
    pair = scores[scores.granularity.eq('pair') & scores.scorer.str.startswith('full_')].pivot(index='pdb_id',columns='scorer',values='AUROC')
    attrition, prediction_ids = {}, {}
    models = ['full','1d','3d','TANKBind','CASTER']
    for tier, full_error, other_error in [(1,.35,1.),(2,.5,.8)]:
        eligible = np.ones(len(table),bool)
        stages = []
        for model in models:
            computed = np.abs(table['y_'+model].to_numpy()-table.y_true.to_numpy())
            require(np.array_equal(computed,table['abs_err_'+model].to_numpy()),'saved absolute errors differ: '+model)
            eligible &= computed<=full_error if model=='full' else computed>=other_error
            stages.append({'criterion':'abs_err_%s %s %.2f' % (model,'<=' if model=='full' else '>=',full_error if model=='full' else other_error),
                           'remaining':int(eligible.sum())})
        ids = table.index[eligible].tolist()
        prediction_ids[tier] = ids
        stages.append({'criterion':chosen+' pair AUROC >=0.75','remaining':int(pair.loc[ids,chosen].ge(.75).sum())})
        attrition['tier'+str(tier)] = stages
    high = table.loc[pair.index[pair[chosen].ge(.75)]].copy()
    high['pair_auroc_full'] = pair.loc[high.index,chosen]
    high['tier2_failed_prediction_conditions'] = [
        ', '.join(model for model in models if (row['abs_err_'+model]>.5 if model=='full' else row['abs_err_'+model]<.8))
        for _,row in high.iterrows()]
    high.to_csv(directory/'mechanism_gate_prediction_exclusions.csv',index=False)
    source = lmdb.open(str(ROOT/'data/PDBbind_chain_lmdb_esm_gernabind_v2'),readonly=True,lock=False,readahead=False)
    pocket = lmdb.open(str(ROOT/'data/LP_PDBBind_MSA_v9/complex_cache_full/test/complexes.lmdb'),readonly=True,lock=False,readahead=False)
    records = []
    try:
        for pid in prediction_ids[2]:
            with np.load(OUT/'detailed_npz'/(pid+'.npz'),allow_pickle=False) as saved:
                arrays = {k:saved[k] for k in saved.files}
            with source.begin() as tx:
                src = pickle.loads(tx.get((pid+'_protein').encode()))
            with pocket.begin() as tx:
                pk = pickle.loads(tx.get((pid+'_protein').encode()))
            regenerated = annotate(src,pk)
            for name in regenerated:
                require(np.array_equal(regenerated[name],arrays[name]),'stale structure annotation: '+pid+'/'+name)
            ligand = src['ligand_features']
            require(np.array_equal([a.GetAtomicNum() for a in ligand['mol'].GetAtoms()],arrays['ligand_atomic_number']),
                    'ligand atom identity mismatch: '+pid)
            chains = ordered_chains(src)
            distances = []
            element_mismatches = 0
            for ci,ri in zip(arrays['pocket_chain_index'],arrays['pocket_sequence_position']):
                chain = chains[int(ci)][1]
                members = np.asarray(chain['atom_residue_indices'])==int(ri)
                xyz = np.asarray(chain['atom_coords'],float)[members]
                # Independent broadcasting distance, without scipy.cdist.
                distances.append(np.sqrt(np.square(xyz[:,None,:]-np.asarray(ligand['atom_coords'],float)[None,:,:]).sum(-1)).min(0))
                names = np.asarray(chain['atom_names']).astype(str)[members]
                elements = np.asarray(chain['atom_element'])[members]
                expected = np.asarray([{'C':0,'N':1,'O':2,'S':3}.get(n[0],-1) for n in names])
                element_mismatches += int(np.count_nonzero(elements!=expected))
            independent_distance = np.asarray(distances,np.float32)
            require(np.array_equal(independent_distance,arrays['distance']),'independent distance mismatch: '+pid)
            require(element_mismatches==0,'protein element code mismatch: '+pid)
            with np.load(OUT/'inference/full'/(pid+'.npz'),allow_pickle=False) as raw:
                require(np.array_equal(raw['interface_attention'],arrays['interface_attention']),'saved attention changed: '+pid)
            truth, valid = arrays['interaction_types']>0, arrays['distance']<=6.
            row = table.loc[pid].to_dict()
            row.update(pair_count=int(valid.sum()),positive_pairs=int(truth[valid].sum()),
                       source_annotation_equal=True,independent_distances_equal=True,
                       ligand_atom_identity_equal=True,protein_element_codes_equal=True,
                       raw_attention_equal=True)
            for name in pair.columns:
                attention = arrays['interface_attention'].mean(0) if name=='full_mean' else arrays['interface_attention'][int(name[-1])-1]
                auc = win_probability_auc(truth[valid],attention[valid])
                require(abs(auc-float(pair.loc[pid,name]))<1e-12,'independent AUROC mismatch: '+pid+'/'+name)
                row['independent_'+name+'_pair_auroc'] = auc
            records.append(row)
            print('verified structure, atom mapping and independent AUROC: '+pid,flush=True)
    finally:
        source.close();pocket.close()
    diagnostic = pd.DataFrame(records).sort_values('independent_'+chosen+'_pair_auroc',ascending=False)
    diagnostic.to_csv(directory/'prediction_gate_structure_and_auroc_audit.csv',index=False)
    write(directory/'selection_and_structure_audit.json',{
        'status':'passed','source_predictions_sha256':sha(OUT/'all_test_predictions.parquet'),
        'source_interaction_table_sha256':sha(OUT/'interaction_per_complex.parquet'),
        'selected_scorer':chosen,'gate_attrition':attrition,
        'tier2_prediction_qualified':len(records),'whole_test_chosen_scorer_auroc_ge075':len(high),
        'intersection_count':len(set(high.index)&set(prediction_ids[2])),
        'max_chosen_scorer_auroc':float(diagnostic['independent_'+chosen+'_pair_auroc'].max()),
        'max_any_prespecified_full_scorer_auroc':float(diagnostic[['independent_'+name+'_pair_auroc' for name in pair.columns]].max().max()),
        'all_39_source_annotations_atom_mappings_and_independent_auroc_equal':True,
        'scope':'Existing protocol, predictions, masks, labels and scorers only. No thresholds, predictions or formal selection outputs were changed.'})
    print('Case-A structural and AUROC audit passed.',flush=True)


if __name__=='__main__':
    main()
