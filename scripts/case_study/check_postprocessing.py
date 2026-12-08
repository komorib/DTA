"""CPU checks of tied enrichment and figure/report generation in /tmp only."""
import importlib.util
import pickle
import sys
import tempfile
from pathlib import Path

from common import *


def module(filename):
    spec = importlib.util.spec_from_file_location(filename[:-3],Path(__file__).with_name(filename))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    statistics=module('02_mechanistic_stats.py')
    tied=statistics.score_binary([0,1,0,1],[1,1,1,1],1)
    require(tied==dict(AUROC=.5,AUPRC=.5,EF=1.),'tied enrichment has index-order bias')
    require(statistics.score_binary([0,0],[1,2],5) is None,'degenerate truth was not excluded')
    perfect=statistics.score_binary([0,0,1,1],[0,1,2,3],1)
    require(perfect==dict(AUROC=1.,AUPRC=1.,EF=2.),'perfect scorer incorrect')
    sys.path.insert(0,str(ROOT))
    import lmdb
    from structures import annotate,RULES
    fixture=Path(tempfile.mkdtemp(prefix='case-study-output-check-',dir='/tmp'))
    (fixture/'detailed_npz').mkdir()
    source=lmdb.open(str(ROOT/'data/PDBbind_chain_lmdb_esm_gernabind_v2'),readonly=True,lock=False)
    pocket=lmdb.open(str(ROOT/'data/LP_PDBBind_MSA_v9/complex_cache_full/test/complexes.lmdb'),readonly=True,lock=False)
    table=archived_table().set_index('pdb_id')
    ids=['1aq7','1xws']
    for pid in ids:
        with source.begin() as tx:
            src=pickle.loads(tx.get((pid+'_protein').encode()))
        with pocket.begin() as tx:
            pk=pickle.loads(tx.get((pid+'_protein').encode()))
        a=annotate(src,pk)
        length=len(str(a['fullchain_sequence']))
        scores=np.broadcast_to((1/np.maximum(a['distance'],1))[None],(4,*a['distance'].shape)).copy()
        curve=np.ones((3,length+1),np.float32)/(length+1)
        inside=np.zeros(length,bool);inside[a['fullchain_index']]=True
        np.savez_compressed(fixture/'detailed_npz'/(pid+'.npz'),**a,interface_attention=scores,
                            cm_value_weighted=curve,cm_raw=curve,memory_in_pocket=inside)
    source.close();pocket.close()
    table.loc[ids].reset_index().to_parquet(fixture/'all_test_predictions.parquet',index=False)
    selection={'selected_geometry_scorer':'full_mean','tier_a':2,'tier_b':2,'hit_counts':{},'errors':[],
               'cold_ligand_fallback_required':False,'cold_ligand_fallback_status':'not triggered'}
    write(fixture/'case_selection.json',selection)
    ca=table.loc[['1aq7']].reset_index();ca['top8_attended_contacts_with_plip_type']='[]'
    ca.to_csv(fixture/'case_a_candidates.csv',index=False)
    pd.DataFrame([{'pdb_A':'1aq7','pdb_B':'1xws','smiles_A':table.loc['1aq7','smiles'],
                   'smiles_B':table.loc['1xws','smiles'],'diff_interactions_A_only':'[]',
                   'top_diff_attended_residues_A_minus_B':'[]'}]).to_csv(fixture/'case_b_candidates.csv',index=False)
    stat={'cross_modal':{},'interaction':{},'wilcoxon':[],'lambda':[], 'annotation_rules':RULES,
          'annotation_failures':[],'N_evaluated':2,'N_requested':2}
    for kind in ('raw','value_weighted'):
        for query in ('G','P','L'):
            stat['cross_modal'][kind+'/'+query]={k:dict(n=2,mean=.3,sd=.1,median=.3) for k in
                  ('in_pocket','distal_non_pocket','t_mol','density_ratio','protein_side_distal_fraction','pocket_length_ratio')}
    for model in ('full_mean','3d_mean','distance'):
        stat['interaction']['pair/'+model]={k:dict(n=2,mean=.5) for k in ('AUROC','AUPRC','EF')}
    write(fixture/'mechanistic_stats.json',stat)
    audit=read(OUT/'environment_audit.json')
    write(fixture/'environment_audit.json',audit)
    inference={'metrics':audit['metrics_archived']}
    plot=module('04_plot_fig4.py');plot.OUT=fixture;plot.require_inference=lambda:inference
    sys.argv=['04_plot_fig4.py'];plot.main()
    report=module('05_build_feedback_report.py');report.OUT=fixture;report.require_inference=lambda:inference
    report.main()
    for file in ('fig4a_mechanistic_stats.pdf','previews/fig4b_caseA_profile.pdf','previews/fig4c_caseA_pymol.pml','previews/fig4d_caseB_cliff.pdf','FEEDBACK_FOR_WRITING.md'):
        require((fixture/file).stat().st_size>100,'missing figure/report: '+file)
    require(all(('Section '+s+':') in (fixture/'FEEDBACK_FOR_WRITING.md').read_text() for s in 'ABCDEF'),'feedback lacks required sections')
    print('PASS: enrichment ties, degenerate labels, four figure/script outputs, six-section feedback. Synthetic outputs: '+str(fixture))


if __name__=='__main__':
    main()
