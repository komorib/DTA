"""Focused CPU regressions for missing ligand metadata and empty Case A."""
import importlib.util
import pickle
import tempfile

from common import *
from ligand_metadata import apply_resolved_smiles, fingerprint, molecule, resolve_ligands


def main():
    import lmdb
    from rdkit import Chem, DataStructs
    for missing in (None, np.nan, pd.NA, '', ' ', 'nan', ' NaN ', 'NULL', 'None', '<NA>'):
        require(molecule(missing) is None and fingerprint(missing) is None, 'missing SMILES was parsed')
    directory = Path(tempfile.mkdtemp(prefix='case-ligand-metadata-check-',dir='/tmp'))
    path = directory/'ligands.lmdb'
    env = lmdb.open(str(path),map_size=2**20)
    def ligand(smiles, graph):
        mol = Chem.MolFromSmiles(graph)
        return {'ligand_features':{'smiles':smiles, 'mol':mol,
                'atom_atomic_numbers':[a.GetAtomicNum() for a in mol.GetAtoms()]}}
    fixtures = {'aaaa':ligand('CCO','CCO'), 'bbbb':ligand(None,'CCN'),
                'cccc':ligand('CCO','CCCl')}
    with env.begin(write=True) as tx:
        for pid, record in fixtures.items():
            tx.put((pid+'_protein').encode(),pickle.dumps(record))
    env.close()
    index = pd.DataFrame({'smiles':['OCC',np.nan,None,'nan',None]},
                         index=['valid','aaaa','bbbb','cccc','lost'])
    manifest = {'lmdb_path':str(path),'samples':[{'lmdb_key':p+'_protein'} for p in index.index]}
    ids = set(index.index)-{'lost'}
    resolved, rows, coverage = resolve_ligands(index,ids,manifest,'test')
    require(coverage['recovered']==3 and coverage['unresolved']==0 and coverage['fingerprint_count']==4,
            'recovered fingerprint coverage incorrect')
    require(resolved['valid']=='OCC','valid source SMILES changed')
    require(DataStructs.TanimotoSimilarity(fingerprint(resolved['aaaa']),fingerprint('CCO'))==1.,
            'recovery changed the Morgan fingerprint')
    require(resolved['bbbb']=='CCN' and resolved['cccc']=='CCCl','cached molecule fallback failed')
    require(rows.set_index('pdb_id').loc['cccc','resolution_source']=='model_lmdb_mol','graph mismatch not recorded')
    _, missing, incomplete = resolve_ligands(index,{'lost'},manifest,'train')
    require(incomplete['unresolved']==1 and incomplete['fingerprint_count']==0 and missing.iloc[0]['error'],
            'missing source was silently omitted')
    rows.to_parquet(directory/'resolved_ligand_metadata.parquet',index=False)
    table = pd.DataFrame({'smiles':index.loc[sorted(ids),'smiles'],'y_true':[1.,2.,3.,4.],
                          'y_full':[1.2,2.3,3.4,4.5]})
    overlaid = apply_resolved_smiles(table,directory)
    pd.testing.assert_frame_equal(table.drop(columns='smiles'),overlaid.drop(columns='smiles'),check_exact=True)
    spec = importlib.util.spec_from_file_location('feedback',Path(__file__).with_name('05_build_feedback_report.py'))
    report = importlib.util.module_from_spec(spec);spec.loader.exec_module(report)
    diagnostic = dict(prediction_eligible=39,valid_auroc_count=39,max_pair_auroc_full=.651724)
    blockers = report.completion_blockers({'tier_a':2,'case_a_attrition':{'tier2':diagnostic},
        'cold_ligand_fallback_required':False,'errors':[]},pd.DataFrame(),pd.DataFrame([{'pdb_A':'aaaa'}]))
    require(len(blockers)==1 and '39' in blockers[0] and '0.651724' in blockers[0] and '>=0.75' in blockers[0],
            'empty Case A did not explain the unmet criterion')
    print('PASS: missing-value guard; cached SMILES/graph recovery; graph mismatch provenance; '
          'unresolved coverage; unchanged predictions; explicit empty Case A blocker.')


if __name__=='__main__':
    main()
