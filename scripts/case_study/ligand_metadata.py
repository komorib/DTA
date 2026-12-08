"""Resolve analysis-only ligand metadata without changing sealed predictions."""
import hashlib
import pickle

from common import *


def molecule(smiles):
    from rdkit import Chem
    if not isinstance(smiles, str) or smiles.strip().lower() in ('', 'nan', 'none', 'null', 'na', 'n/a', '<na>'):
        return None
    return Chem.MolFromSmiles(smiles.strip())


def fingerprint(smiles):
    from rdkit.Chem import AllChem
    mol = molecule(smiles)
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048) if mol is not None else None


def resolve_ligands(index, ids, manifest, split):
    """Keep valid CSV SMILES; recover absent/invalid entries from model inputs.

    The cached RDKit graph is authoritative on recovery. Cached SMILES are used
    only when they describe the same isomeric graph. No graph is standardized,
    neutralized or modified in the source LMDB.
    """
    import lmdb
    from rdkit import Chem
    samples = {pdb(s['lmdb_key']): s for s in manifest['samples']}
    require(set(ids) <= set(samples), 'ligand IDs outside '+split+' manifest')
    records, resolved = [], {}
    source = None
    try:
        for pid in sorted(ids):
            original = index.loc[pid, 'smiles']
            mol = molecule(original)
            row = dict(split=split, pdb_id=pid, input_smiles=original if isinstance(original, str) else None,
                       input_valid=mol is not None, smiles=None, resolution_source='unresolved',
                       source_key=None, source_record_sha256=None, cached_smiles_matches_mol=None,
                       recovery_reason=None, error=None)
            if mol is not None:
                row.update(smiles=original.strip(), resolution_source='source_csv')
            else:
                row['recovery_reason'] = 'missing_or_placeholder' if not isinstance(original, str) or original.strip().lower() in ('', 'nan', 'none', 'null', 'na', 'n/a', '<na>') else 'invalid_smiles'
                if source is None:
                    source = lmdb.open(str(manifest['lmdb_path']), readonly=True, lock=False, readahead=False)
                row['source_key'] = samples[pid]['lmdb_key']
                with source.begin() as tx:
                    raw = tx.get(row['source_key'].encode())
                if raw is None:
                    row['error'] = 'model source record missing'
                else:
                    row['source_record_sha256'] = hashlib.sha256(raw).hexdigest()
                    ligand = pickle.loads(raw)['ligand_features']
                    cached_mol = ligand.get('mol')
                    cached_text = ligand.get('smiles')
                    text_mol = molecule(cached_text)
                    if cached_mol is not None:
                        cached_mol = Chem.RemoveHs(Chem.Mol(cached_mol))
                        atomic_numbers = np.asarray(ligand['atom_atomic_numbers'])
                        require(np.array_equal([a.GetAtomicNum() for a in cached_mol.GetAtoms()], atomic_numbers),
                                'cached ligand graph/atom feature mismatch: '+pid)
                        canonical = Chem.MolToSmiles(cached_mol, isomericSmiles=True)
                        row['cached_smiles_matches_mol'] = text_mol is not None and Chem.MolToSmiles(text_mol, isomericSmiles=True) == canonical
                        row.update(smiles=cached_text.strip() if row['cached_smiles_matches_mol'] else canonical,
                                   resolution_source='model_lmdb_smiles' if row['cached_smiles_matches_mol'] else 'model_lmdb_mol')
                    elif text_mol is not None:
                        row.update(smiles=cached_text.strip(), resolution_source='model_lmdb_smiles')
                    else:
                        row['error'] = 'model source contains neither a usable molecule nor SMILES'
            if row['smiles'] is not None:
                require(fingerprint(row['smiles']) is not None, 'resolved ligand is not fingerprintable: '+pid)
                resolved[pid] = row['smiles']
            records.append(row)
    finally:
        if source is not None:
            source.close()
    frame = pd.DataFrame(records)
    coverage = dict(requested=len(ids), input_valid=int(frame.input_valid.sum()),
                    input_missing_or_placeholder=int(frame.recovery_reason.eq('missing_or_placeholder').sum()),
                    input_invalid_smiles=int(frame.recovery_reason.eq('invalid_smiles').sum()),
                    recovered=int(frame.resolution_source.str.startswith('model_lmdb').sum()),
                    unresolved=int(frame.resolution_source.eq('unresolved').sum()), fingerprint_count=len(resolved),
                    sources={str(k): int(v) for k,v in frame.resolution_source.value_counts().items()})
    return resolved, frame, coverage


def apply_resolved_smiles(table, directory):
    """Overlay the separately audited metadata; never rewrite inference outputs."""
    path = directory/'resolved_ligand_metadata.parquet'
    if not path.exists():
        return table
    provenance_path = directory/'ligand_metadata_coverage.json'
    if provenance_path.exists():
        provenance = read(provenance_path)
        require(sha(path)==provenance['resolved_metadata_sha256'], 'resolved ligand metadata changed')
        require(sha(directory/'all_test_predictions.parquet')==provenance['sealed_predictions_sha256'],
                'ligand metadata belongs to different sealed predictions')
    metadata = pd.read_parquet(path)
    test = metadata[metadata.split.eq('test')].set_index('pdb_id')
    require(test.index.is_unique and set(table.index) <= set(test.index), 'resolved test metadata coverage changed')
    require(test.loc[table.index,'smiles'].notna().all(), 'unresolved test ligand metadata')
    result = table.copy()
    result['smiles'] = test.loc[result.index, 'smiles']
    return result
