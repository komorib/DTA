"""Read-only Stage 1 inputs; author mapping, case metadata and actual-train similarities."""
import argparse
import concurrent.futures
import fcntl
import math
import pickle
import shutil
import sys
import time
from collections import Counter

from causal_common import *

sys.path.insert(0, str(ROOT))


def raw_path(pid, suffix):
    matches = sorted((ROOT / 'PDBbind/P-L').glob('*/' + pid + '/' + pid + suffix))
    require(len(matches) <= 1, 'ambiguous original structure: ' + pid)
    return matches[0] if matches else None


def author_mapping(pid, source):
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1
    from scipy.spatial import cKDTree
    from structures import ordered_chains
    path = raw_path(pid, '_protein.pdb')
    atoms, labels = [], []
    if path:
        model = next(iter(PDBParser(QUIET=True).get_structure(pid, str(path))))
        for chain in model:
            for residue in chain:
                one = seq1(residue.resname, custom_map={'MSE': 'M'}, undef_code='X')
                for atom in residue.get_atoms():
                    if str(atom.element).upper() not in ('H', 'D'):
                        atoms.append(atom.coord)
                        labels.append((str(chain.id), int(residue.id[1]), str(residue.id[2]).strip(),
                                       str(residue.resname), one, str(atom.name).strip()))
    tree = cKDTree(np.asarray(atoms)) if atoms else None
    rows, offset = [], 0
    for ci, (chain_id, chain) in enumerate(ordered_chains(source)):
        sequence = ''.join(np.asarray(chain['sequence']).astype(str))
        names = np.asarray(chain['atom_names']).astype(str)
        xyz = np.asarray(chain['atom_coords'], float)
        residue_ids = np.asarray(chain['atom_residue_indices'])
        for position, aa in enumerate(sequence):
            selected = np.flatnonzero(residue_ids == position)
            votes = Counter()
            for index in selected:
                candidates = tree.query_ball_point(xyz[index], .025) if tree is not None else []
                candidates = [j for j in candidates if labels[j][4] == aa and labels[j][5] == names[index]]
                same_chain = [j for j in candidates if labels[j][0] == str(chain_id)]
                candidates = same_chain or candidates
                keys = {labels[j][:4] for j in candidates}
                if len(keys) == 1:
                    votes[next(iter(keys))] += 1
            mapped = len(votes) == 1 and next(iter(votes.values())) >= max(1, math.ceil(.8 * len(selected)))
            key = next(iter(votes)) if mapped else None
            rows.append(dict(pdb_id=pid, cache_chain_index=ci, chain_id=str(chain_id),
                             chain_sequence_position=position, fullchain_position=offset + position,
                             amino_acid=aa, pdb_author_chain=key[0] if mapped else 'unavailable',
                             pdb_author_resseq=str(key[1]) if mapped else 'unavailable',
                             pdb_author_icode=key[2] if mapped else '',
                             pdb_residue_name=key[3] if mapped else 'unavailable',
                             mapping_status='coordinate_and_atom_name_match' if mapped else 'unavailable',
                             matching_atoms=sum(votes.values()), cached_atoms=len(selected)))
        offset += len(sequence)
    return pd.DataFrame(rows), path


def prepare_metadata():
    import lmdb
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from Bio.SeqUtils import seq3
    from structures import TYPES
    require_inference()
    CAUSAL.mkdir(parents=True, exist_ok=True)
    seal = CAUSAL / 'stage1_seal.json'
    if not seal.exists():
        write(seal, stage1_seal())
    verify_seal()
    source = lmdb.open(str(ROOT / 'data/PDBbind_chain_lmdb_esm_gernabind_v2'), readonly=True, lock=False, readahead=False)
    ligands, mappings, fractions, peaks = [], [], [], []
    target = CAUSAL / 'structure_inputs'
    target.mkdir(exist_ok=True)
    try:
        for pid in CASES:
            with source.begin() as tx:
                record = pickle.loads(tx.get((pid + '_protein').encode()))
            with np.load(STAGE1 / 'detailed_npz' / (pid + '.npz'), allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}
            mapped, path = author_mapping(pid, record)
            mapped.to_csv(CAUSAL / ('author_mapping_' + pid + '.csv'), index=False)
            mapping = mapped.set_index(['cache_chain_index', 'chain_sequence_position'])
            rows = []
            for i, (ci, ri) in enumerate(zip(arrays['pocket_chain_index'], arrays['pocket_sequence_position'])):
                identity = mapping.loc[(int(ci), int(ri))].to_dict()
                interactions = []
                for j in np.flatnonzero(arrays['interaction_types'][i]):
                    interactions.append(dict(ligand_atom_index=int(j), ligand_atomic_number=int(arrays['ligand_atomic_number'][j]),
                        min_residue_heavy_atom_distance_A=float(arrays['distance'][i, j]),
                        types=[name for name, bit in TYPES.items() if int(arrays['interaction_types'][i, j]) & bit]))
                rows.append(dict(pocket_index=i, cache_chain_index=int(ci), chain_sequence_position=int(ri), **identity,
                    residue_name=seq3(str(arrays['residue_name'][i])).upper(),
                    min_ligand_distance_A=float(arrays['distance'][i].min()),
                    has_geometric_interaction=bool(interactions),
                    interaction_types=';'.join(name for name in TYPES if any(name in x['types'] for x in interactions)),
                    interaction_details=json.dumps(interactions)))
            frame = pd.DataFrame(rows)
            frame.to_csv(CAUSAL / ('residue_metadata_' + pid + '.csv'), index=False)
            mappings.append(dict(pdb_id=pid, raw_protein_pdb=str(path) if path else None,
                raw_protein_sha256=sha(path) if path else None,
                fullchain_residues=len(mapped), fullchain_mapped=int(mapped.mapping_status.ne('unavailable').sum()),
                pocket_residues=len(frame), pocket_mapped=int(frame.mapping_status.ne('unavailable').sum())))
            mol = Chem.RemoveHs(Chem.Mol(record['ligand_features']['mol']))
            require(np.array_equal([a.GetAtomicNum() for a in mol.GetAtoms()], arrays['ligand_atomic_number']), 'ligand ordering mismatch: ' + pid)
            smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
            sdf = raw_path(pid, '_ligand.sdf')
            original = next((m for m in Chem.SDMolSupplier(str(sdf), removeHs=True) if m is not None), None) if sdf else None
            expected = Chem.MolFromSmiles('CC(C)(C)n1nc(-c2cccc3ccccc23)c2c(N)ncnc21')
            is_1napp1 = smiles == Chem.MolToSmiles(expected, isomericSmiles=True)
            ligands.append(dict(pdb_id=pid, model_input_smiles=smiles, heavy_atom_count=mol.GetNumHeavyAtoms(),
                molecular_formula=rdMolDescriptors.CalcMolFormula(mol), raw_sdf=str(sdf) if sdf else None,
                raw_sdf_sha256=sha(sdf) if sdf else None,
                raw_sdf_same_isomeric_graph=Chem.MolToSmiles(original, isomericSmiles=True) == smiles if original else None,
                is_1_na_pp1=is_1napp1 if pid == '4gkh' else None))
            if pid == '4gkh':
                require(is_1napp1, '4gkh model input is not the specified 1-NA-PP1 molecular graph')
            for original_path in (path, sdf, raw_path(pid, '_ligand.mol2')):
                if original_path:
                    destination = target / pid / original_path.name
                    destination.parent.mkdir(exist_ok=True)
                    shutil.copy2(str(original_path), str(destination))
            if pid in CASE_A:
                curves = arrays['cm_value_weighted']
                inside = arrays['memory_in_pocket'].astype(bool)
                sequence = str(arrays['fullchain_sequence'])
                require(curves.shape == (3, len(sequence) + 1), 'curve/sequence length differs: ' + pid)
                by_position = mapped.set_index('fullchain_position')
                for q, name in enumerate(('G', 'P', 'L')):
                    fractions.append(dict(pdb_id=pid, query=name, in_pocket=float(curves[q, :-1][inside].sum()),
                        distal_non_pocket=float(curves[q, :-1][~inside].sum()), t_mol=float(curves[q, -1])))
                    if name == 'G':
                        continue
                    candidates = []
                    for start in range(len(sequence) - 7):
                        end = start + 8
                        if inside[start:end].any() or by_position.loc[start:end-1, 'cache_chain_index'].nunique() != 1:
                            continue
                        candidates.append((float(curves[q, start:end].sum()), start, end))
                    used, kept = set(), 0
                    for score, start, end in sorted(candidates, key=lambda x: (-x[0], x[1])):
                        positions = set(range(start, end))
                        if used & positions:
                            continue
                        used |= positions
                        kept += 1
                        window = by_position.loc[start:end-1]
                        authors = [str(r.pdb_author_chain) + ':' + str(r.pdb_author_resseq) + str(r.pdb_author_icode)
                                   if r.mapping_status != 'unavailable' else 'unavailable' for r in window.itertuples()]
                        peaks.append(dict(pdb_id=pid, query=name, rank=kept, width=8,
                            start_fullchain_position=start, end_fullchain_position=end-1,
                            chain_id=str(window.iloc[0].chain_id), sequence=sequence[start:end],
                            value_weighted_mass=score, mean_value_weighted_score=score / 8,
                            pdb_author_positions=json.dumps(authors)))
                        if kept == 5:
                            break
            print('Prepared original structure, ligand and residue metadata: ' + pid, flush=True)
    finally:
        source.close()
    pd.DataFrame(fractions).to_csv(CAUSAL / 'case_a_cross_modal_fractions.csv', index=False)
    pd.DataFrame(peaks).to_csv(CAUSAL / 'case_a_distal_windows.csv', index=False)
    write(CAUSAL / 'case_input_audit.json', dict(status='passed', checkpoint_sha256=CHECKPOINT_SHA256,
        structures=mappings, ligands=ligands, pathway_scope=PATHWAY_SCOPE, occlusion_scope=OCCLUSION_SCOPE,
        author_mapping_method='Raw PDB heavy-atom coordinates within 0.025 A; same atom name and amino acid; unambiguous author residue with >=80% cached atoms matched. No sequence-only author-number inference.',
        window_method='Fixed width 8, all residues outside pocket, no chain boundary crossing; descending summed value-weighted information flow, greedy nonoverlap, at most five windows per P/L query.',
        interaction_distance='Reported per-atom distances are minimum distances over all cached heavy atoms of that residue; geometric labels remain the sealed Stage 1 rule-based candidates.'))
    verify_seal()


def prepare_similarities(workers=0):
    import parasail
    from rdkit import DataStructs
    from ligand_metadata import fingerprint
    CAUSAL.mkdir(parents=True, exist_ok=True)
    with (CAUSAL / 'similarities.lock').open('w') as lock:
        print('Waiting for exclusive actual-train similarity preparation lock', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        require_inference()
        manifest = MANIFEST.with_name('train_manifest.json')
        ids = sorted(pdb(s['lmdb_key']) for s in read(manifest)['samples'])
        require(len(ids) == len(set(ids)) == 11037, 'actual train reference differs')
        table = pd.read_parquet(STAGE1 / 'all_test_predictions.parquet').set_index('pdb_id')
        index = pd.read_csv(ROOT / 'data/LP_PDBBind.csv', usecols=['Unnamed: 0', 'seq']).set_index('Unnamed: 0')
        require(index.loc[ids, 'seq'].notna().all() and table.sequence.notna().all(), 'missing train/test protein sequence')
        alphabet = set('ARNDCQEGHILKMFPSTWYVBZX*')
        normalize = lambda s: ''.join(c if c in alphabet else 'X' for c in str(s).upper())
        train = {}
        for pid in ids:
            train.setdefault(normalize(index.loc[pid, 'seq']), pid)
        queries = {pid: normalize(s) for pid, s in table.sequence.items()}
        require(all(train) and all(queries.values()), 'empty train/test protein sequence')
        signature = dict(training_manifest_sha256=sha(manifest), source_csv_sha256=sha(ROOT / 'data/LP_PDBBind.csv'),
            ligand_metadata_sha256=sha(STAGE1 / 'resolved_ligand_metadata.parquet'),
            engine='parasail SW stats striped, BLOSUM62, open=11, extend=1; exact character matches in selected optimal local alignment / query length; 16-bit saturation falls back to 32-bit',
            parasail_version=parasail.__version__, training_reference_count=len(ids), unique_normalized_train_sequences=len(train))
        signature_hash = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        final = CAUSAL / 'actual_train_similarities.parquet'
        provenance = CAUSAL / 'actual_train_similarity_provenance.json'
        if final.exists() and provenance.exists():
            old = read(provenance)
            require(old['signature'] == signature and old['output_sha256'] == sha(final), 'similarity preparation inputs changed')
            print('Verified existing complete actual-train similarities', flush=True)
            return
        directory = CAUSAL / 'protein_similarity_shards'
        directory.mkdir(exist_ok=True)
        def one(query):
            key = hashlib.sha256(query.encode()).hexdigest()
            path = directory / (key + '.json')
            if path.exists():
                old = read(path)
                require(old['signature_sha256'] == signature_hash and old['query_sha256'] == key, 'stale sequence similarity cache')
                return query, old
            if query in train:
                maximum, witness, saturated = 1., train[query], 0
            else:
                maximum, witness, saturated = 0., None, 0
                profile = parasail.profile_create_stats_16(query, parasail.blosum62)
                for sequence, pid in train.items():
                    result = parasail.sw_stats_striped_profile_16(profile, sequence, 11, 1)
                    if result.saturated:
                        saturated += 1
                        result = parasail.sw_stats_striped_32(query, sequence, 11, 1, parasail.blosum62)
                    require(not result.saturated, '32-bit alignment saturated')
                    identity = result.matches / len(query)
                    if identity > maximum:
                        maximum, witness = identity, pid
            record = dict(signature_sha256=signature_hash, query_sha256=key, train_max_seq_id=float(maximum),
                          witness_train_pdb_id=witness, saturated_16bit_pairs=saturated)
            write(path, record)
            return query, record
        unique = sorted(set(queries.values()), key=lambda q: (len(q), q))
        results = {}
        max_workers = workers or (os.cpu_count() or 1)
        # Native SIMD releases the GIL. Grow concurrency only as host load allows.
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            waiting, pending = iter(unique), {}
            exhausted = False
            while pending or not exhausted:
                capacity = max_workers if workers else max(1, min(max_workers, math.floor(max_workers - os.getloadavg()[0] + len(pending))))
                while len(pending) < capacity and not exhausted:
                    query = next(waiting, None)
                    if query is None:
                        exhausted = True
                        break
                    pending[pool.submit(one, query)] = query
                done, _ = concurrent.futures.wait(pending, timeout=2, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    pending.pop(future)
                    query, record = future.result()
                    results[query] = record
                    if len(results) % 25 == 0:
                        print(json.dumps(dict(sequence_queries_complete=len(results), total=len(unique), active=len(pending), host_load=os.getloadavg()[0])), flush=True)
        metadata = pd.read_parquet(STAGE1 / 'resolved_ligand_metadata.parquet')
        train_ligands = metadata[metadata.split.eq('train')].set_index('pdb_id')
        test_ligands = metadata[metadata.split.eq('test')].set_index('pdb_id')
        require(set(train_ligands.index) == set(ids), 'resolved ligand reference membership differs')
        fps = [fingerprint(train_ligands.loc[pid, 'smiles']) for pid in ids]
        require(all(fp is not None for fp in fps), 'missing actual-train fingerprint')
        rows = []
        for pid in sorted(table.index):
            fp = fingerprint(test_ligands.loc[pid, 'smiles'])
            require(fp is not None, 'test ligand fingerprint unavailable: ' + pid)
            similarities = DataStructs.BulkTanimotoSimilarity(fp, fps)
            best = int(np.argmax(similarities))
            record = results[queries[pid]]
            rows.append(dict(pdb_id=pid, train_max_seq_id=record['train_max_seq_id'],
                protein_witness_train_pdb_id=record['witness_train_pdb_id'],
                train_max_tanimoto=float(similarities[best]), ligand_witness_train_pdb_id=ids[best]))
        pd.DataFrame(rows).to_parquet(final, index=False)
        write(provenance, dict(status='passed', signature=signature, output_sha256=sha(final),
            query_count=len(rows), unique_query_sequences=len(unique),
            note='The SIMD local-alignment traceback tie convention is the documented Stage 1B convention; Stage 1 candidate-only BioPython first-optimal identities are preserved separately. No official-reference similarity is substituted.',
            ligand_method='Morgan radius 2, 2048-bit Tanimoto; all 11037 repaired training molecules.',
            source_prediction_sha256=sha(STAGE1 / 'all_test_predictions.parquet')))
        print('Completed actual-train similarities for all 4291 samples', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--metadata-only', action='store_true')
    group.add_argument('--similarities-only', action='store_true')
    parser.add_argument('--workers', type=int, default=0, help='0: adapt to host CPU load')
    args = parser.parse_args()
    require(args.workers >= 0, 'workers must be nonnegative')
    if not args.similarities_only:
        prepare_metadata()
    if not args.metadata_only:
        prepare_similarities(args.workers)


if __name__ == '__main__':
    main()
