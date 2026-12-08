"""Exploratory, prespecified tiered case selection after the inference gate."""
import hashlib
import importlib.util
import itertools
import math
import os
import pickle
import sys

from common import *
from ligand_metadata import fingerprint, resolve_ligands


def init_alignment_worker(train_sequences):
    from Bio import Align
    from Bio.Align import substitution_matrices
    global ALIGNER, TRAIN_SEQUENCES
    ALIGNER = Align.PairwiseAligner()
    ALIGNER.mode = 'local'
    ALIGNER.substitution_matrix = substitution_matrices.load('BLOSUM62')
    ALIGNER.open_gap_score, ALIGNER.extend_gap_score = -11., -1.
    TRAIN_SEQUENCES = train_sequences


def query_identity(query):
    maximum = 0.
    if query in TRAIN_SEQUENCES:
        return query,1.
    for target in TRAIN_SEQUENCES:
        alignment = next(iter(ALIGNER.align(query,target)), None)
        if alignment is None:
            continue
        matches = sum(sum(x==y for x,y in zip(query[qs:qe],target[ts:te])) for (qs,qe),(ts,te) in zip(*alignment.aligned))
        maximum = max(maximum,matches/len(query))
    return query,maximum


def main():
    require_inference()
    import lmdb
    from rdkit import DataStructs
    sys.path.insert(0, str(ROOT))
    from structures import annotate, TYPES
    spec = importlib.util.spec_from_file_location('mechanistic', Path(__file__).with_name('02_mechanistic_stats.py'))
    statistics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(statistics)
    table = pd.read_parquet(OUT/'all_test_predictions.parquet').set_index('pdb_id', drop=False)
    # Analysis metadata has its own provenance; the hashed inference table,
    # labels and final model predictions remain byte-for-byte unchanged.
    index_path = ROOT/'data/LP_PDBBind.csv'
    index = pd.read_csv(index_path).set_index('Unnamed: 0')
    train_manifest = read(MANIFEST.with_name('train_manifest.json'))
    train_ids = {pdb(s['lmdb_key']) for s in train_manifest['samples']}
    resolved, metadata, coverage = {}, [], {}
    for split, ids, manifest in [('train',train_ids,train_manifest), ('test',set(table.index),read(MANIFEST))]:
        resolved[split], rows, coverage[split] = resolve_ligands(index, ids, manifest, split)
        metadata.append(rows)
    metadata_path = OUT/'resolved_ligand_metadata.parquet'
    pd.concat(metadata, ignore_index=True).to_parquet(metadata_path, index=False)
    write(OUT/'ligand_metadata_coverage.json', {'coverage':coverage,
          'source_csv':str(index_path), 'source_csv_sha256':sha(index_path),
          'manifest_sha256':{split:sha(MANIFEST.with_name(split+'_manifest.json')) for split in ('train','test')},
          'model_source_lmdb':{split:read(MANIFEST.with_name(split+'_manifest.json'))['lmdb_path'] for split in ('train','test')},
          'resolved_metadata_sha256':sha(metadata_path),
          'sealed_predictions_sha256':sha(OUT/'all_test_predictions.parquet'),
          'scope':'analysis-only ligand metadata; sealed prediction/label/error columns unchanged'})
    require(all(v['unresolved']==0 for v in coverage.values()),
            'unresolved ligands; see ligand_metadata_coverage.json; training reference must not be silently shortened')
    table['smiles'] = pd.Series(resolved['test'])
    frame = pd.read_parquet(OUT/'interaction_per_complex.parquet')
    # The layer is selected once on the Phase-2 analysis cohort, not separately
    # for each case. This is exploratory selection, recorded in the output.
    mean_auc = frame[frame.granularity.eq('pair') & frame.scorer.str.startswith('full_')].groupby('scorer').AUROC.mean()
    best = mean_auc.idxmax()
    layer = None if best=='full_mean' else int(best[-1])-1
    source = lmdb.open(str(ROOT/'data/PDBbind_chain_lmdb_esm_gernabind_v2'), readonly=True, lock=False, readahead=False)
    pockets = lmdb.open(str(ROOT/'data/LP_PDBBind_MSA_v9/complex_cache_full/test/complexes.lmdb'), readonly=True, lock=False, readahead=False)
    errors, cache = [], {}
    detailed = OUT/'detailed_npz'
    def detail(pid):
        if pid in cache:
            return cache[pid]
        if (detailed/(pid+'.npz')).exists():
            with np.load(detailed/(pid+'.npz'), allow_pickle=False) as a:
                result = {k: a[k] for k in a.files}
        else:
            with source.begin() as tx:
                raw = tx.get((pid+'_protein').encode())
            with pockets.begin() as tx:
                rawp = tx.get((pid+'_protein').encode())
            require(raw is not None and rawp is not None, 'missing structure '+pid)
            result = annotate(pickle.loads(raw), pickle.loads(rawp))
            with np.load(OUT/'inference/full'/(pid+'.npz'), allow_pickle=False) as a:
                result.update({k: a[k] for k in a.files})
            with np.load(OUT/'inference/3d'/(pid+'.npz'), allow_pickle=False) as a:
                result['interface_attention_3d'] = a['interface_attention']
        cache[pid] = result
        return result
    def score(a):
        return a.mean(0) if layer is None else a[layer]
    def aucs(pid):
        a = detail(pid)
        truth = a['interaction_types']>0
        valid = a['distance']<=6
        out = {}
        for model, s in [('full',score(a['interface_attention'])),('3d',score(a['interface_attention_3d'])),('dist',1/np.maximum(a['distance'],1e-6))]:
            for gran in ('pair','res'):
                y = truth[valid] if gran=='pair' else truth.any(1)
                v = s[valid] if gran=='pair' else (s.sum(1) if model!='dist' else 1/np.maximum(a['distance'].min(1),1e-6))
                values = statistics.score_binary(y,v,10 if gran=='pair' else 5)
                out[gran+'_auroc_'+model] = values['AUROC'] if values else np.nan
        return out
    def contacts(pid):
        a = detail(pid)
        s = score(a['interface_attention'])
        valid = np.argwhere(a['distance']<=6)
        ranked = sorted(valid.tolist(), key=lambda ij: -s[tuple(ij)])[:8]
        rows = []
        for i,j in ranked:
            interaction = [name for name, bit in TYPES.items() if int(a['interaction_types'][i,j])&bit]
            rows.append({'chain': str(a['chain_id'][i]), 'residue': str(a['residue_name'][i]),
                  'sequence_position': int(a['pocket_sequence_position'][i])+1, 'atom_index': int(j),
                  'atomic_number': int(a['ligand_atomic_number'][j]), 'distance': float(a['distance'][i,j]),
                  'attention': float(s[i,j]), 'interaction_types': interaction})
        return rows
    def distal_peaks(pid):
        a = detail(pid)
        # Protein-query value-weighted curve; t_mol is kept separate.
        curve = a['cm_value_weighted'][1,:-1]
        distal = ~a['memory_in_pocket'].astype(bool)
        valid = np.flatnonzero(distal)
        peaks = sorted(valid, key=lambda j: -curve[j])[:5]
        return [int(v)+1 for v in peaks]

    attrition = {}
    def prediction_filter(tier):
        e = .35 if tier==1 else .50
        b = 1.0 if tier==1 else .80
        remaining = table
        stages = []
        for model, limit, comparison in [('full',e,'le'),('1d',b,'ge'),('3d',b,'ge'),('TANKBind',b,'ge'),('CASTER',b,'ge')]:
            remaining = remaining[getattr(remaining['abs_err_'+model], comparison)(limit)]
            stages.append({'model':model, 'absolute_error_comparison':comparison,
                           'threshold':limit, 'remaining':len(remaining)})
        attrition['tier'+str(tier)] = {'prediction_filters':stages, 'prediction_eligible':len(remaining),
                                      'auroc_threshold':.75, 'evaluated':[]}
        return remaining
    arows = []
    counts = {}
    tier_a = 1
    try:
        for tier in (1,2):
            rows = []
            for pid, row in prediction_filter(tier).iterrows():
                try:
                    values = aucs(pid)
                    attrition['tier'+str(tier)]['evaluated'].append({'pdb_id':pid,
                        'pair_auroc_full':float(values['pair_auroc_full']) if np.isfinite(values['pair_auroc_full']) else None})
                    if values['pair_auroc_full']>=.75:
                        rows.append(dict(row.to_dict(), **values))
                except Exception as e:
                    errors.append({'pdb_id': pid, 'stage': 'case_a', 'reason': str(e)})
            counts['A_tier'+str(tier)] = len(rows)
            diagnostic = attrition['tier'+str(tier)]
            valid = [v['pair_auroc_full'] for v in diagnostic['evaluated'] if v['pair_auroc_full'] is not None]
            diagnostic.update(valid_auroc_count=len(valid), mechanism_eligible=len(rows),
                              max_pair_auroc_full=max(valid) if valid else None)
            arows = rows
            tier_a = tier
            if len(rows)>=5:
                break
        a_fields = list(table.columns)+['pair_auroc_full','pair_auroc_3d','pair_auroc_dist',
            'res_auroc_full','res_auroc_3d','res_auroc_dist','train_max_seq_id','train_max_tanimoto',
            'distal_attn_frac','tmol_attn_frac','top5_distal_residue_ranges','top8_attended_contacts_with_plip_type']
        a = pd.DataFrame(arows) if arows else pd.DataFrame(columns=a_fields)
        if len(a):
            a['auroc_gain_vs_3d'] = a.pair_auroc_full-a.pair_auroc_3d
            a['preferred_attention_gain'] = a.auroc_gain_vs_3d>=.08
            a['low_official_similarity'] = (a.train_max_seq_id_official<.4)&(a.train_max_tanimoto_official<.4)
            a = a.sort_values(['preferred_attention_gain','low_official_similarity','pair_auroc_full','abs_err_full'], ascending=[False,False,False,True]).head(30)
        fps = {pid: fingerprint(row.smiles) for pid,row in table.iterrows()}
        pairs = []
        for _, group in table.groupby('sequence_hash'):
            for (_, left), (_, right) in itertools.combinations(group.iterrows(),2):
                high, low = (left,right) if left.y_true>=right.y_true else (right,left)
                if high.y_true-low.y_true<1.5 or fps[high.pdb_id] is None or fps[low.pdb_id] is None:
                    continue
                tan = float(DataStructs.TanimotoSimilarity(fps[high.pdb_id],fps[low.pdb_id]))
                if not .20<=tan<=.90:
                    continue
                dt, df, ds = high.y_true-low.y_true, high.y_full-low.y_full, high.y_1d-low.y_1d
                if df<=0 or abs(df-dt)>.60 or not (ds<=.80 or abs(ds-dt)-abs(df-dt)>=.80):
                    continue
                item = {'source_split': 'LP-PDBBind official common test', 'target_name': high.target_name,
                        'sequence_hash': high.sequence_hash, 'pdb_A': high.pdb_id, 'pdb_B': low.pdb_id,
                        'tanimoto_AB': tan, 'smiles_A': high.smiles, 'smiles_B': low.smiles,
                        'delta_true': float(dt), 'delta_full': float(df), 'delta_1d': float(ds)}
                for field in ['y_true']+['y_'+m for m in PATHS]:
                    item[field+'_A'],item[field+'_B'] = float(high[field]),float(low[field])
                for model in PATHS:
                    item['delta_'+model] = float(high['y_'+model]-low['y_'+model])
                item['tier1'] = dt>=2. and tan>=.35
                # Tier 2 changes either similarity or gap threshold, not both.
                item['tier2'] = (dt>=2. and tan>=.20) or (dt>=1.5 and tan>=.35)
                pairs.append(item)
        strict = [p for p in pairs if p['tier1']]
        tier_b = 1 if len(strict)>=5 else 2
        selected = strict if tier_b==1 else [p for p in pairs if p['tier2']]
        selected.sort(key=lambda p: (-p['tanimoto_AB'], abs(p['delta_full']-p['delta_true']),p['pdb_A'],p['pdb_B']))
        counts.update(B_tier1=len(strict),B_tier2=len([p for p in pairs if p['tier2']]))
        b = pd.DataFrame(selected[:15])
        candidate_ids = set(a.pdb_id if len(a) else [])
        if len(b):
            candidate_ids.update(b.pdb_A)
            candidate_ids.update(b.pdb_B)
        # Compute actual model-train ligand similarities; the supplied table
        # references the larger official train split and is labeled separately.
        train_fps = [fingerprint(resolved['train'][pid]) for pid in sorted(train_ids)]
        require(len(train_fps)==len(train_ids) and all(fp is not None for fp in train_fps), 'incomplete training fingerprints')
        similarities = {}
        for pid in sorted(candidate_ids):
            fp = fps[pid]
            similarities[pid] = {'train_max_tanimoto': max(DataStructs.BulkTanimotoSimilarity(fp,train_fps)) if fp is not None else None}
        # Exact local sequence identity for the candidate complexes, against
        # unique sequences in the actual model's 11037-entry training manifest.
        from Bio.Align import substitution_matrices
        train_sequences = sorted(set(index.loc[sorted(train_ids),'seq'].astype(str)))
        allowed = set(substitution_matrices.load('BLOSUM62').alphabet)
        def normalize(s):
            return ''.join(c if c in allowed else 'X' for c in str(s).upper())
        train_sequences = [normalize(s) for s in train_sequences]
        queries = sorted({normalize(table.loc[pid,'sequence']) for pid in candidate_ids})
        free_cpus = max(1,(os.cpu_count() or 1)-math.ceil(os.getloadavg()[0]))
        workers = min(len(queries),free_cpus)
        identities = {}
        if queries:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=workers,initializer=init_alignment_worker,initargs=(train_sequences,)) as pool:
                identities = dict(pool.map(query_identity,queries))
        for pid in sorted(candidate_ids):
            similarities[pid]['train_max_seq_id'] = identities[normalize(table.loc[pid,'sequence'])]
        write(OUT/'candidate_train_similarities.json', {'reference': 'actual model train manifest, 11037 IDs',
              'ligand_method': 'Morgan radius=2, 2048 bit Tanimoto',
              'training_ligand_reference_count':len(train_fps), 'ligand_metadata_coverage':coverage,
              'sequence_method': 'local BLOSUM62, gap open 11, extend 1; exact matches in first optimal alignment / query length; identical query sequences reused',
              'sequence_workers': workers,
              'values': similarities})
        for pid in sorted(candidate_ids):
            try:
                np.savez_compressed(detailed/(pid+'.npz'), **detail(pid))
            except Exception as e:
                errors.append({'pdb_id': pid, 'stage': 'candidate_details', 'reason': str(e)})
        if len(a):
            for field in ('train_max_seq_id','train_max_tanimoto'):
                a[field] = a.pdb_id.map(lambda pid: similarities[pid][field])
            a['low_training_similarity'] = (a.train_max_seq_id<.4)&(a.train_max_tanimoto<.4)
            a['high_resolution'] = a.resolution<=2.5
            a = a.sort_values(['preferred_attention_gain','low_training_similarity','high_resolution','pair_auroc_full','abs_err_full'], ascending=[False,False,False,False,True]).head(15)
            cm = pd.read_parquet(OUT/'cross_modal_summary.parquet')
            cm = cm[cm.kind.eq('value_weighted') & cm['query'].eq('P')].set_index('pdb_id')
            a['distal_attn_frac'] = a.pdb_id.map(cm.distal_non_pocket)
            a['tmol_attn_frac'] = a.pdb_id.map(cm.t_mol)
            a['top5_distal_residue_ranges'] = a.pdb_id.map(lambda p: json.dumps(distal_peaks(p)))
            a['top8_attended_contacts_with_plip_type'] = a.pdb_id.map(lambda p: json.dumps(contacts(p)))
        a.to_csv(OUT/'case_a_candidates.csv', index=False)
        differential = {}
        for item in b.to_dict('records') if len(b) else []:
            pa,pb = item['pdb_A'],item['pdb_B']
            try:
                aa,ab = detail(pa),detail(pb)
                require(str(aa['fullchain_sequence'])==str(ab['fullchain_sequence']), 'Case B source protein sequences differ; attention positions cannot be directly aligned')
                sa,sb = score(aa['interface_attention']).sum(1),score(ab['interface_attention']).sum(1)
                wa = {int(k): float(v) for k,v in zip(aa['fullchain_index'],sa)}
                wb = {int(k): float(v) for k,v in zip(ab['fullchain_index'],sb)}
                residues = sorted(set(wa)|set(wb),key=lambda r: -(wa.get(r,0)-wb.get(r,0)))[:5]
                def interaction_set(a):
                    result = set()
                    for i in range(len(a['fullchain_index'])):
                        union = np.bitwise_or.reduce(a['interaction_types'][i])
                        for name,bit in TYPES.items():
                            if int(union)&bit:
                                result.add((int(a['fullchain_index'][i])+1,name))
                    return result
                differential[pa+'/'+pb] = {'A_only_interactions': sorted(interaction_set(aa)-interaction_set(ab)),
                    'top5_residues': [{'fullchain_position': r+1,'difference':wa.get(r,0)-wb.get(r,0)} for r in residues]}
            except Exception as e:
                errors.append({'pdb_id': pa+'/'+pb,'stage':'case_b_details','reason':str(e)})
        if len(b):
            b['diff_interactions_A_only'] = [json.dumps(differential.get(x+'/'+y,{}).get('A_only_interactions',[])) for x,y in zip(b.pdb_A,b.pdb_B)]
            b['top_diff_attended_residues_A_minus_B'] = [json.dumps(differential.get(x+'/'+y,{}).get('top5_residues',[])) for x,y in zip(b.pdb_A,b.pdb_B)]
        b.to_csv(OUT/'case_b_candidates.csv',index=False)
        fallback = len(selected)<5
        write(OUT/'case_selection.json', {'selected_geometry_scorer': best,'tier_a':tier_a,'tier_b':tier_b,'hit_counts':counts,
              'case_a_attrition':attrition, 'ligand_metadata_coverage':coverage,
              'tier_trigger': 'specific Case A/B rule: Tier 2 when Tier 1 has fewer than 5',
              'cold_ligand_fallback_required': fallback,
              'cold_ligand_fallback_status': 'requires verifying matched Full/1D/3D checkpoints and split before adding a different benchmark' if fallback else 'not triggered',
              'errors':errors,'case_a_saved':len(a),'case_b_saved':len(b),
              'attention_contact_tool': 'RDKit geometric candidates; CSV legacy field name retained',
              'distal_index_convention':'concatenated chain sequence, 1-based; separate chain indices are in detailed NPZ',
              'similarity_candidate_count':len(candidate_ids)})
    finally:
        source.close()
        pockets.close()


if __name__=='__main__':
    main()
