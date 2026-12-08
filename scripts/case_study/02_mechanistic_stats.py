"""Gated test-set statistics; no model execution or parameter changes."""
import pickle
import sys
import time

from common import *


def score_binary(labels, values, k):
    from sklearn.metrics import roc_auc_score, average_precision_score
    labels, values = np.asarray(labels, bool).ravel(), np.asarray(values, float).ravel()
    if len(labels)==0 or labels.all() or not labels.any():
        return None
    # Fractional credit at the kth threshold avoids atom-order-dependent ties.
    count = min(k, len(labels))
    threshold = np.sort(values)[-count]
    high, tied = values>threshold, values==threshold
    positives = labels[high].sum() + labels[tied].sum()*(count-high.sum())/tied.sum()
    return {'AUROC': float(roc_auc_score(labels, values)), 'AUPRC': float(average_precision_score(labels, values)),
            'EF': float((positives/count)/labels.mean())}


def distribution(values):
    a = np.asarray(values, float)
    return {'n': len(a), 'mean': float(a.mean()), 'sd': float(a.std()), 'median': float(np.median(a))} if len(a) else {'n': 0}


def stratified_ids(frame, count=500):
    rng = np.random.default_rng(20261001)
    ordered = frame.sort_values(['y_true','pdb_id'])
    groups = np.array_split(ordered.pdb_id.to_numpy(), 10)
    return sorted(np.concatenate([rng.choice(g, count//10, replace=False) for g in groups]).tolist())


def main():
    require_inference()
    import lmdb
    from scipy.stats import wilcoxon
    sys.path.insert(0, str(ROOT))
    from structures import annotate, RULES
    table = pd.read_parquet(OUT/'all_test_predictions.parquet')
    ids = sorted(table.pdb_id)
    source_env = lmdb.open(str(ROOT/'data/PDBbind_chain_lmdb_esm_gernabind_v2'), readonly=True, lock=False, readahead=False)
    pocket_env = lmdb.open(str(ROOT/'data/LP_PDBBind_MSA_v9/complex_cache_full/test/complexes.lmdb'), readonly=True, lock=False, readahead=False)
    def get_labels(pid):
        with source_env.begin() as tx:
            raw = tx.get((pid+'_protein').encode())
        with pocket_env.begin() as tx:
            rawp = tx.get((pid+'_protein').encode())
        require(raw is not None and rawp is not None, 'missing structure cache: '+pid)
        return annotate(pickle.loads(raw), pickle.loads(rawp))
    # Fixed-ID timing pilot determines only annotation workload, not outcomes.
    pilot = {}
    failures = []
    # Warm imports and disk decoder before measuring per-complex annotation.
    try:
        get_labels(ids[0])
    except Exception:
        pass
    start = time.monotonic()
    for pid in ids[:20]:
        try:
            pilot[pid] = get_labels(pid)
        except Exception as e:
            failures.append({'pdb_id': pid, 'reason': str(e)})
    seconds = (time.monotonic()-start)/20
    evaluated = ids if seconds<.1 else stratified_ids(table)
    write(OUT/'interaction_cohort.json', {'ids': evaluated, 'pilot_seconds_per_complex': seconds,
          'selection': 'all' if len(evaluated)==4291 else '10 equal-size affinity-quantile strata, 50 random samples each', 'seed': 20261001})
    detailed = OUT/'detailed_npz'
    detailed.mkdir(exist_ok=True)
    pair_rows, cross_rows = [], []
    try:
        for i, pid in enumerate(ids):
            with np.load(OUT/'inference/full'/(pid+'.npz'), allow_pickle=False) as archive:
                full = {k: archive[k] for k in archive.files}
            pocket = full['memory_in_pocket'].astype(bool)
            length, pocket_n = len(pocket), int(pocket.sum())
            for kind in ('raw','value_weighted'):
                for q, curve in zip(('G','P','L'), full['cm_'+kind]):
                    inside, distal, mol = float(curve[:-1][pocket].sum()), float(curve[:-1][~pocket].sum()), float(curve[-1])
                    cross_rows.append({'pdb_id': pid, 'query': q, 'kind': kind, 'in_pocket': inside,
                      'distal_non_pocket': distal, 't_mol': mol, 'pocket_length_ratio': pocket_n/length,
                      'density_ratio': (inside/pocket_n)/(distal/(length-pocket_n)) if distal>0 and length>pocket_n else None,
                      'protein_side_distal_fraction': distal/(inside+distal) if inside+distal>0 else None})
            if pid not in evaluated:
                continue
            try:
                labels = pilot[pid] if pid in pilot else get_labels(pid)
                with np.load(OUT/'inference/3d'/(pid+'.npz'), allow_pickle=False) as a:
                    three = a['interface_attention']
                require(three.shape==full['interface_attention'].shape, 'Full/3D attention shape mismatch')
                dist, truth = labels['distance'], labels['interaction_types']>0
                require(full['interface_attention'].shape[1:]==dist.shape, 'structure/attention shape mismatch')
                arrays = dict(labels, **full, interface_attention_3d=three)
                np.savez_compressed(detailed/(pid+'.npz'), **arrays)
                scorers = {'distance': 1/np.maximum(dist, 1e-6)}
                for model, a in [('full',full['interface_attention']),('3d',three)]:
                    for layer in range(4):
                        scorers[model+'_layer'+str(layer+1)] = a[layer]
                    scorers[model+'_mean'] = a.mean(0)
                for granularity in ('pair','residue'):
                    valid = dist<=6
                    y = truth[valid] if granularity=='pair' else truth.any(1)
                    for scorer, s in scorers.items():
                        if granularity=='pair':
                            v = s[valid]
                        else:
                            v = 1/np.maximum(dist.min(1),1e-6) if scorer=='distance' else s.sum(1)
                        values = score_binary(y, v, 10 if granularity=='pair' else 5)
                        if values is not None:
                            pair_rows.append(dict(pdb_id=pid, granularity=granularity, scorer=scorer, **values))
            except Exception as e:
                failures.append({'pdb_id': pid, 'reason': str(e)})
            if i%100==0:
                print(json.dumps({'processed': i+1, 'total': len(ids)}), flush=True)
    finally:
        source_env.close()
        pocket_env.close()
    cross = pd.DataFrame(cross_rows)
    cross.to_parquet(OUT/'cross_modal_summary.parquet', index=False)
    frame = pd.DataFrame(pair_rows)
    require(len(frame)>0, 'no interaction annotations succeeded')
    frame.to_parquet(OUT/'interaction_per_complex.parquet', index=False)
    summary, comparisons = {}, []
    for (gran, scorer), group in frame.groupby(['granularity','scorer']):
        summary[gran+'/'+scorer] = {m: distribution(group[m]) for m in ('AUROC','AUPRC','EF')}
    for gran in ('pair','residue'):
        part = frame[frame.granularity.eq(gran)]
        for layer in ['layer1','layer2','layer3','layer4','mean']:
            for baseline in ('distance','3d_'+layer):
                a = part[part.scorer.eq('full_'+layer)].set_index('pdb_id')
                b = part[part.scorer.eq(baseline)].set_index('pdb_id')
                common = sorted(set(a.index)&set(b.index))
                for m in ('AUROC','AUPRC','EF'):
                    delta = a.loc[common,m].to_numpy()-b.loc[common,m].to_numpy()
                    comparisons.append({'granularity': gran, 'full': 'full_'+layer, 'baseline': baseline, 'metric': m,
                      'n': len(delta), 'mean_difference': float(delta.mean()) if len(delta) else None,
                      'p_two_sided': (1. if np.all(delta==0) else float(wilcoxon(delta, alternative='two-sided')[1])) if len(delta) else None})
    cm = {kind+'/'+query: {m: distribution(g[m].dropna()) for m in
          ('in_pocket','distal_non_pocket','t_mol','density_ratio','protein_side_distal_fraction','pocket_length_ratio')}
          for (kind,query), g in cross.groupby(['kind','query'])}
    weights = np.asarray(read(OUT/'lambda_weights.json')['full'])
    lambdas = [{'layer': i+1, 'heads': w.tolist(), 'mean': float(w.mean()), 'sd': float(w.std()),
                'min': float(w.min()), 'max': float(w.max()), 'all_heads_nonzero': bool(np.all(w!=0))} for i,w in enumerate(weights)]
    successful = [p.stem for p in detailed.glob('*.npz') if p.stem in evaluated]
    write(OUT/'mechanistic_stats.json', {'count_common': len(ids), 'annotation_rules': RULES,
          'N_requested': len(evaluated), 'N_evaluated': len(successful), 'annotation_failures': failures,
          'cross_modal': cm, 'interaction': summary, 'wilcoxon': comparisons, 'lambda': lambdas,
          'layer_selection': 'select highest mean pair AUROC among four layers and mean; exploratory, not confirmatory',
          'p_values': 'two-sided paired Wilcoxon; unadjusted across prespecified layer/metric comparisons'})
    print('mechanistic statistics complete: %d annotated complexes' % len(successful))


if __name__=='__main__':
    main()
