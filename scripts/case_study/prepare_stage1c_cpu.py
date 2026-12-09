"""Freeze the requested affinity-decile cohort before running any new inference."""
from concurrent.futures import ThreadPoolExecutor
from supplement_common import *


def main():
    initialize()
    path = SUPPLEMENT / 'cohort_sample_100.csv'
    if path.exists():
        audit = read(SUPPLEMENT / 'sampling_audit.json')
        require(audit['sample_sha256'] == sha(path) and audit['seed'] == 20261001, 'sample changed')
        print('Verified existing fixed 100-complex sample', flush=True)
        return
    source = pd.read_parquet(STAGE1 / 'all_test_predictions.parquet')[['pdb_id','y_true']].sort_values('pdb_id').reset_index(drop=True)
    bins, edges = pd.qcut(source.y_true, 10, labels=False, retbins=True)
    require(len(edges) == 11, 'ten affinity quantile strata required')
    source['affinity_decile'] = bins.astype(int)+1
    def labels(pid):
        with np.load(STAGE1 / 'detailed_npz' / (pid+'.npz'), allow_pickle=False) as a:
            truth = a['interaction_types'].any(axis=1)
        return len(truth), int(truth.sum())
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        counts = list(pool.map(labels, source.pdb_id))
    source['pocket_residues'] = [n for n,p in counts]
    source['interaction_residues'] = [p for n,p in counts]
    source['eligible'] = source.interaction_residues.gt(0) & source.interaction_residues.lt(source.pocket_residues)
    rng, samples = np.random.default_rng(20261001), []
    for decile, group in source.groupby('affinity_decile', sort=True):
        eligible = group[group.eligible]
        require(len(eligible) >= 10, 'insufficient nondegenerate samples in decile '+str(decile))
        indices = rng.choice(eligible.index.to_numpy(), size=10, replace=False)
        samples.append(source.loc[indices])
    sample = pd.concat(samples).sort_values(['affinity_decile','pdb_id']).reset_index(drop=True)
    require(len(sample) == 100 and sample.pdb_id.is_unique, 'invalid cohort')
    source.to_csv(SUPPLEMENT / 'sampling_frame.csv', index=False)
    sample.to_csv(path, index=False)
    labels_rows, hashes = [], {}
    for pid in sample.pdb_id:
        p = STAGE1 / 'detailed_npz' / (pid+'.npz')
        hashes[pid] = sha(p)
        with np.load(p, allow_pickle=False) as a:
            truth = a['interaction_types'].any(axis=1)
            for i, value in enumerate(truth):
                labels_rows.append(dict(pdb_id=pid, pocket_index=i, has_geometric_interaction=bool(value),
                    pocket_chain_index=int(a['pocket_chain_index'][i]), pocket_sequence_position=int(a['pocket_sequence_position'][i])))
    pd.DataFrame(labels_rows).to_parquet(SUPPLEMENT / 'cohort_residue_labels.parquet', index=False)
    write(SUPPLEMENT / 'sampling_audit.json', dict(status='passed', seed=20261001, population=4291, N=100,
        quantile_edges=edges.tolist(), sample_per_decile=10, eligible=int(source.eligible.sum()), excluded=int((~source.eligible).sum()),
        method='pandas.qcut on all 4291 y_true; then exclude zero/all-positive contact labels; numpy.default_rng choice without replacement, 10 per stratum in sorted PDB order.',
        sample_sha256=sha(path), labels_sha256=sha(SUPPLEMENT / 'cohort_residue_labels.parquet'), source_npz_sha256=hashes,
        source_predictions_sha256=sha(STAGE1 / 'all_test_predictions.parquet'),
        total_residue_interventions=len(labels_rows)))
    verify_inputs()
    print('Prepared fixed N=100 cohort; residue interventions='+str(len(labels_rows)), flush=True)


if __name__ == '__main__':
    main()
