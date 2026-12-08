"""Release downstream analysis only after all fresh predictions pass."""
from common import *


def main():
    table = pd.read_parquet(OUT/'archived_predictions.parquet')
    records = {}
    for name in ('full', '1d', '3d'):
        directory = OUT/'inference'/name
        records[name] = read(directory/'complete.json')
        require(records[name]['status']=='passed', 'failed fresh inference: '+name)
        require(sha(directory/'predictions.npz')==records[name]['prediction_sha256'], 'fresh inference archive changed')
        frame = load_npz(directory/'predictions.npz')
        table['y_'+name] = table.pdb_id.map(frame.prediction)
        require(table['y_'+name].notna().all(), 'missing fresh predictions')
        table['abs_err_'+name] = np.abs(table['y_'+name]-table.y_true)
    values = {n: metrics(table.y_true, table['y_'+n]) for n in records}
    sanity(values['full'])
    table.to_parquet(OUT/'all_test_predictions.parquet', index=False)
    full = read(OUT/'inference/full/complete.json')
    write(OUT/'lambda_weights.json', {'full': full['geometry_head_scales'],
          '3d': records['3d']['geometry_head_scales'], 'definition': 'learned pair_scale, signed per-head multiplier'})
    write(OUT/'inference_complete.json', {'status': 'passed', 'count_common': len(table), 'metrics': values,
          'output_sha256': {n: sha(OUT/n) for n in ('all_test_predictions.parquet', 'lambda_weights.json')},
          'models': records})
    print(json.dumps(values, indent=2))


if __name__=='__main__':
    main()
