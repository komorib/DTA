"""Fixed inputs and fail-closed validation for the manuscript case study."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/case_study'
SNAPSHOT = ROOT / '.codex_runtime/fullchain-molformer-early-kv-v1-20261112'
TRAIN = ROOT / '.codex_runtime/molformer-early-kv-gpu7-20261112_222241-63318'
MANIFEST = ROOT / 'data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/test_manifest.json'
MOLECULES = ROOT / '.codex_runtime/random-molformer-coldstart-gpu7-20261110_085516-83204/molformer_cache'
ABLATION = ROOT / '.codex_runtime/modality-ablation-lp-v1-gpu7'
READINESS = ROOT / '.codex_runtime/modality-ablation-lp-v1-cpu-ready/readiness.json'
PATHS = {'full': ROOT / '.codex_runtime/early-kv-full-model-test-gpu7-20261117/test_predictions.npz'}
for name in ('1d', '3d'):
    PATHS[name] = ROOT / ('.codex_runtime/modality-ablation-lp-v1-test-gpu7/%s_only/test_predictions.npz' % name)
for name, folder in [('TANKBind', 'tankbind'), ('CASTER', 'caster'), ('3DProtDTA', '3dprot'),
                     ('GraphDTA', 'graphdta'), ('DeepDTAGen', 'deepdtagen'), ('AttentionMGT', 'attentionmgt')]:
    PATHS[name] = ROOT / ('Model/LP_PDBBind_ExternalFair_v1/%s_seed42/test_predictions.npz' % folder)
TARGET = dict(CI=.6899, RMSE=1.4398, MAE=1.1371, Pearson=.5695, Spearman=.5412)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def pdb(key):
    return str(key).lower().removesuffix('_protein') if hasattr(str, 'removesuffix') else str(key).lower().replace('_protein', '')


def load_npz(path):
    with np.load(str(path), allow_pickle=False) as a:
        keys = [pdb(k) for k in a['keys'].astype(str)]
        if 'labels' in a.files:
            y = a['labels'].astype(float)
        else:
            official = pd.read_csv(ROOT / 'data/LP_PDBBind.csv').set_index('Unnamed: 0')
            y = official.loc[keys, 'value'].to_numpy(float)
        p = a['predictions'].astype(float)
    require(len(keys) == len(set(keys)) and y.shape == p.shape == (len(keys),), 'invalid keys/shapes: %s' % path)
    require(np.isfinite(y).all() and np.isfinite(p).all(), 'nonfinite predictions: %s' % path)
    return pd.DataFrame({'pdb_id': keys, 'y_true': y, 'prediction': p}).set_index('pdb_id')


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    n, c = 0, 0.
    for i in range(len(y)):
        dy, dp = y[i] - y[i+1:], p[i] - p[i+1:]
        valid = np.abs(dy) > 1e-8
        n += int(valid.sum())
        c += ((dy[valid] * dp[valid]) > 0).sum() + .5 * (np.abs(dp[valid]) <= 1e-8).sum()
    return dict(CI=float(c/n), RMSE=float(np.sqrt(np.mean((y-p)**2))),
                MAE=float(np.mean(np.abs(y-p))), Pearson=float(np.corrcoef(y, p)[0, 1]),
                Spearman=float(spearmanr(y, p)[0]))


def sanity(values):
    require(all(abs(values[k]-v) <= 1e-4 for k, v in TARGET.items()),
            'STOP: Full common-set metrics differ from manuscript: %s' % values)


def archived_table():
    frames = {k: load_npz(p) for k, p in PATHS.items()}
    # The external comparison defines the common cohort; ablations must cover it.
    ids = sorted(set.intersection(*(set(f.index) for k, f in frames.items() if k not in ('1d', '3d'))))
    require(len(ids) == 4291, 'common cohort must contain 4291 IDs')
    key_hash = hashlib.sha256('\n'.join(k+'_protein' for k in ids).encode()).hexdigest()
    require(key_hash == 'c4a475c98d08b6c347c8fc0c4298c7d2c4197e7400bc47733b7c98087df0517f', 'common cohort identity changed')
    out = pd.DataFrame(index=ids)
    out.index.name = 'pdb_id'
    out['y_true'] = frames['full'].loc[ids, 'y_true']
    for name, frame in frames.items():
        require(set(ids) <= set(frame.index), 'missing common IDs: '+name)
        require(np.allclose(frame.loc[ids, 'y_true'], out.y_true, rtol=0, atol=1e-5), 'label mismatch: '+name)
        out['y_'+name] = frame.loc[ids, 'prediction']
        out['abs_err_'+name] = np.abs(out['y_'+name]-out.y_true)
    sanity(metrics(out.y_true, out.y_full))
    metadata = pd.read_csv(ROOT / 'test_complex_coldness (1).csv').set_index('pdb_id')
    require(metadata.index.is_unique, 'duplicate coldness keys')
    out = out.join(metadata[['resolution', 'max_train_identity', 'max_train_tanimoto', 'header', 'target_group_id']])
    out = out.rename(columns={'max_train_identity': 'train_max_seq_id_official', 'max_train_tanimoto': 'train_max_tanimoto_official', 'header': 'target_name'})
    # Supplied similarities reference all official train rows, not the 11037 model rows.
    index = pd.read_csv(ROOT / 'data/LP_PDBBind.csv', dtype={'Unnamed: 0': str})
    index['pdb_id'] = index['Unnamed: 0'].str.lower()
    index = index.set_index('pdb_id')
    out['sequence'] = index.loc[ids, 'seq']
    out['sequence_hash'] = [hashlib.sha256(str(v).encode()).hexdigest() for v in out.sequence]
    out['smiles'] = index.loc[ids, 'smiles']
    return out.reset_index()


def require_inference():
    record = read(OUT / 'inference_complete.json')
    require(record['status'] == 'passed' and record['count_common'] == 4291, 'inference gate not passed')
    sanity(record['metrics']['full'])
    for name, digest in record['output_sha256'].items():
        require(sha(OUT / name) == digest, 'inference output changed: '+name)
    return record
