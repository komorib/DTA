"""Six prescribed frozen-Full pathway conditions on the 4291 common test IDs."""
import time

from causal_common import *


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    import torch
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '7', 'use the agreed GPU 7')
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'exactly GPU 7 must be visible')
    cpu_check = read(CAUSAL / 'cpu_intervention_check.json')
    require(cpu_check['status'] == 'passed' and cpu_check['checkpoint_sha256'] == CHECKPOINT_SHA256, 'CPU intervention check required')
    require(all(sha(Path(__file__).with_name(name)) == digest for name,digest in cpu_check['code_sha256'].items()),
            'CPU-validated intervention code changed; rerun check_stage1b_cpu.py')
    require_inference()
    verify_seal()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    model, data, loader, mean, std = setup()
    model.to('cuda:0').eval()
    model.requires_grad_(False)
    before = state_digest(model)
    reference = pd.read_parquet(STAGE1 / 'all_test_predictions.parquet').set_index('pdb_id')
    code = {name: sha(Path(__file__).with_name(name)) for name in
            ('causal_common.py', '06_causal_pathway_ablation.py')}
    identity = dict(checkpoint_sha256=CHECKPOINT_SHA256, source_predictions_sha256=sha(STAGE1 / 'all_test_predictions.parquet'),
                    label_mean=mean, label_std=std, code_sha256=code,
                    precision='Original native-test batches; CUDA BF16 autocast; final output converted to FP64 before denormalization.')
    run_path = CAUSAL / 'pathway_run_identity.json'
    if run_path.exists():
        require(read(run_path) == identity, 'pathway resume inputs/code differ')
    else:
        write(run_path, identity)
    baseline_path = CAUSAL / 'baseline_intact.parquet'
    baseline_gate = CAUSAL / 'baseline_sanity.json'
    started = time.monotonic()
    try:
        # No perturbed forward executes until the complete intact cohort passes.
        if baseline_gate.exists():
            gate = read(baseline_gate)
            require(gate['status'] == 'passed' and gate['predictions_sha256'] == sha(baseline_path), 'invalid intact baseline cache')
            baseline = pd.read_parquet(baseline_path).set_index('pdb_id')
            sanity(gate['metrics'])
        else:
            rows = []
            for index, original in enumerate(loader):
                batch = to_device(original, 'cuda:0')
                values = original_output(model, batch, mean, std)
                for key, value in zip(original['keys'], values):
                    pid = pdb(key)
                    if pid in reference.index:
                        rows.append(dict(pdb_id=pid, y_true=float(reference.loc[pid, 'y_true']), baseline_intact=float(value)))
                if index % 25 == 0:
                    print(json.dumps(dict(condition='baseline_intact', native_batches=index+1, common_predictions=len(rows))), flush=True)
            baseline = pd.DataFrame(rows).set_index('pdb_id').sort_index()
            require(baseline.index.is_unique and set(baseline.index) == set(reference.index), 'intact baseline cohort differs')
            values = metrics(baseline.y_true.to_numpy(), baseline.baseline_intact.to_numpy())
            sanity(values)
            maximum = float(np.max(np.abs(baseline.baseline_intact - reference.loc[baseline.index, 'y_full'])))
            require(maximum <= 1e-5, 'intact predictions differ from sealed Full: ' + str(maximum))
            baseline.reset_index().to_parquet(baseline_path, index=False)
            write(baseline_gate, dict(status='passed', count_common=len(baseline), metrics=values,
                max_abs_difference_vs_stage1=maximum, predictions_sha256=sha(baseline_path), **identity))
            print('PASS: intact full-test sanity gate; starting five perturbations', flush=True)
        shards = CAUSAL / 'pathway_shards'
        shards.mkdir(exist_ok=True)
        frames = []
        for index, original in enumerate(loader):
            selected = [(row, pdb(key)) for row, key in enumerate(original['keys']) if pdb(key) in reference.index]
            if not selected:
                continue
            path = shards / ('batch_%05d.parquet' % index)
            record_path = path.with_suffix('.json')
            if path.exists() and record_path.exists():
                record = read(record_path)
                require(record['native_keys'] == list(original['keys']) and record['sha256'] == sha(path)
                        and record['run_identity_sha256'] == sha(run_path), 'stale pathway batch shard')
                frame = pd.read_parquet(path)
            else:
                batch = to_device(original, 'cuda:0')
                frame = pd.DataFrame([dict(pdb_id=pid) for _, pid in selected])
                for arm in ARMS[1:]:
                    with Intervention(model, batch, arm):
                        values = original_output(model, batch, mean, std)
                    frame[arm] = [float(values[row]) for row, _ in selected]
                require(np.isfinite(frame[list(ARMS[1:])].to_numpy()).all(), 'nonfinite perturbed final predictions')
                frame.to_parquet(path, index=False)
                write(record_path, dict(native_keys=list(original['keys']), sha256=sha(path),
                                        run_identity_sha256=sha(run_path)))
            require(frame.pdb_id.tolist() == [pid for _, pid in selected], 'pathway shard sample order differs')
            frames.append(frame)
            if index % 25 == 0:
                print(json.dumps(dict(condition='five_pathway_perturbations', native_batches=index+1,
                                      common_predictions=sum(len(f) for f in frames))), flush=True)
        perturbed = pd.concat(frames).set_index('pdb_id')
        require(perturbed.index.is_unique and set(perturbed.index) == set(reference.index), 'perturbation cohort differs')
        result = baseline.join(perturbed).sort_index().reset_index()
        result.to_parquet(CAUSAL / 'causal_pathway_preds.parquet', index=False)
        result.to_csv(CAUSAL / 'causal_pathway_preds.csv', index=False)
        require(state_digest(model) == before, 'frozen model state changed')
        verify_seal()
        write(CAUSAL / 'pathway_complete.json', dict(status='passed', count_common=len(result), conditions=list(ARMS),
            predictions_sha256=sha(CAUSAL / 'causal_pathway_preds.parquet'), model_state_unchanged=True,
            stage1_seal_unchanged=True, scope=PATHWAY_SCOPE, wall_seconds=time.monotonic()-started, **identity))
        print('All six pathway conditions complete', flush=True)
    finally:
        close_data(data, loader)


if __name__ == '__main__':
    main()
