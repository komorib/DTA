#!/usr/bin/env python3
"""Independently audit the sealed four-threshold results, without model calls.

Run in the pinned Biopython 1.79 environment after status.json says passed.
Only final_validation.json is written.  No producer/consumer/optimized alignment
module is imported, and no new train/test comparisons are selected: each saved
nonempty witness is replayed once per unique normalized query with Bio.Align.
"""

import csv
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from Bio import Align, __version__ as BIO_VERSION
from Bio.Align import substitution_matrices
from scipy.stats import pearsonr, rankdata


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/lp_pdbbind_similarity_thresholds_20261213"
THRESHOLDS = (30, 35, 40, 45)
METRICS = ("CI", "RMSE", "MAE", "Pearson", "Spearman")
COUNTS = dict(raw_test=4860, model_test=4751, train=11037, unique_queries=2633)
ALPHABET = "ARNDCQEGHILKMFPSTWYVBZX*"
INPUTS = {
    "source_csv": "data/LP_PDBBind.csv",
    "train_manifest": "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/train_manifest.json",
    "test_manifest": "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/test_manifest.json",
    "split_summary": "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/split_summary.json",
    "imported_index": "external_benchmarks/imported_index_20260721/index.pkl",
    "predictions": ".codex_runtime/early-kv-full-model-test-gpu7-20261117/test_predictions.npz",
    "full_summary": ".codex_runtime/early-kv-full-model-test-gpu7-20261117/summary.json",
    "checkpoint": ".codex_runtime/molformer-early-kv-gpu7-20261112_222241-63318/aligned_msa/best.pt",
}
PINNED_SHA256 = {
    "source_csv": "121ca090fede90ec87b214ddae939f2c37803b2ab7b36be6933819b29216f93a",
    "train_manifest": "def47b0307750099bcd8accc17ac5c6960d4d92ffc789daac2cadb10faf55213",
    "test_manifest": "f8741d40837568c552ca0bd3725e0b079ba855d56d2a663c0bb95c4bc09c95b8",
    "imported_index": "b89eeb580aa7727502be55fdb0222eac25b9f21a74488b6d1ef1f9fe674b112b",
    "predictions": "66136961dca14d5a16b85d0096abd12861206bdfdf2c8e83b7aee98d5cc5ea46",
    "checkpoint": "f5ecc499732ad62503b73b64d1488b1aa19032c052208d33ee6db4c2dee437ad",
}
LABEL_FIELDS = (
    "pdb_id", "sequence_sha256", "sequence_length", "identity_lower_bound",
    "identity_upper_bound", "max_identity_exact", "similarity_status",
    "witness_train_pdb_id", "witness_matches", "witness_alignment_length",
    "le_30", "le_35", "le_40", "le_45", "prediction_available",
    "prediction_exclusion_reason",
)
JOIN_FIELDS = ("pdb_id", "lmdb_key", "y_true", "prediction") + LABEL_FIELDS[1:]
METRIC_FIELDS = ("threshold_pct", "N_raw_test", "N_evaluated", "N_no_prediction") + METRICS
JSON_SEALS = {
    "protocol.json": "protocol_sha256",
    "input_audit.json": "input_audit_sha256",
    "label_complete.json": "label_complete_sha256",
}
ARCHIVE_NAME = "LP_PDBBind_similarity_30_35_40_45_RESULTS_ONLY_20261213.zip"
ARCHIVE_FILES = (
    "test_similarity_labels.csv", "protocol.json", "input_audit.json",
    "label_complete.json", "full_predictions_with_similarity.csv",
    "full_predictions_with_similarity.parquet", "threshold_metrics.csv",
    "RESULTS.md", "status.json", "MANIFEST.json",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reject_constant(value):
    raise ValueError("nonfinite JSON constant: " + value)


def finite_json(value):
    if isinstance(value, dict):
        for item in value.values():
            finite_json(item)
    elif isinstance(value, list):
        for item in value:
            finite_json(item)
    elif isinstance(value, float):
        require(math.isfinite(value), "nonfinite JSON number")


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject_constant)
    require(isinstance(value, dict), "JSON object expected: " + str(path))
    finite_json(value)
    return value


def rows(path, expected_fields=None):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        require(fields and len(fields) == len(set(fields)), "CSV fields invalid: " + str(path))
        if expected_fields is not None:
            require(set(fields) == set(expected_fields), "CSV schema differs: " + str(path))
        result = list(reader)
    require(all(None not in row and all(v is not None for v in row.values()) for row in result),
            "ragged CSV: " + str(path))
    return result


def missing(value):
    return value is None or (isinstance(value, str) and not value.strip())


def number(value, optional=False):
    if optional and missing(value):
        return None
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("invalid numeric field: %r" % value) from error
    require(result.is_finite(), "nonfinite numeric field")
    return result


def integer(value, optional=False):
    result = number(value, optional)
    if result is None:
        return None
    require(result == int(result), "noninteger count")
    return int(result)


def boolean(value):
    normalized = str(value).strip().lower()
    require(normalized in {"true", "false", "1", "0"}, "invalid Boolean: %r" % value)
    return normalized in {"true", "1"}


def close(actual, expected, label, tolerance=1e-12):
    if expected is None:
        require(actual is None, "expected unavailable value: " + label)
    else:
        require(actual is not None and math.isfinite(float(actual))
                and math.isclose(float(actual), float(expected), rel_tol=tolerance, abs_tol=tolerance),
                "numeric mismatch: " + label)


def normalize(sequence):
    return "".join(c if c in ALPHABET else "X" for c in str(sequence).replace(":", ""))


def pdb_id(key):
    require(str(key).endswith("_protein"), "unexpected model LMDB key")
    return str(key)[:-8]


def fixed_inputs(status):
    paths = {name: ROOT / relative for name, relative in INPUTS.items()}
    hashes = {}
    for name, path in paths.items():
        hashes[name] = sha256(path)
        if name in PINNED_SHA256:
            require(hashes[name] == PINNED_SHA256[name], "frozen input changed: " + name)
        recorded = status["inputs"][name]
        require(recorded["sha256"] == hashes[name] and recorded["bytes"] == path.stat().st_size
                and Path(recorded["path"]).resolve() == path.resolve(),
                "status input identity differs: " + name)
    source_rows = rows(paths["source_csv"])
    source = {row["Unnamed: 0"]: row for row in source_rows}
    require(len(source) == len(source_rows), "duplicate source IDs")
    raw_ids = {pid for pid, row in source.items() if row["new_split"] == "test"}
    require(len(raw_ids) == COUNTS["raw_test"], "raw test count differs")
    manifests = {name: read_json(paths[name + "_manifest"]) for name in ("train", "test")}
    ids = {}
    for split, expected in (("train", COUNTS["train"]), ("test", COUNTS["model_test"])):
        manifest = manifests[split]
        require(manifest["split"] == split and manifest["split_method"] == "lp_pdbbind_official",
                "model manifest split differs")
        ids[split] = [pdb_id(sample["lmdb_key"]) for sample in manifest["samples"]]
        require(len(ids[split]) == len(set(ids[split])) == expected, "model manifest count differs")
        for pid, sample in zip(ids[split], manifest["samples"]):
            require(pid in source and source[pid]["new_split"] == split,
                    "model/source membership differs: " + pid)
            require(float(source[pid]["value"]) == float(sample["label"]),
                    "model/source true label differs: " + pid)
    require(set(ids["test"]) <= raw_ids and not set(ids["test"]) & set(ids["train"]),
            "model membership differs")
    with np.load(paths["predictions"], allow_pickle=False) as archive:
        keys = archive["keys"].astype(str).tolist()
        truth = np.asarray(archive["labels"], dtype=np.float64)
        prediction = np.asarray(archive["predictions"], dtype=np.float64)
    require(keys == [sample["lmdb_key"] for sample in manifests["test"]["samples"]],
            "fixed prediction order differs")
    require(truth.shape == prediction.shape == (COUNTS["model_test"],)
            and np.isfinite(truth).all() and np.isfinite(prediction).all(), "fixed predictions invalid")
    require(np.array_equal(truth, np.asarray([sample["label"] for sample in manifests["test"]["samples"]])),
            "fixed prediction true labels differ")
    summary = read_json(paths["full_summary"])
    require(summary["checkpoint"]["sha256"] == hashes["checkpoint"]
            and summary["prediction_sha256"] == hashes["predictions"]
            and summary["test_manifest"]["sha256"] == hashes["test_manifest"],
            "fixed Full inference source differs")
    require(summary["status"] == "fixed_early_kv_full_model_test_complete"
            and summary["test_count"] == len(keys) and summary["optimizer_steps"] == 0
            and summary["test_used_for_selection"] is False and summary["model_state_unchanged"] is True,
            "fixed Full inference seal differs")
    training_path = Path(summary["training_summary"]["path"])
    training_hash = sha256(training_path)
    require(training_hash == summary["training_summary"]["sha256"]
            == status["inputs"]["training_summary"]["sha256"], "training summary seal differs")
    training = read_json(training_path)
    require(training["training_config"]["manifests"]["train"]["sha256"] == hashes["train_manifest"]
            and training["aligned_msa"]["checkpoint"]["sha256"] == hashes["checkpoint"],
            "actual checkpoint training reference differs")
    return dict(source=source, raw_ids=raw_ids, train_ids=set(ids["train"]),
                test_ids=ids["test"], keys=keys, truth=truth, prediction=prediction,
                hashes=hashes, full_summary=summary)


def label_record(row):
    result = dict(row)
    for field in ("sequence_length", "witness_matches", "witness_alignment_length"):
        result[field] = integer(row[field], optional=field != "sequence_length")
    for field in ("identity_lower_bound", "identity_upper_bound", "max_identity_exact"):
        result[field] = number(row[field], optional=field == "max_identity_exact")
    for field in ("prediction_available",) + tuple("le_%d" % t for t in THRESHOLDS):
        result[field] = boolean(row[field])
    for field in ("pdb_id", "sequence_sha256", "similarity_status", "witness_train_pdb_id",
                  "prediction_exclusion_reason"):
        result[field] = "" if row[field] is None else str(row[field]).strip()
    return result


def official_path(aligner, matrix, query, target):
    alignment = aligner.align(query, target)[0]
    path = alignment.path
    require(path[0] == (0, 0) and path[-1] == (len(query), len(target)), "nonglobal oracle path")
    matches = length = 0
    score = 0.0
    for (a, b), (c, d) in zip(path, path[1:]):
        dx, dy = c - a, d - b
        require(dx >= 0 and dy >= 0 and max(dx, dy) > 0, "invalid oracle step")
        length += max(dx, dy)
        if dx and dy:
            require(dx == dy, "oracle diagonal has unequal lengths")
            matches += sum(x == y for x, y in zip(query[a:c], target[b:d]))
            score += sum(matrix[x, y] for x, y in zip(query[a:c], target[b:d]))
        else:
            score += -10.0 - 0.5 * (max(dx, dy) - 1)
    require(score == alignment.score, "independent path score differs from Bio.Align score")
    return score, matches, length


def check_labels(inputs):
    require(BIO_VERSION == "1.79", "use the pinned Biopython 1.79 first-path convention")
    raw = rows(OUT / "test_similarity_labels.csv", LABEL_FIELDS)
    labels = {row["pdb_id"]: label_record(row) for row in raw}
    require(len(raw) == len(labels) == COUNTS["raw_test"] and set(labels) == inputs["raw_ids"],
            "raw similarity labels differ from original test")
    matrix = substitution_matrices.load("BLOSUM62")
    aligner = Align.PairwiseAligner(mode="global", open_gap_score=-10.0, extend_gap_score=-0.5)
    aligner.substitution_matrix = matrix
    require(aligner.epsilon == 1e-6, "unexpected oracle tie epsilon")
    by_sequence = {}
    checked_witnesses = no_witnesses = witness_rows = 0
    predicted = set(inputs["test_ids"])
    invariant_fields = tuple(field for field in LABEL_FIELDS if field not in {
        "pdb_id", "prediction_available", "prediction_exclusion_reason"})
    for pid, row in labels.items():
        query = normalize(inputs["source"][pid]["seq"])
        require(query and row["sequence_sha256"] == hashlib.sha256(query.encode("ascii")).hexdigest()
                and row["sequence_length"] == len(query), "query sequence identity differs: " + pid)
        lower, upper, exact = (row[field] for field in
                               ("identity_lower_bound", "identity_upper_bound", "max_identity_exact"))
        require(Decimal(0) <= lower <= upper <= Decimal(1), "invalid certified identity interval: " + pid)
        require(exact is None or lower <= exact <= upper, "exact maximum outside bounds: " + pid)
        flags = [row["le_%d" % t] for t in THRESHOLDS]
        require(flags == sorted(flags), "threshold labels not nested: " + pid)
        for threshold, flag in zip(THRESHOLDS, flags):
            require(upper <= Decimal(threshold) / 100 if flag else lower > Decimal(threshold) / 100,
                    "uncertified threshold label: " + pid)
        require(row["prediction_available"] == (pid in predicted), "prediction availability differs: " + pid)
        require(not row["prediction_exclusion_reason"] if pid in predicted else bool(row["prediction_exclusion_reason"]),
                "prediction exclusion reason missing: " + pid)
        signature = tuple(row[field] for field in invariant_fields)
        qhash = row["sequence_sha256"]
        if qhash in by_sequence:
            require(by_sequence[qhash] == signature, "same query has inconsistent labels/bounds/witness: " + pid)
            if row["witness_train_pdb_id"]:
                witness_rows += 1
            continue
        by_sequence[qhash] = signature
        witness = row["witness_train_pdb_id"]
        if witness:
            require(witness in inputs["train_ids"], "witness outside actual training set: " + pid)
            target = normalize(inputs["source"][witness]["seq"])
            _, matches, aligned_length = official_path(aligner, matrix, query, target)
            require(matches == row["witness_matches"] and aligned_length == row["witness_alignment_length"],
                    "official first-path witness statistics differ: " + pid)
            ratio = matches / aligned_length
            require(float(lower) <= ratio + 1e-12 and ratio <= float(upper) + 1e-12,
                    "official witness outside certified interval: " + pid)
            if exact is not None:
                close(float(exact), ratio, "exact maximum/witness " + pid)
            for threshold, flag in zip(THRESHOLDS, flags):
                if not flag:
                    require(100 * matches > threshold * aligned_length,
                            "false threshold label lacks official integer witness: " + pid)
            checked_witnesses += 1
            witness_rows += 1
        else:
            require(lower == 0 and all(flags) and row["witness_matches"] in (None, 0)
                    and row["witness_alignment_length"] in (None, 0, 1), "invalid witness-free certificate: " + pid)
            no_witnesses += 1
    require(len(by_sequence) == COUNTS["unique_queries"], "unique query count differs")
    return labels, dict(unique_query_witnesses=checked_witnesses, witness_test_rows=witness_rows,
                        unique_queries_without_witness=no_witnesses,
                        independently_reconstructed_alignment_scores=checked_witnesses,
                        witness_integer_statistics_compared=2 * checked_witnesses,
                        duplicate_query_consistency_checks=len(labels) - len(by_sequence))


def equal_label(actual, expected, description):
    for field in LABEL_FIELDS:
        if field in ("identity_lower_bound", "identity_upper_bound", "max_identity_exact"):
            close(actual[field], expected[field], description + ":" + field, tolerance=1e-15)
        else:
            require(actual[field] == expected[field], description + ":" + field)


def check_join(inputs, labels):
    raw = rows(OUT / "full_predictions_with_similarity.csv", JOIN_FIELDS)
    require(len(raw) == COUNTS["model_test"]
            and [row["pdb_id"] for row in raw] == inputs["test_ids"]
            and [row["lmdb_key"] for row in raw] == inputs["keys"], "joined prediction membership/order differs")
    joined = []
    for index, row in enumerate(raw):
        record = label_record(row)
        equal_label(record, labels[row["pdb_id"]], "joined label " + row["pdb_id"])
        record["y_true"], record["prediction"] = float(number(row["y_true"])), float(number(row["prediction"]))
        require(record["y_true"] == inputs["truth"][index]
                and record["prediction"] == inputs["prediction"][index], "joined fixed prediction differs")
        joined.append(record)
    parquet = pd.read_parquet(OUT / "full_predictions_with_similarity.parquet")
    require(list(parquet.columns) == list(JOIN_FIELDS) and len(parquet) == len(joined), "Parquet schema/count differs")
    for index, raw_row in enumerate(parquet.to_dict(orient="records")):
        cleaned = {field: None if pd.isna(value) else value for field, value in raw_row.items()}
        record = label_record(cleaned)
        equal_label(record, joined[index], "Parquet joined row %d" % index)
        require(cleaned["lmdb_key"] == joined[index]["lmdb_key"]
                and cleaned["y_true"] == joined[index]["y_true"]
                and cleaned["prediction"] == joined[index]["prediction"], "Parquet fixed prediction differs")
    return joined


def independent_metrics(truth, prediction):
    """Use sorted true labels for CI and average ranks for Spearman."""
    truth, prediction = np.asarray(truth, dtype=float), np.asarray(prediction, dtype=float)
    require(truth.ndim == 1 and truth.shape == prediction.shape
            and np.isfinite(truth).all() and np.isfinite(prediction).all(), "invalid metric vectors")
    result = {name: None for name in METRICS}
    count = len(truth)
    if not count:
        return result
    errors = [float(a) - float(b) for a, b in zip(truth, prediction)]
    result["RMSE"] = math.sqrt(math.fsum(error * error for error in errors) / count)
    result["MAE"] = math.fsum(abs(error) for error in errors) / count
    order = np.argsort(truth, kind="stable")
    ordered_truth, ordered_prediction = truth[order], prediction[order]
    total = wins = ties = 0
    for index in range(count - 1):
        comparable = ordered_truth[index + 1:] - ordered_truth[index] > 1e-8
        differences = ordered_prediction[index + 1:][comparable] - ordered_prediction[index]
        total += len(differences)
        wins += int(np.count_nonzero(differences > 1e-8))
        ties += int(np.count_nonzero(np.abs(differences) <= 1e-8))
    if total:
        result["CI"] = (wins + 0.5 * ties) / total
    if count >= 2 and np.ptp(truth) > 0 and np.ptp(prediction) > 0:
        result["Pearson"] = float(pearsonr(truth, prediction)[0])
        result["Spearman"] = float(pearsonr(rankdata(truth, method="average"),
                                          rankdata(prediction, method="average"))[0])
    require(all(value is None or math.isfinite(value) for value in result.values()), "nonfinite independent metric")
    return result


def check_metrics(joined, labels, status):
    table = rows(OUT / "threshold_metrics.csv", METRIC_FIELDS)
    require(len(table) == 4 and [integer(row["threshold_pct"]) for row in table] == list(THRESHOLDS),
            "threshold metric rows differ")
    sealed = status["threshold_results"]
    require(len(sealed) == 4, "status threshold metric count differs")
    for index, (threshold, row) in enumerate(zip(THRESHOLDS, table)):
        field = "le_%d" % threshold
        selected = [sample for sample in joined if sample[field]]
        expected_counts = dict(N_raw_test=sum(sample[field] for sample in labels.values()),
                               N_evaluated=len(selected))
        expected_counts["N_no_prediction"] = expected_counts["N_raw_test"] - len(selected)
        require(sealed[index]["threshold_pct"] == threshold, "status threshold order differs")
        for name, expected in expected_counts.items():
            require(integer(row[name]) == expected == sealed[index][name], "threshold count differs: " + name)
        computed = independent_metrics([sample["y_true"] for sample in selected],
                                       [sample["prediction"] for sample in selected])
        for name, expected in computed.items():
            actual = number(row[name], optional=True)
            close(actual, expected, "%d%% CSV %s" % (threshold, name))
            close(sealed[index][name], expected, "%d%% status %s" % (threshold, name))
            reason = status["metric_reasons"][str(threshold)].get(name)
            require(bool(reason) == (expected is None), "metric availability reason differs: " + name)
    return dict(threshold_metric_rows=4, independent_metric_comparisons=4 * len(METRICS),
                independent_threshold_count_comparisons=12)


def check_archive():
    archive_path = OUT / "transfer" / ARCHIVE_NAME
    archive_hash = sha256(archive_path)
    manifest = read_json(OUT / "MANIFEST.json")
    expected = set(ARCHIVE_FILES)
    require(set(manifest["files"]) == expected - {"MANIFEST.json"}, "MANIFEST allowlist differs")
    with zipfile.ZipFile(archive_path) as archive:
        require(len(archive.namelist()) == len(expected) and set(archive.namelist()) == expected,
                "archive allowlist/uniqueness differs")
        require(archive.testzip() is None, "archive CRC failed")
        for name in ARCHIVE_FILES:
            payload = archive.read(name)
            archived_hash = hashlib.sha256(payload).hexdigest()
            require(archived_hash == sha256(OUT / name), "archive differs from OUT: " + name)
            if name != "MANIFEST.json":
                identity = manifest["files"][name]
                require(identity["sha256"] == archived_hash and identity["bytes"] == len(payload),
                        "archive MANIFEST identity differs: " + name)
    receipt = read_json(OUT / "transfer" / (ARCHIVE_NAME + ".receipt.json"))
    require(receipt["status"] == "passed" and receipt["archive"] == ARCHIVE_NAME
            and receipt["sha256"] == archive_hash and receipt["bytes"] == archive_path.stat().st_size
            and sorted(receipt["members"]) == sorted(ARCHIVE_FILES)
            and receipt["manifest_sha256"] == sha256(OUT / "MANIFEST.json"), "archive receipt differs")
    require((OUT / "transfer" / (ARCHIVE_NAME + ".sha256")).read_text().strip()
            == archive_hash + "  " + ARCHIVE_NAME, "archive checksum sidecar differs")
    return archive_hash, dict(archive_members=10, manifest_file_hashes=9)


def main():
    # This is one CPU task; give existing lab work scheduling priority.
    try:
        os.nice(5)
    except OSError:
        pass
    status_path = OUT / "status.json"
    status_hash = sha256(status_path)
    status = read_json(status_path)
    require(status.get("status") == "passed", "formal results are not complete")
    require(status["raw_test_count"] == COUNTS["raw_test"]
            and status["evaluated_test_count"] == COUNTS["model_test"]
            and status["training_reference_count"] == COUNTS["train"]
            and status["unique_query_sequences"] == COUNTS["unique_queries"], "status counts differ")
    for filename, field in JSON_SEALS.items():
        require(status[field] == sha256(OUT / filename), "output JSON checksum differs: " + filename)
        read_json(OUT / filename)
    complete = read_json(OUT / "label_complete.json")
    labels_hash = sha256(OUT / "test_similarity_labels.csv")
    require(complete["status"] == "passed" and complete["labels_sha256"] == labels_hash
            == status["label_input_sha256"], "label completion checksum differs")
    inputs = fixed_inputs(status)
    labels, witness_counts = check_labels(inputs)
    joined = check_join(inputs, labels)
    metric_counts = check_metrics(joined, labels, status)
    archive_hash, archive_counts = check_archive()
    require(sha256(status_path) == status_hash and sha256(OUT / "test_similarity_labels.csv") == labels_hash,
            "formal results changed during audit")
    audit = dict(
        status="passed", created_utc=datetime.now(timezone.utc).isoformat(),
        audit_type="independent_frozen_results_read_only_replay",
        checks=dict(frozen_inputs_and_checkpoint=True, raw_and_model_test_membership=True,
                    same_query_labels_bounds_and_witness=True, official_first_path_witness_replay=True,
                    independent_metrics=True, csv_parquet_and_npz_agree=True,
                    output_json_checksums=True, archive_crc_manifest_and_out_agree=True),
        counts=dict(raw_test_labels=len(labels), joined_fixed_predictions=len(joined),
                    unique_query_sequences=COUNTS["unique_queries"], actual_training_samples=len(inputs["train_ids"]),
                    fixed_input_files_hashed=len(INPUTS) + 1, output_json_checksums=3,
                    **witness_counts, **metric_counts, **archive_counts),
        archive_sha256=archive_hash, source_checkpoint_sha256=inputs["hashes"]["checkpoint"],
        biopython=BIO_VERSION, model_inference_run=False, model_retrained=False,
    )
    temporary = OUT / "final_validation.json.partial"
    temporary.write_text(json.dumps(audit, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(OUT / "final_validation.json")
    print(json.dumps(audit, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False), flush=True)
    return audit


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    main()
