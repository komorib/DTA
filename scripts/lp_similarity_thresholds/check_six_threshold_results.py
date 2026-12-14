#!/usr/bin/env python3
"""Independently audit the new six-threshold results and unchanged old seals.

No builder or optimized classifier is imported.  Frozen predictions and metric
oracles come from the earlier independent auditors.  Only changed saved
witnesses are replayed through Bio.Align; no additional pairs are selected.
Only the new directory's final_validation.json is written on success.
"""

import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import zipfile

import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices

import check_results as core
import check_external_results as ext


ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "results/lp_pdbbind_similarity_thresholds_20261213"
OUT = ROOT / "results/lp_pdbbind_similarity_thresholds_20_45_20261214"
THRESHOLDS = (20, 25, 30, 35, 40, 45)
FLAGS = tuple("le_%d" % threshold for threshold in THRESHOLDS)
MODELS = ext.MODELS
LABEL_FIELDS = core.LABEL_FIELDS[:10] + ("le_20", "le_25") + core.LABEL_FIELDS[10:]
FULL_FIELDS = ("pdb_id", "lmdb_key", "y_true", "prediction") + LABEL_FIELDS[1:]
LONG_FIELDS = ("model", "pdb_id", "y_true", "prediction", "common_available") + FLAGS
ARCHIVE_NAME = "LP_PDBBind_similarity_20_25_30_35_40_45_RESULTS_ONLY_20261214.zip"
ARCHIVE_FILES = (
    "test_similarity_labels.csv", "protocol.json", "input_audit.json", "label_complete.json",
    "full_predictions_with_similarity.csv", "full_predictions_with_similarity.parquet",
    "threshold_metrics.csv", "common_threshold_metrics.csv", "native_threshold_metrics.csv",
    "predictions_with_similarity.csv", "predictions_with_similarity.parquet", "cohort_membership.csv",
    "RESULTS.md", "source_audit.json", "status.json", "MANIFEST.json",
)


def label_record(row):
    result = core.label_record(row)
    result.update({field: core.boolean(row[field]) for field in ("le_20", "le_25")})
    return result


def check_sources(audit):
    old_full_archive, _ = core.check_archive()
    old_external_archive = ext.check_archive()
    core.require(old_full_archive == core.read_json(OLD / "final_validation.json")["archive_sha256"]
                 and old_external_archive == core.read_json(ext.OUT / "final_validation.json")["archive_sha256"],
                 "a previously audited four-threshold archive changed")
    old_status = core.read_json(OLD / "status.json")
    old_external_status = core.read_json(ext.OUT / "status.json")
    old_external_audit = core.read_json(ext.OUT / "source_audit.json")
    sources = ext.load_sources(old_external_status, old_external_audit)
    inputs, old_labels, truth, predictions, exclusions, common = sources
    core.require(audit["fixed_inputs"] == old_status["inputs"] and audit["reference_train_count"] == 11037
                 and audit["common_count"] == 4291 and audit["common_key_sha256"] == ext.COMMON_SHA256,
                 "six-threshold input/reference audit differs")
    ext.identity(audit["sealed_external_report"], ext.SEALED)
    ext.identity(audit["previous_labels"], OLD / "test_similarity_labels.csv")
    ext.identity(audit["full_reference_train"], ROOT / core.INPUTS["train_manifest"])
    core.require(audit["similarity_reference"] == "same current Full actual-train reference for all models; not model-specific train identities",
                 "six-threshold similarity reference differs")
    for model in MODELS:
        for field in ("predictions", "checkpoint"):
            core.require(audit["models"][model][field]["sha256"]
                         == old_external_audit["models"][model][field]["sha256"], "frozen model changed")
        core.require(audit["models"][model]["native_count"] == len(predictions[model]), "native count audit differs")
        if "actual_training_count" in old_external_audit["models"][model]:
            core.require(audit["models"][model]["actual_training_count"]
                         == old_external_audit["models"][model]["actual_training_count"], "retained training count changed")
    for filename in ("test_similarity_labels.csv", "protocol.json", "input_audit.json", "label_complete.json"):
        ext.identity(audit["label_inputs"][filename], OUT / filename)
    complete = core.read_json(OUT / "label_complete.json")
    protocol = core.read_json(OUT / "protocol.json")
    input_audit = core.read_json(OUT / "input_audit.json")
    core.require(complete["status"] == "passed" and complete["thresholds_pct"] == list(THRESHOLDS)
                 and complete["labels_sha256"] == core.sha256(OUT / "test_similarity_labels.csv")
                 and complete["raw_test"] == 4860 and complete["model_test"] == 4751
                 and complete["unique_query_sequences"] == 2633
                 and protocol["threshold_percent"] == list(THRESHOLDS), "new label completion/protocol differs")
    signature = core.read_json(OUT / "label_run_identity.json")
    signature_hash = hashlib.sha256(json.dumps(signature, sort_keys=True).encode("utf-8")).hexdigest()
    core.require(signature_hash == complete["signature_sha256"] == input_audit["lower_signature_sha256"],
                 "lower-threshold run signature differs")
    core.require(signature["frozen_inputs"] == old_status["inputs"]
                 and signature["thresholds_pct"] == list(THRESHOLDS), "lower-threshold frozen inputs differ")
    for filename, identity in signature["source_labels"].items():
        ext.identity(identity, OLD / filename)
    lower_check = core.read_json(OUT / "lower_alignment_check.json")
    core.require(lower_check["status"] == "passed", "lower-classifier software audit incomplete")
    ext.identity(signature["lower_alignment_check"], OUT / "lower_alignment_check.json")
    ext.identity(protocol["lower_alignment_check"], OUT / "lower_alignment_check.json")
    for filename, digest in lower_check["code_sha256"].items():
        core.require(core.sha256(Path(__file__).with_name(filename)) == digest, "validated lower-classifier code changed")
    for filename, digest in signature["code_sha256"].items():
        core.require(core.sha256(Path(__file__).with_name(filename)) == digest, "lower run code changed")
    return sources, complete


def check_labels(inputs, old_labels, complete):
    core.require(core.BIO_VERSION == "1.79", "use the pinned official first-path convention")
    table = core.rows(OUT / "test_similarity_labels.csv", LABEL_FIELDS)
    labels = {row["pdb_id"]: label_record(row) for row in table}
    core.require(len(table) == len(labels) == 4860 and set(labels) == set(old_labels), "six-label membership differs")
    matrix = substitution_matrices.load("BLOSUM62")
    aligner = Align.PairwiseAligner(mode="global", open_gap_score=-10.0, extend_gap_score=-0.5)
    aligner.substitution_matrix = matrix
    seen, changed_witnesses, reused_witnesses, witness_free = {}, 0, 0, 0
    shared_fields = tuple(field for field in LABEL_FIELDS if field not in {
        "pdb_id", "prediction_available", "prediction_exclusion_reason"})
    for pid, row in labels.items():
        old = old_labels[pid]
        for field in ("sequence_sha256", "sequence_length", "prediction_available", "prediction_exclusion_reason"):
            core.require(row[field] == old[field], "original query identity/coverage changed: " + pid)
        for threshold in (30, 35, 40, 45):
            core.require(row["le_%d" % threshold] == old["le_%d" % threshold], "original threshold label changed")
        lower, upper, exact = (row[field] for field in
                               ("identity_lower_bound", "identity_upper_bound", "max_identity_exact"))
        core.require(0 <= lower <= upper <= 1 and (exact is None or lower <= exact <= upper), "invalid new identity interval")
        core.require(float(lower) >= float(old["identity_lower_bound"])
                     and float(upper) <= float(old["identity_upper_bound"]), "new identity interval widens old certificate")
        if old["max_identity_exact"] is not None:
            core.require(exact is not None and float(exact) == float(old["max_identity_exact"]), "old exact maximum changed")
        flags = [row[field] for field in FLAGS]
        core.require(flags == sorted(flags), "six labels not nested")
        for threshold, flag in zip(THRESHOLDS, flags):
            boundary = core.Decimal(threshold) / 100
            core.require(upper <= boundary if flag else lower > boundary, "strict six-threshold bounds do not certify flag")
        qhash = row["sequence_sha256"]
        signature = tuple(row[field] for field in shared_fields)
        if qhash in seen:
            core.require(seen[qhash] == signature, "same query has inconsistent six-label certificates")
            continue
        seen[qhash] = signature
        witness, matches, length = (row[field] for field in
                                    ("witness_train_pdb_id", "witness_matches", "witness_alignment_length"))
        if witness:
            core.require(witness in inputs["train_ids"] and matches is not None and length is not None
                         and length > 0 and 0 <= matches <= length, "invalid six-label witness")
            old_triple = tuple(old[field] for field in
                               ("witness_train_pdb_id", "witness_matches", "witness_alignment_length"))
            if (witness, matches, length) == old_triple:
                reused_witnesses += 1
            else:
                query = core.normalize(inputs["source"][pid]["seq"])
                target = core.normalize(inputs["source"][witness]["seq"])
                _, oracle_matches, oracle_length = core.official_path(aligner, matrix, query, target)
                core.require((matches, length) == (oracle_matches, oracle_length), "new official first-path witness differs")
                changed_witnesses += 1
            ratio = matches / length
            core.require(float(lower) <= ratio + 1e-12 and ratio <= float(upper) + 1e-12, "witness outside narrowed interval")
            if exact is not None:
                core.close(float(exact), ratio, "new exact max and attaining witness", tolerance=1e-15)
            for threshold, flag in zip(THRESHOLDS, flags):
                if not flag:
                    core.require(100 * matches > threshold * length, "false six-label flag lacks strict integer witness")
        else:
            core.require(lower == 0 and all(flags) and matches in (None, 0) and length in (None, 0, 1), "invalid witness-free lower certificate")
            witness_free += 1
    core.require(len(seen) == 2633 and complete["reused_unique_queries"] + complete["computed_unique_queries"] == 2633,
                 "unique query/reuse counts differ")
    core.require(complete["membership_certificates_exact"] is True
                 and complete["original_four_threshold_labels_unchanged"] is True
                 and complete["inputs_unchanged"] is True, "lower-label completion scope differs")
    for threshold in THRESHOLDS:
        core.require(complete["threshold_counts"][str(threshold)]
                     == sum(row["le_%d" % threshold] for row in labels.values()), "label-completion threshold count differs")
    return labels, dict(unique_queries=2633, changed_witnesses_replayed=changed_witnesses,
                        reused_previously_verified_witnesses=reused_witnesses,
                        unique_witness_free_certificates=witness_free,
                        old_boolean_labels_compared=4860 * 4)


def compare_label(actual, expected):
    for field in LABEL_FIELDS:
        if field in ("identity_lower_bound", "identity_upper_bound", "max_identity_exact"):
            core.close(actual[field], expected[field], "Full joined " + field, tolerance=1e-15)
        else:
            core.require(actual[field] == expected[field], "Full joined label mismatch: " + field)


def check_prediction_tables(inputs, labels, truth, predictions, common):
    full = core.rows(OUT / "full_predictions_with_similarity.csv", FULL_FIELDS)
    core.require(len(full) == 4751 and [row["pdb_id"] for row in full] == inputs["test_ids"]
                 and [row["lmdb_key"] for row in full] == inputs["keys"], "Full six-label join membership/order differs")
    parquet = pd.read_parquet(OUT / "full_predictions_with_similarity.parquet")
    core.require(list(parquet.columns) == list(FULL_FIELDS) and len(parquet) == len(full), "Full Parquet schema differs")
    for index, (row, stored) in enumerate(zip(full, parquet.to_dict(orient="records"))):
        compare_label(label_record(row), labels[row["pdb_id"]])
        cleaned = {field: None if pd.isna(value) else value for field, value in stored.items()}
        compare_label(label_record(cleaned), labels[row["pdb_id"]])
        core.require(float(core.number(row["y_true"])) == cleaned["y_true"] == inputs["truth"][index]
                     and float(core.number(row["prediction"])) == cleaned["prediction"] == inputs["prediction"][index]
                     and row["lmdb_key"] == cleaned["lmdb_key"], "Full frozen prediction changed")
    long_rows = core.rows(OUT / "predictions_with_similarity.csv", LONG_FIELDS)
    expected = {(model, pid) for model in MODELS for pid in predictions[model]}
    actual = [(row["model"], row["pdb_id"]) for row in long_rows]
    core.require(len(actual) == len(set(actual)) == len(expected) and set(actual) == expected, "seven-model prediction membership differs")
    parquet = pd.read_parquet(OUT / "predictions_with_similarity.parquet")
    core.require(list(parquet.columns) == list(LONG_FIELDS) and len(parquet) == len(long_rows), "long Parquet schema differs")
    for row, stored in zip(long_rows, parquet.to_dict(orient="records")):
        model, pid = row["model"], row["pdb_id"]
        core.require(stored["model"] == model and stored["pdb_id"] == pid
                     and float(core.number(row["y_true"])) == stored["y_true"] == truth[pid]
                     and float(core.number(row["prediction"])) == stored["prediction"] == predictions[model][pid],
                     "long frozen prediction changed")
        core.require(core.boolean(row["common_available"]) == core.boolean(stored["common_available"]) == (pid in common), "long shared cohort differs")
        for field in FLAGS:
            core.require(core.boolean(row[field]) == core.boolean(stored[field]) == labels[pid][field], "long six-label flag differs")
    return len(full), len(long_rows)


def check_membership(labels, truth, predictions, exclusions, common):
    fields = ("pdb_id", "y_true", "common_available") + FLAGS + tuple(
        field for model in MODELS for field in (model + "_available", model + "_missing_reason"))
    table = core.rows(OUT / "cohort_membership.csv", fields)
    core.require(len(table) == 4860 and len({row["pdb_id"] for row in table}) == 4860
                 and {row["pdb_id"] for row in table} == set(labels), "six-label coverage ledger differs")
    for row in table:
        pid = row["pdb_id"]
        core.require(float(core.number(row["y_true"])) == truth[pid]
                     and core.boolean(row["common_available"]) == (pid in common), "coverage truth/cohort differs")
        for field in FLAGS:
            core.require(core.boolean(row[field]) == labels[pid][field], "coverage threshold flag differs")
        for model in MODELS:
            available = pid in predictions[model]
            reason = "" if available else (exclusions["full"][pid] if not labels[pid]["prediction_available"] else exclusions[model][pid])
            core.require(core.boolean(row[model + "_available"]) == available
                         and row[model + "_missing_reason"] == reason, "coverage availability/reason differs")


def metric_value(row, field):
    value = core.number(row[field], optional=True)
    return None if value is None else float(value)


def check_metrics(inputs, labels, truth, predictions, common, status, audit):
    lookups, preserved = {}, 0
    for cohort, filename, previous_path in (
        ("full_only", "threshold_metrics.csv", OLD / "threshold_metrics.csv"),
        ("common", "common_threshold_metrics.csv", ext.OUT / "common_threshold_metrics.csv"),
        ("native", "native_threshold_metrics.csv", ext.OUT / "native_threshold_metrics.csv"),
    ):
        fields = core.METRIC_FIELDS if cohort == "full_only" else ext.METRIC_FIELDS
        table = core.rows(OUT / filename, fields)
        keys = [("full" if cohort == "full_only" else row["model"], core.integer(row["threshold_pct"])) for row in table]
        expected_keys = {(model, threshold) for model in (("full",) if cohort == "full_only" else MODELS) for threshold in THRESHOLDS}
        core.require(len(keys) == len(set(keys)) == len(expected_keys) and set(keys) == expected_keys, "metric row set differs: " + cohort)
        lookup = dict(zip(keys, table));lookups[cohort] = lookup
        for (model, threshold), row in lookup.items():
            selected_raw = {pid for pid in labels if labels[pid]["le_%d" % threshold]}
            if cohort == "full_only":
                ids = [pid for pid in inputs["test_ids"] if pid in selected_raw]
            else:
                ids = sorted(selected_raw & (common if cohort == "common" else set(predictions[model])))
                core.require(row["cohort"] == cohort and row["cohort_key_sha256"] == ext.key_digest(ids), "metric cohort keys differ")
            missing_field = "N_no_prediction" if cohort == "full_only" else "N_not_evaluated"
            core.require(core.integer(row["N_raw_test"]) == len(selected_raw) and core.integer(row["N_evaluated"]) == len(ids)
                         and core.integer(row[missing_field]) == len(selected_raw) - len(ids), "metric sample counts differ")
            expected = core.independent_metrics([truth[pid] for pid in ids], [predictions[model][pid] for pid in ids])
            reason_key = "full_only/%d" % threshold if cohort == "full_only" else "%s/%s/%d" % (cohort, model, threshold)
            reasons = status["undefined_metric_reasons"][reason_key]
            for field in core.METRICS:
                core.close(metric_value(row, field), expected[field], "%s/%s/%d/%s" % (cohort, model, threshold, field))
                core.require(bool(reasons.get(field)) == (expected[field] is None), "undefined metric reason differs")
        for old in core.rows(previous_path):
            model, threshold = ("full" if cohort == "full_only" else old["model"]), core.integer(old["threshold_pct"])
            current = lookup[model, threshold]
            for field in core.METRICS:
                core.require(metric_value(current, field) == metric_value(old, field), "old metric not exactly preserved")
                preserved += 1
            for field in ("N_raw_test", "N_evaluated", "N_no_prediction" if cohort == "full_only" else "N_not_evaluated"):
                core.require(core.integer(current[field]) == core.integer(old[field]), "old count changed")
            if cohort != "full_only":
                core.require(current["cohort_key_sha256"] == old["cohort_key_sha256"], "old threshold keys changed")
    for threshold in THRESHOLDS:
        counts = audit["subset_counts"][str(threshold)]
        raw = {pid for pid in labels if labels[pid]["le_%d" % threshold]}
        selected = raw & common
        core.require(counts["raw"] == len(raw) and counts["full"] == len(raw & set(predictions["full"]))
                     and counts["common"] == len(selected) and counts["common_key_sha256"] == ext.key_digest(selected), "source subset count/hash differs")
    changes = {(row["model"], row["threshold_pct"]): row for row in status["relative_45_changes"]}
    core.require(len(changes) == 35 and set(changes) == {(model, threshold) for model in MODELS for threshold in THRESHOLDS[:-1]}, "relative-change rows differ")
    for (model, threshold), row in changes.items():
        selected, reference = lookups["common"][model, threshold], lookups["common"][model, 45]
        core.require(row["N_evaluated"] == core.integer(selected["N_evaluated"])
                     and row["reference_N_evaluated"] == core.integer(reference["N_evaluated"])
                     and row["reference_threshold_pct"] == 45, "relative-change cohort counts differ")
        reasons = status["relative_45_undefined_reasons"].get("%s/%d" % (model, threshold), {})
        for field in core.METRICS:
            a, b = metric_value(selected, field), metric_value(reference, field)
            percentage = field in ("RMSE", "MAE")
            output_field = field + ("_change_pct" if percentage else "_change")
            expected = None if a is None or b is None or (percentage and b == 0) else (100 * (a / b - 1) if percentage else a - b)
            core.close(row[output_field], expected, "relative45 " + output_field)
            core.require(bool(reasons.get(output_field)) == (expected is None), "relative-change reason differs")
    return dict(independent_metric_rows=90, independent_metric_comparisons=450,
                exactly_preserved_old_metric_values=preserved, relative_change_values_checked=175)


def check_archive():
    path = OUT / "transfer" / ARCHIVE_NAME
    manifest = core.read_json(OUT / "MANIFEST.json")
    expected = set(ARCHIVE_FILES)
    core.require(set(manifest["files"]) == expected - {"MANIFEST.json"}, "six-threshold archive allowlist differs")
    digest = core.sha256(path)
    with zipfile.ZipFile(path) as archive:
        core.require(len(archive.namelist()) == len(expected) and set(archive.namelist()) == expected
                     and archive.testzip() is None, "six-threshold ZIP member/CRC differs")
        for filename in ARCHIVE_FILES:
            payload = archive.read(filename)
            item_hash = hashlib.sha256(payload).hexdigest()
            core.require(item_hash == core.sha256(OUT / filename), "six-threshold ZIP differs from OUT")
            if filename != "MANIFEST.json":
                core.require(manifest["files"][filename] == dict(bytes=len(payload), sha256=item_hash), "six-threshold MANIFEST hash/size differs")
    receipt = core.read_json(OUT / "transfer" / (ARCHIVE_NAME + ".receipt.json"))
    core.require(receipt["status"] == "passed" and receipt["archive"] == ARCHIVE_NAME and receipt["sha256"] == digest
                 and receipt["bytes"] == path.stat().st_size and sorted(receipt["members"]) == sorted(ARCHIVE_FILES)
                 and receipt["manifest_sha256"] == core.sha256(OUT / "MANIFEST.json"), "six-threshold archive receipt differs")
    core.require((OUT / "transfer" / (ARCHIVE_NAME + ".sha256")).read_text().strip() == digest + "  " + ARCHIVE_NAME, "six-threshold archive SHA sidecar differs")
    return digest


def main():
    try:
        os.nice(5)
    except OSError:
        pass
    status_hash = core.sha256(OUT / "status.json")
    status, audit = core.read_json(OUT / "status.json"), core.read_json(OUT / "source_audit.json")
    core.require(status["status"] == "passed" and status["models"] == list(MODELS)
                 and status["thresholds_pct"] == list(THRESHOLDS) and status["raw_test_count"] == 4860
                 and status["full_prediction_count"] == 4751 and status["common_count"] == 4291
                 and status["full_metric_rows"] == 6 and status["common_metric_rows"] == status["native_metric_rows"] == 42
                 and status["model_retrained"] is False and status["model_inference_run"] is False
                 and status["builder_sequence_alignments_run"] is False and status["old_four_thresholds_exactly_preserved"] is True,
                 "six-threshold result scope or completion differs")
    sources, complete = check_sources(audit)
    inputs, old_labels, truth, predictions, exclusions, common = sources
    labels, witness_counts = check_labels(inputs, old_labels, complete)
    core.require(status["similarity_status_counts"] == dict(Counter(row["similarity_status"] for row in labels.values()))
                 and status["exact_max_identity_count"] == sum(row["max_identity_exact"] is not None for row in labels.values()), "six-label audit counters differ")
    full_count, prediction_count = check_prediction_tables(inputs, labels, truth, predictions, common)
    check_membership(labels, truth, predictions, exclusions, common)
    metric_counts = check_metrics(inputs, labels, truth, predictions, common, status, audit)
    archive_hash = check_archive()
    core.require(core.sha256(OUT / "status.json") == status_hash, "six-threshold results changed during audit")
    record = dict(status="passed", created_utc=datetime.now(timezone.utc).isoformat(),
                  checks=dict(frozen_inputs_and_seven_predictions=True, old_four_threshold_archives_unchanged=True,
                              old_four_boolean_labels_unchanged=True, old_exact_maxima_preserved=True,
                              new_bounds_narrow_old_certificates=True, new_witnesses_match_official_first_path=True,
                              six_threshold_common_and_native_cohorts=True, independent_metrics=True,
                              full_and_long_csv_parquet_npz_agree=True, coverage_and_raw_missing_reasons=True,
                              archive_crc_manifest_and_out_agree=True),
                  counts=dict(raw_labels=len(labels), full_predictions=full_count, seven_model_predictions=prediction_count,
                              shared_prediction_keys=len(common), archive_members=16, manifest_file_hashes=15,
                              **witness_counts, **metric_counts),
                  archive_sha256=archive_hash, similarity_reference_train_count=11037,
                  model_retrained=False, model_inference_run=False,
                  note="Replayed changed saved witnesses only; reused old independently verified witnesses; no additional train/test pairs selected.")
    partial = OUT / "final_validation.json.partial"
    partial.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(OUT / "final_validation.json")
    print(json.dumps(record, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return record


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    main()
