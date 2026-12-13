#!/usr/bin/env python3
"""Audit sealed external-model strata independently of their result builder.

Use the existing Bio-independent metric oracle from check_results.py.  This
does not import either builder, run alignments, load weights, or call models.
Only external_models/final_validation.json is written after all checks pass.
"""

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

import check_results as core


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/lp_pdbbind_similarity_thresholds_20261213"
OUT = BASE / "external_models"
EXTERNAL = ("tankbind", "caster", "3dprot", "graphdta", "deepdtagen", "attentionmgt")
MODELS = ("full",) + EXTERNAL
THRESHOLDS = (30, 35, 40, 45)
SEALED = ROOT / "Model/LP_PDBBind_ExternalFair_v1/sealed_seven_test_20261017.json"
SEALED_SHA256 = "3564b2b01e37ffa7ecceb5231000f3551c97d73827541fcb3a4750cf8f4388fc"
COMMON_SHA256 = "c4a475c98d08b6c347c8fc0c4298c7d2c4197e7400bc47733b7c98087df0517f"
FLAG_FIELDS = tuple("le_%d" % t for t in THRESHOLDS)
PRED_FIELDS = ("model", "pdb_id", "y_true", "prediction", "common_available") + FLAG_FIELDS
METRIC_FIELDS = ("cohort", "model", "model_name", "threshold_pct", "N_raw_test",
                 "N_evaluated", "N_not_evaluated", "cohort_key_sha256") + core.METRICS
ARCHIVE_NAME = "LP_PDBBind_similarity_EXTERNAL_AND_FULL_RESULTS_ONLY_20261213.zip"
ARCHIVE_FILES = (
    "test_similarity_labels.csv", "protocol.json", "label_complete.json",
    "predictions_with_similarity.csv", "predictions_with_similarity.parquet",
    "cohort_membership.csv", "common_threshold_metrics.csv", "native_threshold_metrics.csv",
    "RESULTS.md", "source_audit.json", "status.json", "MANIFEST.json",
)


def key_digest(ids):
    return hashlib.sha256("\n".join(pid + "_protein" for pid in sorted(ids)).encode("utf-8")).hexdigest()


def identity(record, path):
    path = Path(path)
    core.require(record["sha256"] == core.sha256(path)
                 and Path(record["path"]).resolve() == path.resolve(), "source file identity differs: " + str(path))
    if "bytes" in record:
        core.require(record["bytes"] == path.stat().st_size, "source file byte count differs")


def invariant_metrics(actual, expected, context):
    for field in ("CI", "RMSE", "MAE", "Pearson"):
        core.require(actual[field] is not None
                     and math.isclose(actual[field], expected[field], rel_tol=0, abs_tol=1e-8),
                     "sealed metric differs: %s/%s" % (context, field))


def load_sources(status, audit):
    core.require(core.sha256(SEALED) == SEALED_SHA256, "historical six-model seal changed")
    report = core.read_json(SEALED)
    identity(audit["sealed_external_report"], SEALED)
    original_status = core.read_json(BASE / "status.json")
    core.require(original_status["status"] == "passed"
                 and core.read_json(BASE / "final_validation.json")["status"] == "passed",
                 "original Full results have not passed their independent audit")
    inputs = core.fixed_inputs(original_status)
    core.require(report["sealed_six_external_comparison"] is True
                 and report["manifest_sha256"] == inputs["hashes"]["test_manifest"], "external canonical seal differs")
    copied = ("test_similarity_labels.csv", "protocol.json", "label_complete.json")
    original_manifest = core.read_json(BASE / "MANIFEST.json")
    for filename in copied:
        core.require(core.sha256(OUT / filename) == core.sha256(BASE / filename)
                     == original_manifest["files"][filename]["sha256"], "copied Full artifact differs: " + filename)
    core.require(core.sha256(BASE / "test_similarity_labels.csv") == original_status["label_input_sha256"],
                 "original similarity label seal differs")
    labels_list = core.rows(OUT / "test_similarity_labels.csv", core.LABEL_FIELDS)
    labels = {row["pdb_id"]: core.label_record(row) for row in labels_list}
    core.require(len(labels_list) == len(labels) == 4860 and set(labels) == inputs["raw_ids"],
                 "external labels differ from original raw test membership")
    truth = {pid: float(inputs["source"][pid]["value"]) for pid in labels}
    predictions = {"full": dict(zip(inputs["test_ids"], inputs["prediction"]))}
    exclusions = {"full": {pid: row["prediction_exclusion_reason"] for pid, row in labels.items()
                           if not row["prediction_available"]}}
    identity(audit["models"]["full"]["predictions"], ROOT / core.INPUTS["predictions"])
    identity(audit["models"]["full"]["checkpoint"], ROOT / core.INPUTS["checkpoint"])
    allowed = {pid + "_protein" for pid in inputs["test_ids"]}
    for model in EXTERNAL:
        directory = ROOT / "Model/LP_PDBBind_ExternalFair_v1" / (model + "_seed42")
        archive_path = directory / "test_predictions.npz"
        provenance_path = directory / "test_predictions.provenance.json"
        provenance = core.read_json(provenance_path)
        frozen = report["candidates"][model]
        source = audit["models"][model]
        identity(source["predictions"], archive_path)
        identity(source["provenance"], provenance_path)
        core.require(core.sha256(archive_path) == frozen["archive_sha256"] == provenance["archive_sha256"]
                     and provenance == frozen["provenance"], "external prediction provenance changed: " + model)
        for field, path, expected in (
            ("checkpoint", directory / "best_model.pt", provenance["checkpoint_sha256"]),
            ("fair_run_manifest", directory / "fair_run_manifest.json", provenance["fair_run_manifest_sha256"]),
            ("training_source", Path(provenance["training_source_csv"]), provenance["training_source_sha256"]),
        ):
            core.require(core.sha256(path) == expected, "external frozen source changed: " + model + "/" + field)
            identity(source[field], path)
        with np.load(archive_path, allow_pickle=False) as archive:
            keys = archive["keys"].astype(str).tolist()
            values = np.asarray(archive["predictions"], dtype=np.float64)
        core.require(len(keys) == len(set(keys)) == frozen["native_count"] == source["native_count"]
                     and values.shape == (len(keys),) and np.isfinite(values).all() and set(keys) <= allowed,
                     "external native predictions invalid: " + model)
        core.require(hashlib.sha256("\n".join(keys).encode()).hexdigest() == provenance["key_sha256"],
                     "external key order differs: " + model)
        missing_keys = [row["lmdb_key"] for row in provenance["excluded_inputs"]]
        core.require(len(missing_keys) == len(set(missing_keys)) == provenance["excluded_count"]
                     and set(keys).isdisjoint(missing_keys) and set(keys) | set(missing_keys) == allowed
                     and all(row["reason"] for row in provenance["excluded_inputs"]), "external exclusion partition differs")
        predictions[model] = {core.pdb_id(key): float(value) for key, value in zip(keys, values)}
        exclusions[model] = {core.pdb_id(row["lmdb_key"]): row["reason"] for row in provenance["excluded_inputs"]}
        core.require(source["input_strata"] == report["input_strata"][model], "external input-stratum audit differs")
    common = set.intersection(*(set(predictions[model]) for model in MODELS))
    core.require(len(common) == 4291 and key_digest(common) == COMMON_SHA256 == audit["common_key_sha256"]
                 and audit["common_count"] == status["common_count"] == 4291, "seven-model shared cohort differs")
    identity(audit["full_reference_train"], ROOT / core.INPUTS["train_manifest"])
    identity(audit["canonical_test"], ROOT / core.INPUTS["test_manifest"])
    for field, filename in (("similarity_labels", "test_similarity_labels.csv"),
                            ("label_completion", "label_complete.json"), ("original_protocol", "protocol.json")):
        identity(audit[field], BASE / filename)
    core.require(audit["reference_train_count"] == 11037
                 and audit["similarity_reference"] == "same Full actual-train 11037 reference for every model; not model-specific train identities",
                 "similarity-reference interpretation changed")
    # Only invariant metrics are compared to the old report, whose Spearman was legacy stable-rank.
    for model in EXTERNAL:
        for cohort, ids in (("native", sorted(predictions[model])), ("common", sorted(common))):
            values = core.independent_metrics([truth[pid] for pid in ids], [predictions[model][pid] for pid in ids])
            invariant_metrics(values, report["candidates"][model][cohort + "_metrics"], model + "/" + cohort)
    return inputs, labels, truth, predictions, exclusions, common


def check_membership(labels, truth, predictions, exclusions, common):
    fields = ("pdb_id", "y_true", "common_available") + FLAG_FIELDS + tuple(
        field for model in MODELS for field in (model + "_available", model + "_missing_reason"))
    membership = core.rows(OUT / "cohort_membership.csv", fields)
    core.require(len(membership) == 4860 and len({row["pdb_id"] for row in membership}) == 4860
                 and {row["pdb_id"] for row in membership} == set(labels), "membership ledger IDs differ")
    for row in membership:
        pid = row["pdb_id"]
        core.require(float(core.number(row["y_true"])) == truth[pid]
                     and core.boolean(row["common_available"]) == (pid in common), "membership truth/cohort differs")
        for field in FLAG_FIELDS:
            core.require(core.boolean(row[field]) == labels[pid][field], "membership threshold flag differs")
        for model in MODELS:
            available = pid in predictions[model]
            core.require(core.boolean(row[model + "_available"]) == available, "native coverage ledger differs")
            reason = "" if available else (exclusions["full"][pid] if not labels[pid]["prediction_available"]
                                           else exclusions[model][pid])
            core.require(row[model + "_missing_reason"] == reason, "prediction exclusion reason differs")
    return len(membership)


def check_predictions(labels, truth, predictions, common):
    table = core.rows(OUT / "predictions_with_similarity.csv", PRED_FIELDS)
    expected = {(model, pid) for model in MODELS for pid in predictions[model]}
    actual = [(row["model"], row["pdb_id"]) for row in table]
    core.require(len(actual) == len(set(actual)) == len(expected) and set(actual) == expected,
                 "long prediction table native membership differs")
    for row in table:
        model, pid = row["model"], row["pdb_id"]
        core.require(float(core.number(row["y_true"])) == truth[pid]
                     and float(core.number(row["prediction"])) == predictions[model][pid]
                     and core.boolean(row["common_available"]) == (pid in common), "long prediction values differ")
        for field in FLAG_FIELDS:
            core.require(core.boolean(row[field]) == labels[pid][field], "long prediction threshold label differs")
    parquet = pd.read_parquet(OUT / "predictions_with_similarity.parquet")
    core.require(list(parquet.columns) == list(PRED_FIELDS) and len(parquet) == len(table), "long Parquet schema differs")
    for csv_row, parquet_row in zip(table, parquet.to_dict(orient="records")):
        for field in PRED_FIELDS:
            if field in ("y_true", "prediction"):
                core.require(float(core.number(csv_row[field])) == parquet_row[field], "long Parquet numeric mismatch")
            elif field in ("common_available",) + FLAG_FIELDS:
                core.require(core.boolean(csv_row[field]) == core.boolean(parquet_row[field]), "long Parquet flag mismatch")
            else:
                core.require(csv_row[field] == parquet_row[field], "long Parquet key mismatch")
    return len(table)


def check_metrics(labels, truth, predictions, common, status, audit):
    full_rows = {core.integer(row["threshold_pct"]): row for row in core.rows(BASE / "threshold_metrics.csv")}
    checked = 0
    for cohort in ("common", "native"):
        table = core.rows(OUT / (cohort + "_threshold_metrics.csv"), METRIC_FIELDS)
        keyed = {(row["model"], core.integer(row["threshold_pct"])): row for row in table}
        core.require(len(table) == len(keyed) == 28
                     and set(keyed) == {(model, threshold) for model in MODELS for threshold in THRESHOLDS},
                     "threshold metric table membership differs: " + cohort)
        for threshold in THRESHOLDS:
            selected_raw = {pid for pid in labels if labels[pid]["le_%d" % threshold]}
            selected_common = selected_raw & common
            counts = audit["subset_counts"][str(threshold)]
            core.require(counts["raw"] == len(selected_raw) and counts["common"] == len(selected_common)
                         and counts["full"] == len(selected_raw & set(predictions["full"]))
                         and counts["common_key_sha256"] == key_digest(selected_common), "source-audit subset counts differ")
            for model in MODELS:
                ids = sorted(selected_common if cohort == "common" else selected_raw & set(predictions[model]))
                row = keyed[model, threshold]
                core.require(row["cohort"] == cohort and core.integer(row["N_raw_test"]) == len(selected_raw)
                             and core.integer(row["N_evaluated"]) == len(ids)
                             and core.integer(row["N_not_evaluated"]) == len(selected_raw) - len(ids)
                             and row["cohort_key_sha256"] == key_digest(ids), "threshold metric cohort/count/hash differs")
                expected = core.independent_metrics([truth[pid] for pid in ids], [predictions[model][pid] for pid in ids])
                reasons = status["undefined_metric_reasons"]["%s/%s/%d" % (cohort, model, threshold)]
                for field in core.METRICS:
                    core.close(core.number(row[field], optional=True), expected[field], "%s/%s/%d/%s" % (cohort, model, threshold, field))
                    core.require(bool(reasons.get(field)) == (expected[field] is None), "undefined metric reason differs")
                    if cohort == "native" and model == "full":
                        core.close(core.number(row[field], optional=True), core.number(full_rows[threshold][field], optional=True), "original Full native metric")
                checked += 1
    return checked


def check_archive():
    manifest = core.read_json(OUT / "MANIFEST.json")
    expected = set(ARCHIVE_FILES)
    core.require(set(manifest["files"]) == expected - {"MANIFEST.json"}, "external MANIFEST allowlist differs")
    path = OUT / "transfer" / ARCHIVE_NAME
    digest = core.sha256(path)
    with zipfile.ZipFile(path) as archive:
        core.require(len(archive.namelist()) == len(expected) and set(archive.namelist()) == expected
                     and archive.testzip() is None, "external archive members/CRC differ")
        for filename in ARCHIVE_FILES:
            payload = archive.read(filename)
            archived_sha = hashlib.sha256(payload).hexdigest()
            core.require(archived_sha == core.sha256(OUT / filename), "external archive differs from OUT: " + filename)
            if filename != "MANIFEST.json":
                core.require(manifest["files"][filename] == dict(bytes=len(payload), sha256=archived_sha),
                             "external archive file differs from MANIFEST")
    receipt = core.read_json(OUT / "transfer" / (ARCHIVE_NAME + ".receipt.json"))
    core.require(receipt["status"] == "passed" and receipt["archive"] == ARCHIVE_NAME
                 and receipt["sha256"] == digest and receipt["bytes"] == path.stat().st_size
                 and sorted(receipt["members"]) == sorted(ARCHIVE_FILES), "external archive receipt differs")
    core.require((OUT / "transfer" / (ARCHIVE_NAME + ".sha256")).read_text().strip() == digest + "  " + ARCHIVE_NAME,
                 "external archive SHA sidecar differs")
    return digest


def main():
    try:
        os.nice(5)
    except OSError:
        pass
    status_hash = core.sha256(OUT / "status.json")
    status, audit = core.read_json(OUT / "status.json"), core.read_json(OUT / "source_audit.json")
    core.require(status["status"] == "passed" and status["models"] == list(MODELS)
                 and status["thresholds_pct"] == list(THRESHOLDS) and status["metric_rows"] == 56
                 and status["model_retrained"] is False and status["model_inference_run"] is False
                 and status["similarities_recomputed"] is False, "external results are incomplete or use a different scope")
    _, labels, truth, predictions, exclusions, common = load_sources(status, audit)
    membership_count = check_membership(labels, truth, predictions, exclusions, common)
    prediction_count = check_predictions(labels, truth, predictions, common)
    metric_count = check_metrics(labels, truth, predictions, common, status, audit)
    archive_hash = check_archive()
    core.require(core.sha256(OUT / "status.json") == status_hash, "external results changed during audit")
    result = dict(status="passed", created_utc=datetime.now(timezone.utc).isoformat(),
                  audit_type="independent_six_external_plus_current_Full_existing_prediction_replay",
                  checks=dict(frozen_predictions_and_sources=True, current_Full_replaces_historical_v2=True,
                              Full_actual_train_reference_only=True, identical_common_keys_per_threshold=True,
                              native_coverage_and_exclusions=True, independent_metrics=True,
                              long_csv_parquet_npz_agree=True, archive_crc_manifest_and_out_agree=True),
                  counts=dict(models=7, external_models=6, shared_test_keys=len(common),
                              raw_membership_rows=membership_count, native_prediction_rows=prediction_count,
                              threshold_metric_rows=metric_count, independent_metric_comparisons=metric_count * 5,
                              sealed_report_invariant_metric_comparisons=6 * 2 * 4,
                              archive_members=12, manifest_file_hashes=11),
                  shared_cohort_sha256=COMMON_SHA256, archive_sha256=archive_hash,
                  similarity_reference_train_count=11037, model_inference_run=False,
                  model_retrained=False, similarities_recomputed=False)
    partial = OUT / "final_validation.json.partial"
    partial.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(OUT / "final_validation.json")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    main()
