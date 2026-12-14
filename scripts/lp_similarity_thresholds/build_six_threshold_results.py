#!/usr/bin/env python3
"""Package six certified identity strata using the seven frozen predictions.

Only the new 2026-12-14 result directory is written.  The four existing strata
are independently rechecked against their published Full/common/native tables.
No model, GPU, sequence alignment, or checkpoint selection is run here.
"""

import csv
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd

import build_results as legacy
from build_external_results import (
    COMMON_KEY_SHA256, EXTERNAL, METRIC_NAMES, MODELS, NAMES, SEALED_REPORT,
    digest_keys, format_table, load_models,
)
from build_results import (
    EXPECTED_COUNTS, ROOT, boolean, decimal_value, display, file_identity,
    integer, load_fixed_inputs, metrics, no_raw_sequences, read_json, read_rows,
    require, sha256, write_json,
)


OUT = ROOT / "results/lp_pdbbind_similarity_thresholds_20_45_20261214"
THRESHOLDS = (20, 25, 30, 35, 40, 45)
LABEL_COLUMNS = legacy.LABEL_COLUMNS[:10] + ("le_20", "le_25") + legacy.LABEL_COLUMNS[10:]
COPY_INPUTS = legacy.COPY_INPUTS
ZIP_NAME = "LP_PDBBind_similarity_20_25_30_35_40_45_RESULTS_ONLY_20261214.zip"
RESULT_FILES = (
    "full_predictions_with_similarity.csv", "full_predictions_with_similarity.parquet",
    "threshold_metrics.csv", "common_threshold_metrics.csv", "native_threshold_metrics.csv",
    "predictions_with_similarity.csv", "predictions_with_similarity.parquet",
    "cohort_membership.csv", "RESULTS.md", "source_audit.json", "status.json",
)


def validate_labels(inputs):
    """Validate the new certificates without mutating the legacy module globals."""
    old_labels, _ = legacy.validate_labels(inputs)
    metadata = {name: read_json(OUT / name) for name in COPY_INPUTS if name.endswith(".json")}
    complete = metadata["label_complete.json"]
    require(complete.get("status") == "passed", "six-threshold labels are incomplete")
    require(complete.get("labels_sha256") == sha256(OUT / "test_similarity_labels.csv"),
            "six-threshold labels differ from their completion seal")
    for name in ("raw_test", "model_test", "unique_query_sequences"):
        require(complete.get(name) == EXPECTED_COUNTS[name], "completion count differs: " + name)
    require(metadata["protocol.json"].get("threshold_percent") == list(THRESHOLDS),
            "protocol does not specify the six requested thresholds")
    for name, value in metadata.items():
        no_raw_sequences(value, name)
    columns, rows = read_rows(OUT / "test_similarity_labels.csv")
    require(columns == LABEL_COLUMNS, "six-threshold label CSV columns/order differ")
    by_id = {row["pdb_id"]: row for row in rows}
    require(len(by_id) == len(rows) == len(inputs["raw_ids"]) and set(by_id) == inputs["raw_ids"],
            "six-threshold label IDs/uniqueness differ from raw test")
    normalized = {}
    for pid, row in by_id.items():
        old = old_labels[pid]
        require(row["sequence_sha256"] == old["sequence_sha256"]
                and integer(row["sequence_length"], "sequence_length") == old["sequence_length"],
                "query sequence identity changed: " + pid)
        lower = decimal_value(row["identity_lower_bound"], "identity_lower_bound")
        upper = decimal_value(row["identity_upper_bound"], "identity_upper_bound")
        exact = decimal_value(row["max_identity_exact"], "max_identity_exact", optional=True)
        require(Decimal(0) <= lower <= upper <= Decimal(1), "invalid identity interval: " + pid)
        require(exact is None or lower <= exact <= upper, "exact maximum is outside bounds: " + pid)
        require(bool(row["similarity_status"].strip()), "missing similarity status: " + pid)
        flags = [boolean(row["le_%d" % t], "le_%d" % t) for t in THRESHOLDS]
        require(flags == sorted(flags), "six threshold labels are not nested: " + pid)
        for threshold, flag in zip(THRESHOLDS, flags):
            boundary = Decimal(threshold) / 100
            require(upper <= boundary if flag else lower > boundary,
                    "threshold flag lacks a strict bound certificate: %s <=%d" % (pid, threshold))
            if threshold in legacy.THRESHOLDS:
                require(flag == old["le_%d" % threshold], "an original threshold label changed: " + pid)
        witness = row["witness_train_pdb_id"].strip()
        matches = integer(row["witness_matches"], "witness_matches", optional=True)
        aligned_length = integer(row["witness_alignment_length"], "witness_alignment_length", optional=True)
        if witness:
            require(witness in inputs["train_ids"] and matches is not None and aligned_length is not None
                    and aligned_length > 0 and 0 <= matches <= aligned_length,
                    "invalid actual-train alignment witness: " + pid)
            require(float(lower) <= matches / aligned_length + 1e-12
                    and matches / aligned_length <= float(upper) + 1e-12,
                    "alignment witness is outside bounds: " + pid)
            for threshold, flag in zip(THRESHOLDS, flags):
                if not flag:
                    require(100 * matches > threshold * aligned_length,
                            "false threshold flag lacks a strict integer witness: " + pid)
        else:
            require(lower == 0 and all(flags), "missing witness for a positive/above-threshold bound: " + pid)
            require(matches in (None, 0) and aligned_length in (None, 0, 1),
                    "alignment statistics exist without a witness: " + pid)
        available = boolean(row["prediction_available"], "prediction_available")
        exclusion = row["prediction_exclusion_reason"].strip()
        require(available == old["prediction_available"]
                and exclusion == old["prediction_exclusion_reason"], "prediction coverage changed: " + pid)
        normalized[pid] = dict(
            row, sequence_length=old["sequence_length"], identity_lower_bound=float(lower),
            identity_upper_bound=float(upper), max_identity_exact=None if exact is None else float(exact),
            witness_matches=matches, witness_alignment_length=aligned_length,
            prediction_available=available, **{"le_%d" % t: flag for t, flag in zip(THRESHOLDS, flags)})
    return normalized, metadata


def add_training_populations(inputs, audit):
    """Attach the previously checked, model-specific retained training counts."""
    audit["full"]["actual_training_count"] = len(inputs["train_ids"])
    audit["full"]["actual_training_count_source"] = dict(
        file=inputs["identities"]["train_manifest"], field="len(samples)")
    specifications = {
        "3dprot": (".codex_runtime/lp_external_fair_v1/3dprot_seed42/prepare_summary.json", "train", "val"),
        "deepdtagen": (".codex_runtime/lp_external_fair_v1/deepdtagen_seed42/prepare_summary.json", "train", "val"),
        "tankbind": (".codex_runtime/lp_external_fair_v1/tankbind_seed42/metadata.json", "splits.train", "splits.val"),
        "caster": ("Model/LP_PDBBind_ExternalFair_v1/caster_seed42/dataset_summary.json", "split_counts.train", "split_counts.val"),
        "attentionmgt": (".codex_runtime/lp_external_fair_v1/attentionmgt_seed42/prepare_summary.json", "train", "val"),
    }
    for model, (relative, train_field, val_field) in specifications.items():
        path = ROOT / relative
        data = read_json(path)
        def lookup(field):
            value = data
            for component in field.split("."):
                value = value[component]
            require(type(value) is int and value > 0, "invalid retained training count: " + model)
            return value
        audit[model].update(actual_training_count=lookup(train_field), actual_validation_count=lookup(val_field),
                            actual_training_count_source=dict(file=file_identity(path), field=train_field,
                                                              validation_field=val_field))
    directory = ROOT / "Model/LP_PDBBind_ExternalFair_v1/graphdta_seed42"
    counts = {}
    identities = {}
    for split in ("train", "val"):
        path = directory / (split + "_rows.csv")
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            require(reader.fieldnames and "pdb_id" in reader.fieldnames, "GraphDTA rows lack PDB IDs")
            ids = [row["pdb_id"] for row in reader]
        require(len(ids) == len(set(ids)) > 0, "GraphDTA retained rows are not unique")
        counts[split], identities[split] = len(ids), file_identity(path)
    audit["graphdta"].update(actual_training_count=counts["train"], actual_validation_count=counts["val"],
                              actual_training_count_source=dict(files=identities, field="CSV data rows excluding header"))


def require_previous_results(full_rows, model_rows):
    """Require numeric equality, including the previous computation order."""
    paths = {"full": legacy.OUT / "threshold_metrics.csv",
             "common": legacy.OUT / "external_models/common_threshold_metrics.csv",
             "native": legacy.OUT / "external_models/native_threshold_metrics.csv"}
    references = {name: read_rows(path)[1] for name, path in paths.items()}
    current = {"full": {row["threshold_pct"]: row for row in full_rows}}
    for cohort in ("common", "native"):
        current[cohort] = {(row["model"], row["threshold_pct"]): row
                           for row in model_rows if row["cohort"] == cohort}
    checks = {}
    for cohort, previous in references.items():
        require(len(previous) == len(legacy.THRESHOLDS) * (1 if cohort == "full" else len(MODELS)),
                "previous result table has unexpected rows: " + cohort)
        for old in previous:
            threshold = int(old["threshold_pct"])
            key = threshold if cohort == "full" else (old["model"], threshold)
            new = current[cohort][key]
            count_fields = ("N_raw_test", "N_evaluated", "N_no_prediction") if cohort == "full" else (
                "N_raw_test", "N_evaluated", "N_not_evaluated")
            for field in count_fields:
                require(int(old[field]) == new[field], "original count changed: %s/%s/%s" % (cohort, key, field))
            for name in METRIC_NAMES:
                expected = None if old[name] == "" else float(old[name])
                require(expected == new[name], "original metric changed: %s/%s/%s" % (cohort, key, name))
            if cohort != "full":
                require(old["cohort_key_sha256"] == new["cohort_key_sha256"], "original cohort keys changed")
        checks[cohort] = dict(file=file_identity(paths[cohort]), rows_checked=len(previous),
                              metric_comparison="exact binary64 numeric equality; no tolerance", passed=True)
    return checks


def relative_changes(rows):
    lookup = {(row["model"], row["threshold_pct"]): row for row in rows if row["cohort"] == "common"}
    output, undefined = [], {}
    for model in MODELS:
        baseline = lookup[model, 45]
        for threshold in THRESHOLDS[:-1]:
            selected = lookup[model, threshold]
            row = dict(model=model, threshold_pct=threshold, N_evaluated=selected["N_evaluated"],
                       reference_threshold_pct=45, reference_N_evaluated=baseline["N_evaluated"])
            reasons = {}
            for metric in METRIC_NAMES:
                field = metric + ("_change_pct" if metric in ("RMSE", "MAE") else "_change")
                value, reference = selected[metric], baseline[metric]
                if value is None or reference is None:
                    row[field], reasons[field] = None, "metric_undefined_at_selected_or_reference_threshold"
                elif metric in ("RMSE", "MAE"):
                    if reference == 0:
                        row[field], reasons[field] = None, "zero_reference_denominator"
                    else:
                        row[field] = 100 * (value / reference - 1)
                else:
                    row[field] = value - reference
            output.append(row)
            if reasons:
                undefined["%s/%d" % (model, threshold)] = reasons
    return output, undefined


def write_report(path, full_rows, rows, counts, audit, reasons, changes):
    lookup = {(row["cohort"], row["model"], row["threshold_pct"]): row for row in rows}
    count_headers = ["≤%d%% (N=%d)" % (t, counts[t]["common"]) for t in THRESHOLDS]
    lines = ["# LP-PDBBind：20/25/30/35/40/45% 蛋白相似度分层", "",
             "本次新增 ≤20%、≤25%，保留原 ≤30%、≤35%、≤40%、≤45%。"
             "当前 Full 与六个外部模型均复用原冻结预测，没有训练、推理或更换 checkpoint；"
             "原四阈值的 Full、共同集与 native 指标均已按原计算顺序逐值复核，数值完全一致。", "",
             "七模型共同可预测测试集共 %s 条。六个累计子集的共同样本数依次为 %s；"
             "各阈值主表内所有模型使用完全相同的 PDB keys。" % (
                 format(audit["common_count"], ","), "、".join(str(counts[t]["common"]) for t in THRESHOLDS)), "",
             "## Full 原生预测覆盖：全部五项指标", "",
             format_table(["上限", "原始 test N", "可评估 N", "无预测 N"] + list(METRIC_NAMES),
                          [["≤%d%%" % row["threshold_pct"], row["N_raw_test"], row["N_evaluated"], row["N_no_prediction"]]
                           + [display(row[name]) for name in METRIC_NAMES] for row in full_rows]), ""]
    for metric in ("CI", "RMSE"):
        lines.extend(["## 共同样本上的 " + metric, "",
                      format_table(["模型"] + count_headers,
                                   [[NAMES[model]] + [display(lookup["common", model, t][metric]) for t in THRESHOLDS]
                                    for model in MODELS]), ""])
    lines.extend(["## 共同样本：全部五项指标", "",
                  format_table(["模型", "上限", "N"] + list(METRIC_NAMES),
                               [[NAMES[row["model"]], "≤%d%%" % row["threshold_pct"], row["N_evaluated"]]
                                + [display(row[name]) for name in METRIC_NAMES]
                                for model in MODELS for row in rows if row["cohort"] == "common" and row["model"] == model]), "",
                  "## 各阈值相对 ≤45% 的变化（共同样本）", "",
                  format_table(["模型", "上限", "N", "CI 差", "RMSE 变化", "MAE 变化", "Pearson 差", "Spearman 差"],
                               [[NAMES[row["model"]], "≤%d%%" % row["threshold_pct"], row["N_evaluated"]]
                                + [("—" if row[field] is None else ("%+.2f%%" if field.endswith("_pct") else "%+.6f") % row[field])
                                   for field in ("CI_change", "RMSE_change_pct", "MAE_change_pct", "Pearson_change", "Spearman_change")]
                                for row in changes]), "",
                  "CI、Pearson、Spearman 显示绝对差；RMSE、MAE 显示相对 ≤45% 的百分比变化。"
                  "阈值收紧会同时改变样本数与组成，上述变化描述这些累计子集，不能单独归因为相似度。", "",
                  "## Native 补充：各模型全部可用预测", "",
                  "不同模型的 native 样本数不同；同一阈值的模型间比较以共同样本主表为准。", "",
                  format_table(["模型", "上限", "N"] + list(METRIC_NAMES),
                               [[NAMES[row["model"]], "≤%d%%" % row["threshold_pct"], row["N_evaluated"]]
                                + [display(row[name]) for name in METRIC_NAMES]
                                for model in MODELS for row in rows if row["cohort"] == "native" and row["model"] == model]), "",
                  "## 分组与来源口径", "",
                  "六个标签均相对当前 Full 实际训练集 %s 条计算；外部模型的实际训练池不同，"
                  "没有针对各自训练集重新计算相似度。本结果比较同一固定测试分层，"
                  "不代表每个模型对其自身训练集均满足对应同源度阈值。" % format(audit["reference_train_count"], ","), "",
                  "沿用官方全局 Needleman–Wunsch/BLOSUM62，gap open −10、gap extend −0.5；"
                  "identity=匹配数/含 gap 的总对齐长度，固定 test → train 与首条最优路径，包含等于阈值边界。"
                  "区间端点是证书；只有精确计算过最大值才填写 max_identity_exact。"
                  "配体沿用历史 LP 原划分，本次不另加配体阈值或重新划分数据。", "",
                  "Full 使用当前 MoLFormer early-K/V 冻结预测；旧 sealed_seven 报告中的 Full v2 "
                  "仅作为六个外部预测的历史来源记录，没有进入本次 Full 结果。"
                  "TankBind 保留原生配体位姿与结合位点，AttentionMGT 保留预训练 ESM2 输入口径。", "",
                  "CI 忽略真值差 ≤1e−8 的样本对；预测差 ≤1e−8 的可比较对只记互斥的 0.5 分。"
                  "Spearman 使用 scipy 平均并列秩。无样本或样本不足时，无法定义的指标留空，"
                  "报告显示 —，原因逐项记录于 status.json；可定义的 RMSE、MAE 仍照实保留。", "",
                  "## 训练与预测覆盖", "",
                  format_table(["模型", "实际 train N", "已有预测 N", "原始 test 缺预测 N"]
                               + ["≤%d%% native N" % t for t in THRESHOLDS],
                               [[NAMES[model], audit["models"][model]["actual_training_count"],
                                 audit["models"][model]["native_count"],
                                 audit["raw_test_count"] - audit["models"][model]["native_count"]]
                                + [lookup["native", model, t]["N_evaluated"] for t in THRESHOLDS]
                                for model in MODELS]), "",
                  "原始 test 共 %s 条，Full 已有预测 %s 条。缺预测样本仍保留于标签与原始分层计数，"
                  "不填零、不补推理；逐条缺失原因在 cohort_membership.csv，计数来源及 SHA-256 在 source_audit.json。" % (
                      format(audit["raw_test_count"], ","), format(audit["models"]["full"]["native_count"], ",")), "",
                  "results-only ZIP 包含本次六阈值输入元数据、逐条预测与标签、三类指标表、覆盖账本及来源记录；"
                  "不含原始序列、模型权重或代码。MANIFEST.json 校验包内文件，transfer/ 内保留 ZIP SHA-256 与 receipt。", ""])
    unavailable = [(key, value) for key, value in reasons.items() if value]
    if unavailable:
        lines.extend(["不可计算指标：", ""] + ["- `%s`：%s" % (key, "; ".join("%s=%s" % item for item in value.items()))
                                                     for key, value in unavailable] + [""])
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def build():
    require(OUT.is_dir(), "new six-threshold label directory is missing")
    inputs = load_fixed_inputs()
    labels, metadata = validate_labels(inputs)
    frames, common_ids, model_audit = load_models(inputs)
    add_training_populations(inputs, model_audit)
    common, truth = set(common_ids), {pid: float(inputs["source"][pid]["value"]) for pid in labels}
    # Preserve the Full-only manifest order and the old external sorted order.
    full_joined = pd.DataFrame([
        dict(labels[pid], lmdb_key=inputs["test_keys"][i], y_true=float(inputs["labels"][i]),
             prediction=float(inputs["predictions"][i])) for i, pid in enumerate(inputs["test_ids"])])
    for field in ("witness_matches", "witness_alignment_length"):
        full_joined[field] = pd.array(full_joined[field], dtype="Int64")
    full_joined = full_joined[["pdb_id", "lmdb_key", "y_true", "prediction"]
                              + [field for field in LABEL_COLUMNS if field != "pdb_id"]]
    full_rows, rows, reasons, counts = [], [], {}, {}
    for threshold in THRESHOLDS:
        field = "le_%d" % threshold
        selected_raw = {pid for pid, row in labels.items() if row[field]}
        selected_full = full_joined[full_joined[field]]
        values, unavailable = metrics(selected_full.y_true.to_numpy(), selected_full.prediction.to_numpy())
        full_rows.append(dict(threshold_pct=threshold, N_raw_test=len(selected_raw), N_evaluated=len(selected_full),
                              N_no_prediction=len(selected_raw) - len(selected_full), **values))
        reasons["full_only/%d" % threshold] = unavailable
        common_selected = sorted(common & selected_raw)
        counts[threshold] = dict(raw=len(selected_raw), full=len(selected_full), common=len(common_selected),
                                 common_key_sha256=digest_keys(common_selected))
        for model, frame in frames.items():
            for cohort, ids in (("common", common_selected), ("native", sorted(set(frame.index) & selected_raw))):
                values, unavailable = metrics([truth[pid] for pid in ids], frame.loc[ids, "prediction"].to_numpy())
                reasons["%s/%s/%d" % (cohort, model, threshold)] = unavailable
                rows.append(dict(cohort=cohort, model=model, model_name=NAMES[model], threshold_pct=threshold,
                                 N_raw_test=len(selected_raw), N_evaluated=len(ids),
                                 N_not_evaluated=len(selected_raw) - len(ids), cohort_key_sha256=digest_keys(ids), **values))
    previous_checks = require_previous_results(full_rows, rows)
    changes, change_reasons = relative_changes(rows)
    exclusions = {}
    for model in EXTERNAL:
        provenance = read_json(ROOT / "Model/LP_PDBBind_ExternalFair_v1" / (model + "_seed42/test_predictions.provenance.json"))
        exclusions[model] = {row["lmdb_key"][:-8]: row["reason"] for row in provenance["excluded_inputs"]}
    membership = []
    for pid in sorted(labels):
        row = dict(pdb_id=pid, y_true=truth[pid], common_available=pid in common,
                   **{"le_%d" % t: labels[pid]["le_%d" % t] for t in THRESHOLDS})
        for model in MODELS:
            available = pid in frames[model].index
            row[model + "_available"] = available
            row[model + "_missing_reason"] = "" if available else (
                labels[pid]["prediction_exclusion_reason"] if not labels[pid]["prediction_available"] else exclusions[model][pid])
        membership.append(row)
    joined = [dict(model=model, pdb_id=pid, y_true=truth[pid], prediction=float(frame.loc[pid, "prediction"]),
                   common_available=pid in common, **{"le_%d" % t: labels[pid]["le_%d" % t] for t in THRESHOLDS})
              for model, frame in frames.items() for pid in sorted(frame.index)]
    audit = dict(scope="six_identity_thresholds_seven_frozen_models", thresholds_pct=list(THRESHOLDS),
                 sealed_external_report=file_identity(SEALED_REPORT), models=model_audit,
                 label_inputs={name: file_identity(OUT / name) for name in COPY_INPUTS},
                 fixed_inputs=inputs["identities"], raw_test_count=len(labels), common_count=len(common_ids),
                 common_key_sha256=COMMON_KEY_SHA256, subset_counts=counts,
                 reference_train_count=len(inputs["train_ids"]), full_reference_train=inputs["identities"]["train_manifest"],
                 similarity_reference="same current Full actual-train reference for all models; not model-specific train identities",
                 previous_four_threshold_checks=previous_checks,
                 previous_labels=file_identity(legacy.OUT / "test_similarity_labels.csv"),
                 builder_code={name: file_identity(Path(__file__).with_name(name)) for name in (
                     "build_six_threshold_results.py", "build_results.py", "build_external_results.py")},
                 metric_definitions=dict(CI="true diff >1e-8; prediction diff <=1e-8 exclusive half credit",
                                         Spearman="scipy.stats.spearmanr average tie ranks"))
    no_raw_sequences(audit, "source_audit")
    with tempfile.TemporaryDirectory(prefix=".six_results_build_", dir=str(OUT)) as temporary:
        stage = Path(temporary)
        for name in COPY_INPUTS:
            shutil.copyfile(OUT / name, stage / name)
            require(sha256(stage / name) == audit["label_inputs"][name]["sha256"], "input changed during staging: " + name)
        require(sha256(stage / "test_similarity_labels.csv") == metadata["label_complete.json"]["labels_sha256"],
                "labels changed after their certificate validation")
        for name, expected in metadata.items():
            require(read_json(stage / name) == expected, "metadata changed during staging: " + name)
        full_joined.to_csv(stage / "full_predictions_with_similarity.csv", index=False)
        full_joined.to_parquet(stage / "full_predictions_with_similarity.parquet", index=False)
        with (stage / "threshold_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=legacy.METRIC_COLUMNS)
            writer.writeheader()
            writer.writerows(full_rows)
        for cohort in ("common", "native"):
            pd.DataFrame([row for row in rows if row["cohort"] == cohort]).to_csv(
                stage / (cohort + "_threshold_metrics.csv"), index=False, float_format="%.17g")
        joined_frame = pd.DataFrame(joined)
        joined_frame.to_csv(stage / "predictions_with_similarity.csv", index=False, float_format="%.17g")
        joined_frame.to_parquet(stage / "predictions_with_similarity.parquet", index=False)
        pd.DataFrame(membership).to_csv(stage / "cohort_membership.csv", index=False, float_format="%.17g")
        write_report(stage / "RESULTS.md", full_rows, rows, counts, audit, reasons, changes)
        write_json(stage / "source_audit.json", audit)
        write_json(stage / "status.json", dict(
            status="passed", scope="six_identity_thresholds_seven_frozen_models",
            created_utc=datetime.now(timezone.utc).isoformat(), models=list(MODELS), thresholds_pct=list(THRESHOLDS),
            raw_test_count=len(labels), full_prediction_count=len(full_joined), common_count=len(common_ids),
            full_metric_rows=len(full_rows), common_metric_rows=len(rows) // 2, native_metric_rows=len(rows) // 2,
            undefined_metric_reasons=reasons, relative_45_changes=changes, relative_45_undefined_reasons=change_reasons,
            old_four_thresholds_exactly_preserved=True, previous_four_threshold_checks=previous_checks,
            similarity_status_counts=dict(Counter(row["similarity_status"] for row in labels.values())),
            exact_max_identity_count=sum(row["max_identity_exact"] is not None for row in labels.values()),
            model_retrained=False, model_inference_run=False, builder_sequence_alignments_run=False))
        members = tuple(COPY_INPUTS) + RESULT_FILES
        manifest = dict(format_version=1, scope="results_only_no_sequences_weights_code_or_cache_shards",
                        files={name: dict(bytes=(stage / name).stat().st_size, sha256=sha256(stage / name)) for name in members})
        write_json(stage / "MANIFEST.json", manifest)
        package_members = sorted(members + ("MANIFEST.json",))
        archive_path = stage / ZIP_NAME
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name in package_members:
                archive.write(stage / name, arcname=name)
        with zipfile.ZipFile(archive_path) as archive:
            require(sorted(archive.namelist()) == package_members and archive.testzip() is None, "ZIP membership/integrity differs")
            for name, identity in manifest["files"].items():
                require(hashlib.sha256(archive.read(name)).hexdigest() == identity["sha256"], "ZIP member hash differs: " + name)
        archive_identity = dict(bytes=archive_path.stat().st_size, sha256=sha256(archive_path))
        receipt = dict(status="passed", archive=ZIP_NAME, members=package_members,
                       manifest_sha256=sha256(stage / "MANIFEST.json"), **archive_identity)
        write_json(stage / (ZIP_NAME + ".receipt.json"), receipt)
        (stage / (ZIP_NAME + ".sha256")).write_text(archive_identity["sha256"] + "  " + ZIP_NAME + "\n", encoding="utf-8")
        # The old result directory is read-only throughout this builder.
        for check in previous_checks.values():
            identity = check["file"]
            require(sha256(identity["path"]) == identity["sha256"], "an old metric input changed during staging")
        transfer = OUT / "transfer"
        transfer.mkdir(exist_ok=True)
        for name in RESULT_FILES[:-1] + ("MANIFEST.json",):
            os.replace(stage / name, OUT / name)
        for name in (ZIP_NAME, ZIP_NAME + ".receipt.json", ZIP_NAME + ".sha256"):
            os.replace(stage / name, transfer / name)
        os.replace(stage / "status.json", OUT / "status.json")
    return receipt


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, ensure_ascii=False, allow_nan=False), flush=True)
