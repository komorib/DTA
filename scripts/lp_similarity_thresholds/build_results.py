#!/usr/bin/env python3
"""Validate the four sequence-identity labels and package Full-only results.

Run after run_labels.py has written label_complete.json.  This command never
loads a model or computes sequence alignments.  Production inputs and hashes
are fixed below; software fixtures should import functions in a temporary tree.
"""

import csv
import hashlib
import json
import math
import os
import pickle
import shutil
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/lp_pdbbind_similarity_thresholds_20261213"
THRESHOLDS = (30, 35, 40, 45)
EXPECTED_COUNTS = dict(raw_test=4860, model_test=4751, train=11037,
                       unique_query_sequences=2633, not_in_index=75,
                       missing_lmdb=34)
RELATIVE_INPUTS = {
    "source_csv": "data/LP_PDBBind.csv",
    "train_manifest": "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/train_manifest.json",
    "test_manifest": "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/test_manifest.json",
    "split_summary": "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/split_summary.json",
    "imported_index": "external_benchmarks/imported_index_20260721/index.pkl",
    "predictions": ".codex_runtime/early-kv-full-model-test-gpu7-20261117/test_predictions.npz",
    "full_summary": ".codex_runtime/early-kv-full-model-test-gpu7-20261117/summary.json",
    "checkpoint": ".codex_runtime/molformer-early-kv-gpu7-20261112_222241-63318/aligned_msa/best.pt",
}
EXPECTED_SHA256 = {
    "source_csv": "121ca090fede90ec87b214ddae939f2c37803b2ab7b36be6933819b29216f93a",
    "train_manifest": "def47b0307750099bcd8accc17ac5c6960d4d92ffc789daac2cadb10faf55213",
    "test_manifest": "f8741d40837568c552ca0bd3725e0b079ba855d56d2a663c0bb95c4bc09c95b8",
    "imported_index": "b89eeb580aa7727502be55fdb0222eac25b9f21a74488b6d1ef1f9fe674b112b",
    "predictions": "66136961dca14d5a16b85d0096abd12861206bdfdf2c8e83b7aee98d5cc5ea46",
    "checkpoint": "f5ecc499732ad62503b73b64d1488b1aa19032c052208d33ee6db4c2dee437ad",
}
LABEL_COLUMNS = (
    "pdb_id", "sequence_sha256", "sequence_length", "identity_lower_bound",
    "identity_upper_bound", "max_identity_exact", "similarity_status",
    "witness_train_pdb_id", "witness_matches", "witness_alignment_length",
    "le_30", "le_35", "le_40", "le_45", "prediction_available",
    "prediction_exclusion_reason",
)
METRIC_COLUMNS = (
    "threshold_pct", "N_raw_test", "N_evaluated", "N_no_prediction",
    "CI", "RMSE", "MAE", "Pearson", "Spearman",
)
COPY_INPUTS = ("test_similarity_labels.csv", "protocol.json", "input_audit.json",
               "label_complete.json")
RESULT_FILES = ("full_predictions_with_similarity.csv",
                "full_predictions_with_similarity.parquet", "threshold_metrics.csv",
                "RESULTS.md", "status.json")
ZIP_NAME = "LP_PDBBind_similarity_30_35_40_45_RESULTS_ONLY_20261213.zip"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(2 ** 20), b""):
            result.update(block)
    return result.hexdigest()


def file_identity(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha256(path))


def reject_json_constant(value):
    raise ValueError("nonfinite JSON value: " + value)


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        value = json.load(handle, parse_constant=reject_json_constant)
    require(isinstance(value, dict), "expected JSON object: %s" % path)
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames is not None and len(reader.fieldnames) == len(set(reader.fieldnames)),
                "missing or duplicate CSV columns: %s" % path)
        return tuple(reader.fieldnames), list(reader)


def boolean(value, field):
    normalized = str(value).strip().lower()
    require(normalized in {"true", "false", "1", "0"}, "invalid Boolean %s=%r" % (field, value))
    return normalized in {"true", "1"}


def decimal_value(value, field, optional=False):
    value = str(value).strip()
    if optional and not value:
        return None
    try:
        result = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("invalid number %s=%r" % (field, value)) from exc
    require(result.is_finite(), "nonfinite number %s" % field)
    return result


def integer(value, field, optional=False):
    result = decimal_value(value, field, optional=optional)
    if result is None:
        return None
    require(result == int(result), "noninteger %s" % field)
    return int(result)


def no_raw_sequences(value, location="metadata"):
    """Keep sequences out of the results-only archive, including metadata."""
    if isinstance(value, dict):
        for key, item in value.items():
            no_raw_sequences(item, location + "." + str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            no_raw_sequences(item, "%s[%d]" % (location, index))
    elif isinstance(value, str):
        alphabet = set("ARNDCQEGHILKMFPSTWYVBZX*:")
        is_alphabet_parameter = value == "ARNDCQEGHILKMFPSTWYVBZX*"
        require(not (len(value) >= 20 and set(value) <= alphabet and not is_alphabet_parameter),
                "raw amino-acid sequence would enter results archive: " + location)


def load_fixed_inputs():
    paths = {name: ROOT / relative for name, relative in RELATIVE_INPUTS.items()}
    identities = {name: file_identity(path) for name, path in paths.items()}
    for name, expected in EXPECTED_SHA256.items():
        require(identities[name]["sha256"] == expected, "fixed input SHA-256 differs: " + name)

    columns, source_rows = read_rows(paths["source_csv"])
    require({"Unnamed: 0", "new_split", "seq", "value"} <= set(columns), "source CSV fields differ")
    source = {row["Unnamed: 0"]: row for row in source_rows}
    require(len(source) == len(source_rows), "duplicate source PDB IDs")
    raw_ids = {pid for pid, row in source.items() if row["new_split"] == "test"}
    require(len(raw_ids) == EXPECTED_COUNTS["raw_test"], "raw test count differs")
    train = read_json(paths["train_manifest"])
    test = read_json(paths["test_manifest"])
    for name, manifest, expected_split in (("train", train, "train"), ("model_test", test, "test")):
        require(manifest.get("split") == expected_split
                and manifest.get("split_method") == "lp_pdbbind_official", "manifest split differs: " + name)
        samples = manifest.get("samples", [])
        require(len(samples) == EXPECTED_COUNTS[name], "manifest count differs: " + name)
        ids = [str(row["lmdb_key"]).removesuffix("_protein")
               if hasattr(str, "removesuffix") else str(row["lmdb_key"])[:-8] for row in samples]
        require(len(set(ids)) == len(ids), "duplicate manifest PDB IDs: " + name)
        for pid, sample in zip(ids, samples):
            require(pid in source and source[pid]["new_split"] == expected_split,
                    "manifest/source split mismatch: " + pid)
            require(float(source[pid]["value"]) == float(sample["label"]),
                    "manifest/source label mismatch: " + pid)
    train_ids = {str(row["lmdb_key"])[:-8] for row in train["samples"]}
    test_keys = [str(row["lmdb_key"]) for row in test["samples"]]
    test_ids = [key[:-8] for key in test_keys]
    require(set(test_ids) <= raw_ids and not train_ids.intersection(test_ids), "train/test membership differs")

    with np.load(paths["predictions"], allow_pickle=False) as archive:
        require({"keys", "labels", "predictions"} <= set(archive.files), "Full prediction fields differ")
        keys = archive["keys"].astype(str).tolist()
        labels = np.asarray(archive["labels"], dtype=np.float64)
        predictions = np.asarray(archive["predictions"], dtype=np.float64)
    require(keys == test_keys and len(keys) == len(set(keys)), "Full prediction keys/order differ from test manifest")
    require(labels.shape == predictions.shape == (EXPECTED_COUNTS["model_test"],), "Full prediction shape differs")
    require(np.isfinite(labels).all() and np.isfinite(predictions).all(), "nonfinite Full predictions/labels")
    require(np.array_equal(labels, np.asarray([row["label"] for row in test["samples"]], dtype=float)),
            "Full labels differ from test manifest")
    summary = read_json(paths["full_summary"])
    require(summary.get("status") == "fixed_early_kv_full_model_test_complete"
            and summary.get("test_count") == len(keys), "Full evaluation summary differs")
    require(summary["checkpoint"]["sha256"] == EXPECTED_SHA256["checkpoint"], "Full checkpoint provenance differs")
    require(summary.get("prediction_sha256") == EXPECTED_SHA256["predictions"], "Full prediction provenance differs")
    require(summary["test_manifest"]["sha256"] == EXPECTED_SHA256["test_manifest"], "Full manifest provenance differs")
    require(summary.get("test_used_for_selection") is False and summary.get("optimizer_steps") == 0,
            "Full evaluation is not fixed-checkpoint test inference")
    training_summary_identity = summary["training_summary"]
    training_summary_path = Path(training_summary_identity["path"])
    require(sha256(training_summary_path) == training_summary_identity["sha256"], "Full training summary changed")
    training_summary = read_json(training_summary_path)
    require(training_summary["training_config"]["manifests"]["train"]["sha256"]
            == EXPECTED_SHA256["train_manifest"], "Full actual training reference differs")
    require(training_summary["aligned_msa"]["checkpoint"]["sha256"] == EXPECTED_SHA256["checkpoint"],
            "Full selected training checkpoint differs")
    identities["training_summary"] = file_identity(training_summary_path)

    # This pinned, local pickle is the existing historical split index.
    with paths["imported_index"].open("rb") as handle:
        imported = pickle.load(handle)
    index_test = {str(row["lmdb_key"])[:-8] for row in imported if row["split"] == "test"}
    missing_index = raw_ids - index_test
    missing_lmdb = index_test - set(test_ids)
    split_summary = read_json(paths["split_summary"])
    recorded_missing = {str(key)[:-8] for key in split_summary["missing_lmdb_keys"]["test"]}
    require(index_test <= raw_ids and set(test_ids) <= index_test, "historical index/test inclusion differs")
    require(len(missing_index) == EXPECTED_COUNTS["not_in_index"]
            and len(missing_lmdb) == EXPECTED_COUNTS["missing_lmdb"], "historical coverage counts differ")
    require(missing_lmdb == recorded_missing, "missing-LMDB reason ledger differs")
    return dict(paths=paths, identities=identities, source=source, raw_ids=raw_ids,
                train_ids=train_ids, test_ids=test_ids, test_keys=test_keys, labels=labels,
                predictions=predictions, full_summary=summary, missing_index=missing_index,
                missing_lmdb=missing_lmdb)


def validate_labels(inputs):
    label_path = OUT / "test_similarity_labels.csv"
    complete = read_json(OUT / "label_complete.json")
    require(complete.get("status") == "passed", "similarity label run is incomplete")
    require(complete.get("labels_sha256") == sha256(label_path), "similarity labels hash differs from completion seal")
    for name in ("raw_test", "model_test", "unique_query_sequences"):
        require(complete.get(name) == EXPECTED_COUNTS[name], "completion count differs: " + name)
    metadata = {name: read_json(OUT / name) for name in ("protocol.json", "input_audit.json", "label_complete.json")}
    for name, value in metadata.items():
        no_raw_sequences(value, name)
    columns, rows = read_rows(label_path)
    require(set(columns) == set(LABEL_COLUMNS), "similarity label CSV columns differ")
    by_id = {row["pdb_id"]: row for row in rows}
    require(len(by_id) == len(rows) == EXPECTED_COUNTS["raw_test"], "similarity label rows/uniqueness differ")
    require(set(by_id) == inputs["raw_ids"], "similarity label IDs differ from all raw test IDs")
    predicted_ids = set(inputs["test_ids"])
    normalized = {}
    for pid, row in by_id.items():
        sequence = inputs["source"][pid]["seq"].replace(":", "")
        require(sequence and set(sequence) <= set("ARNDCQEGHILKMFPSTWYVBZX*"), "unsupported source sequence: " + pid)
        require(row["sequence_sha256"] == hashlib.sha256(sequence.encode("ascii")).hexdigest(),
                "sequence identity hash differs: " + pid)
        require(integer(row["sequence_length"], "sequence_length") == len(sequence), "sequence length differs: " + pid)
        lower = decimal_value(row["identity_lower_bound"], "identity_lower_bound")
        upper = decimal_value(row["identity_upper_bound"], "identity_upper_bound")
        exact = decimal_value(row["max_identity_exact"], "max_identity_exact", optional=True)
        require(Decimal(0) <= lower <= upper <= Decimal(1), "invalid identity interval: " + pid)
        if exact is not None:
            require(lower <= exact <= upper, "exact max lies outside interval bounds: " + pid)
        require(bool(row["similarity_status"].strip()), "missing similarity status: " + pid)
        flags = [boolean(row["le_%d" % threshold], "le_%d" % threshold) for threshold in THRESHOLDS]
        require(flags == sorted(flags), "four threshold labels are not nested: " + pid)
        for threshold, flag in zip(THRESHOLDS, flags):
            boundary = Decimal(threshold) / 100
            require(upper <= boundary if flag else lower > boundary,
                    "threshold label is not strictly certified by bounds: %s <=%d" % (pid, threshold))
        witness = row["witness_train_pdb_id"].strip()
        matches = integer(row["witness_matches"], "witness_matches", optional=True)
        aligned_length = integer(row["witness_alignment_length"], "witness_alignment_length", optional=True)
        if witness:
            require(witness in inputs["train_ids"] and matches is not None and aligned_length is not None
                    and 0 <= matches <= aligned_length and aligned_length > 0,
                    "invalid actual-train alignment witness: " + pid)
            require(float(lower) <= matches / aligned_length + 1e-12
                    and matches / aligned_length <= float(upper) + 1e-12,
                    "alignment witness lies outside certified bounds: " + pid)
            for threshold, flag in zip(THRESHOLDS, flags):
                if not flag:
                    require(100 * matches > threshold * aligned_length,
                            "false threshold label lacks strict integer witness: " + pid)
        else:
            require(lower == 0 and all(flags), "nonzero/above-threshold lower bound has no witness: " + pid)
            require(matches in (None, 0) and aligned_length in (None, 0, 1),
                    "nonempty alignment statistics without a train witness: " + pid)
        available = boolean(row["prediction_available"], "prediction_available")
        require(available == (pid in predicted_ids), "prediction availability differs: " + pid)
        exclusion = row["prediction_exclusion_reason"].strip()
        require(not exclusion if available else bool(exclusion), "prediction exclusion reason differs: " + pid)
        normalized[pid] = dict(row, sequence_length=len(sequence), identity_lower_bound=float(lower),
                              identity_upper_bound=float(upper), max_identity_exact=None if exact is None else float(exact),
                              witness_matches=matches, witness_alignment_length=aligned_length,
                              prediction_available=available, **{"le_%d" % t: f for t, f in zip(THRESHOLDS, flags)})
    require(len({row["sequence_sha256"] for row in normalized.values()}) == EXPECTED_COUNTS["unique_query_sequences"],
            "unique normalized query sequence count differs")
    return normalized, metadata


def metrics(labels, predictions):
    """CI uses true/prediction tolerance 1e-8, with exclusive half credit."""
    labels = np.asarray(labels, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    require(labels.shape == predictions.shape and labels.ndim == 1, "metric vector shape differs")
    require(np.isfinite(labels).all() and np.isfinite(predictions).all(), "nonfinite metric input")
    names = ("CI", "RMSE", "MAE", "Pearson", "Spearman")
    values = {name: None for name in names}
    reasons = {}
    if not len(labels):
        return values, {name: "no_evaluated_samples" for name in names}
    residual = labels - predictions
    values["RMSE"] = float(np.sqrt(np.mean(residual ** 2)))
    values["MAE"] = float(np.mean(np.abs(residual)))
    comparable = 0
    concordant = 0.0
    for index in range(len(labels)):
        dy = labels[index] - labels[index + 1:]
        dp = predictions[index] - predictions[index + 1:]
        valid = np.abs(dy) > 1e-8
        tied_prediction = np.abs(dp) <= 1e-8
        comparable += int(valid.sum())
        concordant += float(np.sum(valid & tied_prediction)) * 0.5
        concordant += float(np.sum(valid & ~tied_prediction & ((dy * dp) > 0)))
    if comparable:
        values["CI"] = concordant / comparable
    else:
        reasons["CI"] = "no_true_label_pairs_differ_by_more_than_1e-8"
    if len(labels) < 2:
        reasons.update(Pearson="fewer_than_two_evaluated_samples", Spearman="fewer_than_two_evaluated_samples")
    elif np.ptp(labels) == 0 or np.ptp(predictions) == 0:
        reasons.update(Pearson="constant_labels_or_predictions", Spearman="constant_labels_or_predictions")
    else:
        values["Pearson"] = float(np.corrcoef(labels, predictions)[0, 1])
        values["Spearman"] = float(spearmanr(labels, predictions)[0])
    for name, value in values.items():
        require(value is None or math.isfinite(value), "nonfinite computed metric: " + name)
    return values, reasons


def display(value):
    return "—" if value is None else "%.6f" % value


def write_report(path, metric_rows, metric_reasons, inputs, labels):
    rows = []
    for row in metric_rows:
        rows.append("| ≤%d%% | %d | %d | %d | %s | %s | %s | %s | %s |" % (
            row["threshold_pct"], row["N_raw_test"], row["N_evaluated"], row["N_no_prediction"],
            *(display(row[name]) for name in ("CI", "RMSE", "MAE", "Pearson", "Spearman"))))
    narrow = metric_rows[0]
    first = ("固定 Full 模型在蛋白序列相似度 ≤30%% 子集中有 %d 条可评估预测，CI %s、RMSE %s。"
             "以下四组均从同一冻结 checkpoint 的既有 test 预测复算，没有重新训练或推理。" % (
                 narrow["N_evaluated"], display(narrow["CI"]), display(narrow["RMSE"])))
    missing = len(inputs["raw_ids"]) - len(inputs["test_ids"])
    unavailable = []
    for threshold, reasons in metric_reasons.items():
        if reasons:
            unavailable.append("- ≤%s%%：%s。" % (threshold, "; ".join("%s=%s" % item for item in reasons.items())))
    reason_text = "\n".join(unavailable) if unavailable else "四组指标均可计算。"
    exact_count = sum(row["max_identity_exact"] is not None for row in labels.values())
    text = "\n".join([
        "# LP-PDBBind Full 模型：30/35/40/45% 蛋白相似度补充分层", "", first, "",
        "| 相似度上限 | 原始 test N | 可评估 N | 无预测 N | CI | RMSE | MAE | Pearson | Spearman |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|", *rows, "",
        "四组是累积子集。每个原始 test 样本相对实际训练集 11,037 条记录取蛋白相似度最大值，"
        "分别判断其是否 ≤30%、≤35%、≤40%、≤45%；配体沿用历史 LP 原划分规则，"
        "本次不增加配体相似度阈值，亦不重新划分 train/validation/test。", "",
        "比对沿用官方 Needleman–Wunsch 全局算法：BLOSUM62、gap open −10、gap extend −0.5；"
        "identity=相同字符数/对齐后长度（包含 gap）。序列来自固定原始 CSV 的 seq 列，去除冒号链分隔符。"
        "固定方向为 test → actual train，使用官方首条最优比对路径，阈值以整数交叉乘法判断，包含等于边界。", "",
        "阈值证书不是近似筛选：数学上界已证明 ≤30%% 或官方比对见证已证明 >45%% 时可以提前结束；"
        "其余样本继续完成足以确定四个标签的计算。identity_lower_bound/identity_upper_bound 明确保留区间，"
        "只有完成精确最大值计算的样本填写 max_identity_exact（本次 %d/%d 条）。"
        "不把证书区间的端点冒充连续最大 identity。" % (exact_count, len(labels)), "",
        "采用历史固定 train 的 11,037 条模型训练样本与原始 test 4,860 条，"
        "没有采用 2026-12-13 官方新版清空部分 train/val 归属的修改，也没有重训 checkpoint。", "",
        "原始 test 共 %d 条，既有 Full 预测覆盖 %d 条（%.2f%%），缺少 %d 条："
        "%d 条在历史导入 split index 中已未保留，现有记录不能确定其最初逐项剔除原因；"
        "%d 条在 index 中但缺少 LMDB，对应已有 split_summary.json 缺失账本。"
        "无预测样本仍参与相似度标签与原始分层计数，指标只在有既有预测的样本上计算。" % (
            len(labels), len(inputs["test_ids"]), 100 * len(inputs["test_ids"]) / len(labels), missing,
            len(inputs["missing_index"]), len(inputs["missing_lmdb"])), "",
        "CI 忽略真值差 ≤1e-8 的样本对；预测差 ≤1e-8 的可比较样本对只计 0.5 分，其余按同序计分。"
        "Spearman 使用 scipy.stats.spearmanr 的平均并列秩，与此前 case-study 分析口径一致；"
        "原 Full summary 中 Spearman 使用 legacy stable-rank，因此不将该字段视为本表 Spearman 的精确校验值。"
        "RMSE、MAE、Pearson 已与固定 Full summary 复核。不可计算指标写空值，原因记录于 status.json。", "",
        reason_text, "", "固定输入 SHA-256：", "",
        *["- `%s`: `%s`" % (name, inputs["identities"][name]["sha256"])
          for name in ("source_csv", "train_manifest", "test_manifest", "checkpoint", "predictions")], "",
        "官方源码：", "",
        "- [相似度算法](https://github.com/THGLab/LP-PDBBind/blob/master/dataset_creation/calc_similarities.ipynb)",
        "- [原始划分与阈值](https://github.com/THGLab/LP-PDBBind/blob/master/dataset_creation/create_splitting.ipynb)",
        "- [跨类别蛋白泄露修复](https://github.com/THGLab/LP-PDBBind/blob/master/dataset_creation/filter_cross_category_leakage.py)", "",
        "results-only ZIP 仅包含本次四阈值标签、Full 预测连接表、指标、说明与来源记录；"
        "MANIFEST.json 列出包内文件 SHA-256，ZIP 的 SHA-256 与 receipt 位于 transfer/。", "",
    ])
    Path(path).write_text(text.rstrip() + "\n", encoding="utf-8")


def build():
    require(OUT.is_dir(), "run_labels output directory is missing: %s" % OUT)
    inputs = load_fixed_inputs()
    labels, metadata = validate_labels(inputs)
    all_metrics, _ = metrics(inputs["labels"], inputs["predictions"])
    for name in ("RMSE", "MAE", "Pearson"):
        require(math.isclose(all_metrics[name], inputs["full_summary"]["metrics"][name], rel_tol=0, abs_tol=1e-12),
                "Full metric sanity check differs: " + name)
    joined_rows = []
    for index, pid in enumerate(inputs["test_ids"]):
        joined_rows.append(dict(labels[pid], lmdb_key=inputs["test_keys"][index],
                                y_true=float(inputs["labels"][index]), prediction=float(inputs["predictions"][index])))
    joined = pd.DataFrame(joined_rows)
    for field in ("witness_matches", "witness_alignment_length"):
        joined[field] = pd.array(joined[field], dtype="Int64")
    joined = joined[["pdb_id", "lmdb_key", "y_true", "prediction"]
                    + [name for name in LABEL_COLUMNS if name != "pdb_id"]]
    metric_rows, metric_reasons = [], {}
    for threshold in THRESHOLDS:
        field = "le_%d" % threshold
        raw_count = sum(row[field] for row in labels.values())
        selected = joined[joined[field]]
        values, reasons = metrics(selected.y_true.to_numpy(), selected.prediction.to_numpy())
        metric_rows.append(dict(threshold_pct=threshold, N_raw_test=raw_count, N_evaluated=len(selected),
                                N_no_prediction=raw_count - len(selected), **values))
        metric_reasons[str(threshold)] = reasons

    # Build everything in a temporary staging directory; status is published last.
    with tempfile.TemporaryDirectory(prefix=".results_build_", dir=str(OUT)) as temporary:
        stage = Path(temporary)
        for name in COPY_INPUTS:
            shutil.copyfile(OUT / name, stage / name)
        require(sha256(stage / "test_similarity_labels.csv") == metadata["label_complete.json"]["labels_sha256"],
                "labels changed during result staging")
        for name, expected in metadata.items():
            require(read_json(stage / name) == expected, "metadata changed during result staging: " + name)
        joined.to_csv(stage / RESULT_FILES[0], index=False, float_format="%.17g")
        joined.to_parquet(stage / RESULT_FILES[1], index=False)
        # Empty metrics remain blank in CSV; their explicit reasons are in status.
        with (stage / "threshold_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=METRIC_COLUMNS)
            writer.writeheader()
            writer.writerows(metric_rows)
        write_report(stage / "RESULTS.md", metric_rows, metric_reasons, inputs, labels)
        status = dict(
            status="passed", scope="Full_only_four_sequence_identity_thresholds",
            created_utc=datetime.now(timezone.utc).isoformat(), thresholds_pct=list(THRESHOLDS),
            raw_test_count=len(labels), evaluated_test_count=len(joined), training_reference_count=len(inputs["train_ids"]),
            unique_query_sequences=EXPECTED_COUNTS["unique_query_sequences"], inputs=inputs["identities"],
            label_input_sha256=sha256(stage / "test_similarity_labels.csv"),
            label_complete_sha256=sha256(stage / "label_complete.json"),
            protocol_sha256=sha256(stage / "protocol.json"), input_audit_sha256=sha256(stage / "input_audit.json"),
            similarity_status_counts=dict(Counter(row["similarity_status"] for row in labels.values())),
            exact_max_identity_count=sum(row["max_identity_exact"] is not None for row in labels.values()),
            coverage=dict(not_in_historical_imported_index=len(inputs["missing_index"]),
                          in_index_but_missing_lmdb=len(inputs["missing_lmdb"]),
                          earliest_index_exclusion_reason="not_recorded_in_available_source_artifacts"),
            metric_reasons=metric_reasons, threshold_results=metric_rows,
            metric_definitions=dict(CI="true difference >1e-8; prediction difference <=1e-8 gives exclusive half credit",
                                    Spearman="scipy.stats.spearmanr; average ranks for ties"),
            full_summary_sanity=dict(RMSE=all_metrics["RMSE"], MAE=all_metrics["MAE"], Pearson=all_metrics["Pearson"],
                                     passed=True, legacy_full_summary_spearman_not_used=True),
            continuous_identity_policy="bounds are certificates; exact max is populated only when explicitly computed",
            frozen_historical_train=True, model_retrained=False, model_inference_run=False,
        )
        write_json(stage / "status.json", status)
        members = tuple(COPY_INPUTS) + tuple(RESULT_FILES)
        manifest = dict(format_version=1, scope="results_only_no_sequences_weights_code_or_cache_shards",
                        files={name: dict(bytes=(stage / name).stat().st_size, sha256=sha256(stage / name)) for name in members})
        write_json(stage / "MANIFEST.json", manifest)
        package_members = sorted(members + ("MANIFEST.json",))
        archive_path = stage / ZIP_NAME
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name in package_members:
                archive.write(stage / name, arcname=name)
        with zipfile.ZipFile(archive_path) as archive:
            require(sorted(archive.namelist()) == package_members and archive.testzip() is None,
                    "results ZIP membership/integrity differs")
            for name, identity in manifest["files"].items():
                require(hashlib.sha256(archive.read(name)).hexdigest() == identity["sha256"],
                        "archived file hash differs: " + name)
        archive_identity = dict(bytes=archive_path.stat().st_size, sha256=sha256(archive_path))
        receipt = dict(status="passed", archive=ZIP_NAME, **archive_identity,
                       members=package_members, manifest_sha256=sha256(stage / "MANIFEST.json"),
                       excluded_content=["input_sequences", "weights", "source_code", "cache_shards", "historical_stage1_results"])
        write_json(stage / (ZIP_NAME + ".receipt.json"), receipt)
        (stage / (ZIP_NAME + ".sha256")).write_text(archive_identity["sha256"] + "  " + ZIP_NAME + "\n", encoding="utf-8")
        transfer = OUT / "transfer"
        transfer.mkdir(exist_ok=True)
        for name in RESULT_FILES[:-1] + ("MANIFEST.json",):
            os.replace(stage / name, OUT / name)
        for name in (ZIP_NAME, ZIP_NAME + ".receipt.json", ZIP_NAME + ".sha256"):
            os.replace(stage / name, transfer / name)
        os.replace(stage / "status.json", OUT / "status.json")
    return receipt


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(build(), indent=2, ensure_ascii=False, allow_nan=False))
