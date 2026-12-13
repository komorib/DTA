#!/usr/bin/env python3
"""Stratify six sealed external LP predictions and the current Full model.

Reuse the already certified four labels. No alignment, training, checkpoint
selection, or inference is performed. The primary comparison uses common keys;
native coverage is retained separately rather than silently filling predictions.
"""

import hashlib
import json
import math
import os
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from build_results import (
    OUT, ROOT, THRESHOLDS, file_identity, load_fixed_inputs, metrics, read_json,
    require, sha256, validate_labels, write_json,
)


DEST = OUT / "external_models"
EXTERNAL = ("tankbind", "caster", "3dprot", "graphdta", "deepdtagen", "attentionmgt")
MODELS = ("full",) + EXTERNAL
NAMES = dict(full="GerNA-Bind Full", tankbind="TankBind", caster="CASTER-DTA",
             **{"3dprot": "3DProtDTA"}, graphdta="GraphDTA", deepdtagen="DeepDTAGen",
             attentionmgt="AttentionMGT-DTA")
SEALED_REPORT = ROOT / "Model/LP_PDBBind_ExternalFair_v1/sealed_seven_test_20261017.json"
SEALED_REPORT_SHA256 = "3564b2b01e37ffa7ecceb5231000f3551c97d73827541fcb3a4750cf8f4388fc"
COMMON_KEY_SHA256 = "c4a475c98d08b6c347c8fc0c4298c7d2c4197e7400bc47733b7c98087df0517f"
ZIP_NAME = "LP_PDBBind_similarity_EXTERNAL_AND_FULL_RESULTS_ONLY_20261213.zip"
METRIC_NAMES = ("CI", "RMSE", "MAE", "Pearson", "Spearman")


def digest_keys(ids):
    return hashlib.sha256("\n".join(pid + "_protein" for pid in sorted(ids)).encode("utf-8")).hexdigest()


def load_models(inputs):
    require(sha256(SEALED_REPORT) == SEALED_REPORT_SHA256, "frozen external report differs")
    report = read_json(SEALED_REPORT)
    require(report["manifest_sha256"] == inputs["identities"]["test_manifest"]["sha256"],
            "external report uses a different canonical test set")
    require(report["sealed_six_external_comparison"] is True, "external comparison is not complete")
    frames = {"full": pd.DataFrame({"pdb_id": inputs["test_ids"], "prediction": inputs["predictions"]})
              .set_index("pdb_id")}
    audit = {"full": dict(predictions=inputs["identities"]["predictions"],
                          checkpoint=inputs["identities"]["checkpoint"],
                          native_count=len(frames["full"]), training_reference_count=11037)}
    allowed = {pid + "_protein" for pid in inputs["test_ids"]}
    for alias in EXTERNAL:
        directory = ROOT / "Model/LP_PDBBind_ExternalFair_v1" / (alias + "_seed42")
        archive_path = directory / "test_predictions.npz"
        sidecar_path = archive_path.with_suffix(".provenance.json")
        provenance = read_json(sidecar_path)
        frozen = report["candidates"][alias]
        archive_identity = file_identity(archive_path)
        require(archive_identity["sha256"] == frozen["archive_sha256"] == provenance["archive_sha256"],
                "external prediction archive differs from sealed run: " + alias)
        require(provenance == frozen["provenance"], "external provenance differs from sealed report: " + alias)
        checkpoint_path = directory / "best_model.pt"
        require(str(checkpoint_path) == provenance["checkpoint_path"], "external checkpoint path differs: " + alias)
        require(sha256(checkpoint_path) == provenance["checkpoint_sha256"], "external checkpoint differs: " + alias)
        source_path = Path(provenance["training_source_csv"])
        require(sha256(source_path) == provenance["training_source_sha256"], "external train source differs: " + alias)
        run_path = directory / "fair_run_manifest.json"
        require(sha256(run_path) == provenance["fair_run_manifest_sha256"], "external run manifest differs: " + alias)
        with np.load(archive_path, allow_pickle=False) as archive:
            keys = archive["keys"].astype(str).tolist()
            predictions = np.asarray(archive["predictions"], dtype=float)
        require(len(keys) == len(set(keys)) == frozen["native_count"] == provenance["exported_count"],
                "external prediction coverage/uniqueness differs: " + alias)
        require(set(keys) <= allowed and predictions.shape == (len(keys),) and np.isfinite(predictions).all(),
                "invalid external keys/predictions: " + alias)
        require(hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest() == provenance["key_sha256"],
                "external prediction key hash differs: " + alias)
        excluded = provenance["excluded_inputs"]
        excluded_keys = [row["lmdb_key"] for row in excluded]
        require(len(excluded_keys) == len(set(excluded_keys)) == provenance["excluded_count"]
                and set(keys).isdisjoint(excluded_keys) and set(keys) | set(excluded_keys) == allowed,
                "external prediction/exclusion ledger differs: " + alias)
        ids = [key[:-8] for key in keys]
        frames[alias] = pd.DataFrame({"pdb_id": ids, "prediction": predictions}).set_index("pdb_id")
        truth = np.array([float(inputs["source"][pid]["value"]) for pid in ids])
        all_values, reasons = metrics(truth, predictions)
        require(not reasons, "undefined external native sanity metric: " + alias)
        # Spearman in old reports used stable ranks; compare the invariant metrics.
        for name in ("CI", "RMSE", "MAE", "Pearson"):
            require(math.isclose(all_values[name], frozen["native_metrics"][name], rel_tol=0, abs_tol=1e-8),
                    "external native metric differs from sealed report: %s/%s" % (alias, name))
        audit[alias] = dict(predictions=archive_identity, provenance=file_identity(sidecar_path),
                            checkpoint=dict(path=str(checkpoint_path), sha256=provenance["checkpoint_sha256"]),
                            checkpoint_epoch=provenance["checkpoint_epoch"],
                            fair_run_manifest=file_identity(run_path), training_source=file_identity(source_path),
                            native_count=len(ids), excluded_count=len(excluded),
                            native_sanity_metrics=all_values, input_strata=report["input_strata"][alias])
    common = set.intersection(*(set(frame.index) for frame in frames.values()))
    require(len(common) == 4291 and digest_keys(common) == COMMON_KEY_SHA256, "external common cohort differs")
    return frames, sorted(common), audit


def format_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join("---" for _ in headers) + "|"]
                     + ["| " + " | ".join(str(value) for value in row) + " |" for row in rows])


def write_report(path, rows, counts, audit):
    lookup = {(row["cohort"], row["model"], row["threshold_pct"]): row for row in rows}
    lines = ["# LP-PDBBind：六个外部模型与 Full 的相似度分层结果", "",
             "六个外部模型没有统一呈现阈值越严格、CI 越低的趋势。DeepDTAGen 从 ≤45% 的 CI 0.587160 "
             "降到 ≤30% 的 0.558123；AttentionMGT 从 0.586186 降到 0.575894，其余模型变化较小或方向相反。"
             "六个外部模型在 ≤30% 的 RMSE 均比 ≤45% 高，增幅为 4.52%–8.74%。"
             "当前 Full 在四个阈值的共同样本上均取得最高 CI 和最低 RMSE。", "",
             "采用此前正式比较的六个外部模型冻结预测，与当前 GerNA-Bind Full 在同一批共同测试样本上复算。"
             "四个阈值、蛋白相似度标签和指标定义与刚完成的 Full 实验一致，没有重训或重新推理。", "",
             "共同可预测测试集共 4,291 条；相似度 ≤30%、≤35%、≤40%、≤45% 的共同样本数依次为 "
             + "、".join(str(counts[t]["common"]) for t in THRESHOLDS) + "。四组为累计子集。", "",
             "## 同一批样本上的 CI", "",
             format_table(["模型"] + ["≤%d%% (N=%d)" % (t, counts[t]["common"]) for t in THRESHOLDS],
                          [[NAMES[model]] + ["%.6f" % lookup["common", model, t]["CI"] for t in THRESHOLDS]
                           for model in MODELS]), "", "## 同一批样本上的 RMSE", "",
             format_table(["模型"] + ["≤%d%%" % t for t in THRESHOLDS],
                          [[NAMES[model]] + ["%.6f" % lookup["common", model, t]["RMSE"] for t in THRESHOLDS]
                           for model in MODELS]), "", "## ≤30% 相对 ≤45% 的变化", "",
             format_table(["模型", "CI 变化", "RMSE 变化", "MAE 变化"],
                          [[NAMES[model], "%+.6f" % (lookup["common", model, 30]["CI"] - lookup["common", model, 45]["CI"])]
                           + ["%+.2f%%" % (100 * (lookup["common", model, 30][metric] / lookup["common", model, 45][metric] - 1))
                              for metric in ("RMSE", "MAE")] for model in MODELS]), "",
             "阈值收紧时样本数与组成同时变化，表中变化只能描述这些累计子集上的表现，不能单独归因为相似度。"
             "本次未进行显著性检验。", "", "## 分组与来源口径", "",
             "所有模型共用相对 Full 实际训练集 11,037 条记录计算的四个标签；并非针对每个外部模型的"
             "自身训练集重新计算最大相似度。外部模型来自历史 LP 同一划分，但实际训练池与可用原生输入不同，"
             "因此本表用于同一固定低相似度子集的模型比较，不代表各模型各自训练集的同源度控制实验。", "",
             "沿用官方全局 Needleman–Wunsch/BLOSUM62，gap open −10、gap extend −0.5；"
             "identity=匹配数/含 gap 的总对齐长度，test 在前、train 在后，包含等于阈值边界。"
             "标签直接复用已核验的 `test_similarity_labels.csv`，没有复用早期 case-study 的局部比对相似度。", "",
             "共同样本来源是这六个外部模型与当前 Full 的 key 交集，与此前正式比较及 case-study 的 4,291 条共同集合一致。"
             "此前 sealed_seven 报告中的旧 fullchain_all_v2_aligned 仅用于核验历史外部预测来源，"
             "本表 Full 使用当前 MoLFormer early-K/V Full 的冻结预测。", "",
             "主表和 `common_threshold_metrics.csv` 使用每个阈值内完全相同的 PDB 样本。"
             "`native_threshold_metrics.csv` 保留每个模型自己全部可用预测上的结果；其中 Full 与之前单独 Full 的四组指标一致，"
             "native 表的不同模型样本数不同。两表均包含 CI、RMSE、MAE、Pearson、Spearman。", "",
             "CI：真值差 >1e−8 才可比；预测差 ≤1e−8 只计互斥的 0.5 分。"
             "Spearman 使用 scipy 平均并列秩，与本次 Full 相似度结果一致；旧 sealed 报告的 legacy Spearman 不用于精确核对。", "",
             "TankBind 使用原生配体位姿和结合位点；AttentionMGT 使用预训练 ESM2 输入。模型原生信息不同，"
             "此处保留既有比较口径。", "", "## 预测覆盖", "",
             format_table(["模型", "已有预测 N", "原始 test 缺预测 N", "≤30% N", "≤35% N", "≤40% N", "≤45% N"],
                          [[NAMES[model], audit[model]["native_count"], 4860 - audit[model]["native_count"]]
                           + [lookup["native", model, t]["N_evaluated"] for t in THRESHOLDS]
                           for model in MODELS]), "",
             "原始 test 共 4,860 条；Full 预测覆盖 4,751 条，缺失 109 条的原因沿用上一份 Full 报告。"
             "外部预测以正式 release 的 4,751 条为输入，额外缺失原因逐项保留于 `cohort_membership.csv`。"
             "缺失预测不填零、不补算，也不进入该模型指标。", "",
             "结果包只包含本次结果表、逐条预测与标签、来源及校验记录，不含权重、原始序列或历史大包。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def build():
    inputs = load_fixed_inputs()
    labels, _ = validate_labels(inputs)
    frames, common_ids, audit = load_models(inputs)
    common = set(common_ids)
    truth = {pid: float(inputs["source"][pid]["value"]) for pid in labels}
    metric_rows, reasons, counts = [], {}, {}
    for threshold in THRESHOLDS:
        selected_raw = {pid for pid, row in labels.items() if row["le_%d" % threshold]}
        common_selected = sorted(common & selected_raw)
        counts[threshold] = dict(raw=len(selected_raw), full=len(set(inputs["test_ids"]) & selected_raw),
                                 common=len(common_selected), common_key_sha256=digest_keys(common_selected))
        for model, frame in frames.items():
            for cohort, ids in (("common", common_selected), ("native", sorted(set(frame.index) & selected_raw))):
                values, undefined = metrics([truth[pid] for pid in ids], frame.loc[ids, "prediction"].to_numpy())
                reasons["%s/%s/%d" % (cohort, model, threshold)] = undefined
                metric_rows.append(dict(cohort=cohort, model=model, model_name=NAMES[model], threshold_pct=threshold,
                                        N_raw_test=len(selected_raw), N_evaluated=len(ids),
                                        N_not_evaluated=len(selected_raw) - len(ids),
                                        cohort_key_sha256=digest_keys(ids), **values))
    previous = pd.read_csv(OUT / "threshold_metrics.csv").set_index("threshold_pct")
    for row in metric_rows:
        if row["cohort"] == "native" and row["model"] == "full":
            require(int(previous.loc[row["threshold_pct"], "N_evaluated"]) == row["N_evaluated"], "Full count changed")
            for name in METRIC_NAMES:
                require(math.isclose(previous.loc[row["threshold_pct"], name], row[name], rel_tol=0, abs_tol=1e-12),
                        "native Full result differs from completed experiment: " + name)
    membership = []
    exclusions = {}
    for alias in EXTERNAL:
        sidecar = read_json(ROOT / "Model/LP_PDBBind_ExternalFair_v1" / (alias + "_seed42/test_predictions.provenance.json"))
        exclusions[alias] = {row["lmdb_key"][:-8]: row["reason"] for row in sidecar["excluded_inputs"]}
    for pid in sorted(labels):
        row = dict(pdb_id=pid, y_true=truth[pid], common_available=pid in common,
                   **{"le_%d" % t: labels[pid]["le_%d" % t] for t in THRESHOLDS})
        for model in MODELS:
            available = pid in frames[model].index
            row[model + "_available"] = available
            row[model + "_missing_reason"] = "" if available else (
                labels[pid]["prediction_exclusion_reason"] if not labels[pid]["prediction_available"]
                else exclusions[model][pid])
        membership.append(row)
    joined = []
    for model, frame in frames.items():
        for pid in sorted(frame.index):
            joined.append(dict(model=model, pdb_id=pid, y_true=truth[pid], prediction=float(frame.loc[pid, "prediction"]),
                               common_available=pid in common,
                               **{"le_%d" % t: labels[pid]["le_%d" % t] for t in THRESHOLDS}))
    DEST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".external_build_", dir=str(DEST)) as temporary:
        stage = Path(temporary)
        for name in ("test_similarity_labels.csv", "protocol.json", "label_complete.json"):
            shutil.copyfile(OUT / name, stage / name)
        joined_frame = pd.DataFrame(joined)
        joined_frame.to_csv(stage / "predictions_with_similarity.csv", index=False, float_format="%.17g")
        joined_frame.to_parquet(stage / "predictions_with_similarity.parquet", index=False)
        pd.DataFrame(membership).to_csv(stage / "cohort_membership.csv", index=False, float_format="%.17g")
        for cohort in ("common", "native"):
            pd.DataFrame([row for row in metric_rows if row["cohort"] == cohort]).to_csv(
                stage / (cohort + "_threshold_metrics.csv"), index=False, float_format="%.17g")
        write_report(stage / "RESULTS.md", metric_rows, counts, audit)
        write_json(stage / "source_audit.json", dict(
            scope="six_previously_sealed_external_models_plus_current_Full",
            sealed_external_report=file_identity(SEALED_REPORT), models=audit,
            similarity_labels=file_identity(OUT / "test_similarity_labels.csv"),
            label_completion=file_identity(OUT / "label_complete.json"),
            original_protocol=file_identity(OUT / "protocol.json"),
            full_reference_train=inputs["identities"]["train_manifest"], reference_train_count=11037,
            canonical_test=inputs["identities"]["test_manifest"], common_count=len(common_ids),
            common_key_sha256=COMMON_KEY_SHA256, subset_counts=counts,
            similarity_reference="same Full actual-train 11037 reference for every model; not model-specific train identities",
            metric_definitions=dict(CI="true diff >1e-8; prediction diff <=1e-8 exclusive half credit",
                                    Spearman="scipy.stats.spearmanr average tie ranks"),
            external_native_sanity="CI/RMSE/MAE/Pearson match sealed report within 1e-8; legacy Spearman excluded"))
        write_json(stage / "status.json", dict(status="passed", created_utc=datetime.now(timezone.utc).isoformat(),
                                               models=list(MODELS), thresholds_pct=list(THRESHOLDS),
                                               common_count=len(common_ids), metric_rows=len(metric_rows),
                                               undefined_metric_reasons=reasons, model_retrained=False,
                                               model_inference_run=False, similarities_recomputed=False))
        members = sorted(path.name for path in stage.iterdir())
        manifest = dict(format_version=1, scope="results_only_no_sequences_weights_code_or_shards",
                        files={name: dict(bytes=(stage / name).stat().st_size, sha256=sha256(stage / name)) for name in members})
        write_json(stage / "MANIFEST.json", manifest)
        members.append("MANIFEST.json")
        with zipfile.ZipFile(stage / ZIP_NAME, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name in sorted(members):
                archive.write(stage / name, arcname=name)
        with zipfile.ZipFile(stage / ZIP_NAME) as archive:
            require(archive.testzip() is None and sorted(archive.namelist()) == sorted(members), "external ZIP integrity differs")
            for name, identity in manifest["files"].items():
                require(hashlib.sha256(archive.read(name)).hexdigest() == identity["sha256"], "external ZIP hash differs: " + name)
        archive_identity = dict(bytes=(stage / ZIP_NAME).stat().st_size, sha256=sha256(stage / ZIP_NAME))
        receipt = dict(status="passed", archive=ZIP_NAME, members=sorted(members), **archive_identity)
        write_json(stage / (ZIP_NAME + ".receipt.json"), receipt)
        (stage / (ZIP_NAME + ".sha256")).write_text(archive_identity["sha256"] + "  " + ZIP_NAME + "\n", encoding="utf-8")
        transfer = DEST / "transfer"
        transfer.mkdir(exist_ok=True)
        for name in members:
            if name != "status.json":
                os.replace(stage / name, DEST / name)
        for name in (ZIP_NAME, ZIP_NAME + ".receipt.json", ZIP_NAME + ".sha256"):
            os.replace(stage / name, transfer / name)
        os.replace(stage / "status.json", DEST / "status.json")
    return receipt


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, ensure_ascii=False, allow_nan=False), flush=True)
