"""Compute disjoint LP interval metrics directly from the validated test predictions."""
import csv
import hashlib
import json
import math
import zipfile
from collections import Counter
from decimal import Decimal

from build_external_results import MODELS, NAMES, METRIC_NAMES, digest_keys, format_table
from build_results import boolean, metrics, read_rows, require, sha256, write_json
from check_results import independent_metrics
from resolve_interval_boundary import MANIFEST_SHA, OUT, SOURCE, verified

INTERVALS = ("<25%", "[25%,30%)", "[30%,35%)", "[35%,40%)", "[40%,45%]")
EDGES = (25, 30, 35, 40)
ZIP_NAME = "LP_PDBBind_disjoint_intervals_RESULTS_ONLY_20261215.zip"
BOUNDARY_SHA = "d3738256e44aa117b7aa23d26e6085bb6b63134a0fc9928f5d1bad121a65e605"


def write_csv(name, rows, out=OUT):
    with (out / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def assign(row, boundary):
    """Return the left-closed bin and any equality confirmed at an edge."""
    if not boolean(row["le_45"], "le_45"):
        return None, None
    lo, hi = Decimal(row["identity_lower_bound"]), Decimal(row["identity_upper_bound"])
    exact = row["max_identity_exact"]
    if exact:
        matches, length = int(row["witness_matches"]), int(row["witness_alignment_length"])
        require(length > 0 and math.isclose(matches / length, float(exact), abs_tol=1e-15, rel_tol=0),
                "exact maximum does not match its witness")
        index = sum(100 * matches >= t * length for t in EDGES)
        equality = next((t for t in EDGES if 100 * matches == t * length), None)
        return INTERVALS[index], equality
    for index, edge in enumerate(EDGES):
        t = Decimal(edge) / 100
        if hi < t:
            return INTERVALS[index], None
        if lo >= t:
            continue
        require(edge == 30 and hi == t, "unexpected unresolved boundary")
        if boundary[row["sequence_sha256"]]:
            return INTERVALS[index + 1], edge
        return INTERVALS[index], None
    return INTERVALS[-1], None


def draw_report(rows, coverage):
    lookup = {(r["model"], r["interval"]): r for r in rows if r["cohort"] == "common"}
    header = ["模型"] + [r["interval"] + " (N=%d)" % r["N_common"] for r in coverage]
    ci_rises = sum(lookup[m, INTERVALS[1]]["CI"] > lookup[m, INTERVALS[0]]["CI"] for m in MODELS)
    rmse_min = sum(lookup[m, INTERVALS[2]]["RMSE"] == min(lookup[m, b]["RMSE"] for b in INTERVALS)
                   for m in MODELS)
    full = [lookup["full", b] for b in INTERVALS]
    lines = ["# LP-PDBBind 蛋白相似度互斥区间评估", "",
             "在七个模型中，有 %d 个模型在 [25%%,30%%) 组的 CI 高于 <25%% 组，"
             "有 %d 个模型在 [30%%,35%%) 组的 RMSE 最低。"
             "Full 的 CI 在 [25%%,30%%) 组最高（%.4f），在 [30%%,35%%) 组回落到 %.4f，"
             "而 RMSE 从 %.4f 降到 %.4f。排序与绝对误差随区间变化的方向并不总是一致。"
             % (ci_rises, rmse_min, full[1]["CI"], full[2]["CI"], full[1]["RMSE"], full[2]["RMSE"]), "",
             "七个模型在每个区间使用同一批复合物。1,485 条共同样本各进入一组。"
             "相似度取测试蛋白相对 Full 实际训练集 11,037 条记录的最大全局序列一致性。"
             "所有模型共用这一参考集，各外部模型实际训练样本有差异。", "",
             "低于 25% 的样本合并为一组。25%、30%、35%、40% 的边界值进入以该值为下限的组，"
             "最后一组包含 45%。先分组，再用组内逐条真实值和冻结预测计算指标。", "",
             "## 样本覆盖", "",
             format_table(["区间", "原始测试集", "Full 可评估", "七模型共同样本"],
                          [[x["interval"], x["N_raw"], x["N_full"], x["N_common"]] for x in coverage]), ""]
    for field in METRIC_NAMES:
        lines.extend(["## 共同样本上的 " + field, "",
                      format_table(header, [[NAMES[m]] + ["%.6f" % lookup[m, b][field] for b in INTERVALS]
                                            for m in MODELS]), ""])
    lines.extend(["## 计算口径与复核", "",
                  "全局 Needleman–Wunsch 比对沿用 BLOSUM62、gap open −10、gap extend −0.5，"
                  "按首条最优路径的相同残基数除以含 gap 的对齐长度。测试序列在前，训练序列在后。"
                  "旧标签中有 250 个复合物的相似度上界为 30%，对应 151 条不同序列。"
                  "对它们单独核对等号后，均确认严格低于 30%。原始标签中已精确确定的 30% 样本另行归入 [30%,35%)。", "",
                  "CI 忽略真值差不超过 1e−8 的样本对，预测差不超过 1e−8 的可比较对计半分。"
                  "Spearman 对并列值取平均秩。各区间的样本组成不同，结果描述区间之间的差异。", "",
                  "common_interval_metrics.csv 为共同样本主表，native_interval_metrics.csv 按各模型的全部可用预测统计。"
                  "interval_predictions.csv 每行对应一个复合物，空白表示该模型无预测。"
                  "校验记录见 validation.json。"])
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    require(sha256(OUT / "boundary_30.csv") == BOUNDARY_SHA, "resolve the 30% boundary first")
    checks = read_rows(OUT / "boundary_30.csv")[1]
    boundary = {r["sequence_sha256"]: boolean(r["equals_30"], "equals_30") for r in checks}
    labels = read_rows(verified("test_similarity_labels.csv"))[1]
    membership = {r["pdb_id"]: r for r in read_rows(verified("cohort_membership.csv"))[1]}
    predictions = {model: {} for model in MODELS}
    for row in read_rows(verified("predictions_with_similarity.csv"))[1]:
        pid, model = row["pdb_id"], row["model"]
        require(pid not in predictions[model] and float(row["y_true"]) == float(membership[pid]["y_true"]),
                "duplicate prediction or mismatched label")
        predictions[model][pid] = float(row["prediction"])
    shared = set.intersection(*(set(p) for p in predictions.values()))
    require(len(shared) == 4291 and len(labels) == len(membership) == 4860, "unexpected input coverage")
    unresolved = {r["sequence_sha256"] for r in labels if not r["max_identity_exact"]
                  and Decimal(r["identity_upper_bound"]) == Decimal(".30")}
    require(set(boundary) == unresolved and len(boundary) == len(checks), "incomplete boundary check")
    bins = {b: set() for b in INTERVALS}
    edges = Counter()
    joined = []
    for row in labels:
        pid = row["pdb_id"]
        b, edge = assign(row, boundary)
        if b is None:
            continue
        m = membership[pid]
        require((pid in shared) == boolean(m["common_available"], "common_available"), "shared key differs")
        for model in MODELS:
            require((pid in predictions[model]) == boolean(m[model + "_available"], "available"),
                    "model coverage differs")
        bins[b].add(pid)
        if edge:
            edges[edge] += 1
        joined.append(dict(pdb_id=pid, interval=b, exact_edge_pct=edge, common_available=pid in shared,
                           y_true=float(m["y_true"]), **{model: predictions[model].get(pid) for model in MODELS}))
    all_keys = set.union(*bins.values())
    require(len(joined) == len(all_keys) == sum(map(len, bins.values())) == 1783, "overlap or missing PDB")
    require(all_keys == {pid for pid, m in membership.items() if boolean(m["le_45"], "le_45")},
            "interval union differs from the previously evaluated <=45% cohort")
    require(len(all_keys & shared) == 1485 and len(all_keys & set(predictions["full"])) == 1737,
            "unexpected shared or Full coverage")
    prior = read_rows(verified("native_threshold_metrics.csv"))[1]
    for row in prior:
        if int(row["threshold_pct"]) == 45:
            ids = all_keys.intersection(predictions[row["model"]])
            require(digest_keys(ids) == row["cohort_key_sha256"], "native union differs from <=45%")
    coverage, rows = [], []
    for b, ids in bins.items():
        coverage.append(dict(interval=b, N_raw=len(ids), N_full=len(ids.intersection(predictions["full"])),
                             N_common=len(ids & shared)))
        for model in MODELS:
            for cohort, group in (("common", ids & shared), ("native", ids.intersection(predictions[model]))):
                ordered = sorted(group)
                truth = [float(membership[k]["y_true"]) for k in ordered]
                pred = [predictions[model][k] for k in ordered]
                values, reasons = metrics(truth, pred)
                independent = independent_metrics(truth, pred)
                require(not reasons and all(math.isclose(values[k], independent[k], abs_tol=1e-12, rel_tol=0)
                                            for k in METRIC_NAMES), "metric replay differs")
                rows.append(dict(cohort=cohort, interval=b, model=model, model_name=NAMES[model],
                                 N=len(group), **values, cohort_key_sha256=digest_keys(group)))
    write_csv("interval_predictions.csv", sorted(joined, key=lambda r: (INTERVALS.index(r["interval"]), r["pdb_id"])))
    for cohort in ("common", "native"):
        write_csv(cohort + "_interval_metrics.csv", [r for r in rows if r["cohort"] == cohort])
    write_csv("interval_counts.csv", coverage)
    draw_report(rows, coverage)
    write_json(OUT / "validation.json", dict(
        status="passed", interval_order=list(INTERVALS), training_reference="Full actual train (11037)",
        source_manifest_sha256=MANIFEST_SHA, source_directory=str(SOURCE.relative_to(OUT.parents[1])),
        overlap_pdb_count=0, union_equals_archived_le45=True, coverage=coverage, exact_edge_counts_raw=dict(edges),
        strict_30_checks=len(boundary), additional_equal_30=sum(boundary.values()),
        official_pairs_checked=sum(int(r["official_pairs_checked"]) for r in checks),
        independently_checked_metrics=len(rows)*len(METRIC_NAMES), model_inference_run=False, model_retrained=False))
    members = ["RESULTS.md", "interval_counts.csv", "common_interval_metrics.csv", "native_interval_metrics.csv",
               "interval_predictions.csv", "validation.json", "boundary_30.csv"]
    archive = package(OUT, members, ZIP_NAME)
    print(json.dumps(dict(coverage=coverage, checked=len(rows)*5, bytes=archive.stat().st_size, sha256=sha256(archive))))


def package(out, members, zip_name):
    hashes = {name: sha256(out / name) for name in members}
    write_json(out / "MANIFEST.json", hashes)
    hashes["MANIFEST.json"] = sha256(out / "MANIFEST.json")
    transfer = out / "transfer"
    transfer.mkdir(exist_ok=True)
    archive = transfer / zip_name
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in hashes:
            z.write(out / name, arcname=name)
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None and sorted(z.namelist()) == sorted(hashes), "ZIP members differ")
        for name, expected in hashes.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == expected, "ZIP payload differs")
    (transfer / (zip_name + ".sha256")).write_text(sha256(archive) + "  " + zip_name + "\n", encoding="ascii")
    return archive


if __name__ == "__main__":
    main()
