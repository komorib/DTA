"""Append [45%,50%] to the five archived, disjoint LP-PDBBind intervals."""
import math
import shutil

from build_external_results import MODELS, NAMES, METRIC_NAMES, digest_keys, format_table
from build_interval_results import INTERVALS, package, write_csv
from build_results import boolean, metrics, read_json, read_rows, require, sha256, write_json
from check_results import independent_metrics
from resolve_interval_boundary import OUT as OLD, MANIFEST_SHA, verified
from resolve_upper_50 import DEST

OLD_SHA = "81503ffc31b17f5afdd016e24b037723cb9fe90d4f2d6d1a22cfd85874e54fbf"
UPPER_SHA = "cbfa4f6fcc2d7d1d13150d6172b15603db8c3adf1367e2e03ae8bbe45a8562ff"
BINS = INTERVALS[:-1] + ("[40%,45%)", "[45%,50%]")
ZIP_NAME = "LP_PDBBind_disjoint_intervals_to_50_RESULTS_ONLY_20261215.zip"


def read_upper(labels):
    path = DEST / "boundary_50.csv"
    require(sha256(path) == UPPER_SHA, "50% boundary check has changed")
    rows = read_rows(path)[1]
    checked = {r["sequence_sha256"]: r for r in rows}
    require(len(rows) == len(checked), "duplicate resolved query")
    pending, selected, excluded, at_50 = set(), {}, set(), set()
    for pid, r in labels.items():
        if boolean(r["le_45"], "le_45"):
            require(float(r["identity_upper_bound"]) < .45, "45% equality requires reassigning an old row")
            continue
        m, n = int(r["witness_matches"]), int(r["witness_alignment_length"])
        require(100*m > 45*n, "missing strict lower bound")
        if 2*m > n:
            excluded.add(pid)
            continue
        key = r["sequence_sha256"]
        pending.add(key)
        found = checked[key]
        a, b = int(found["witness_matches"]), int(found["witness_alignment_length"])
        require(a*n >= m*b and b > 0 and boolean(found["le_50"], "le_50") == (2*a <= b),
                "inconsistent 50% witness")
        if 2*a > b:
            require(not found["max_identity_exact"], "early stop reported as exact")
            excluded.add(pid)
            continue
        require(float(found["max_identity_exact"]) == a/b, "maximum differs from saved alignment")
        selected[pid] = found["max_identity_exact"]
        if 2*a == b:
            at_50.add(pid)
    require(pending == set(checked), "unresolved query coverage differs")
    return selected, excluded, at_50


def report(coverage, tables, audit):
    lookup = {(r["interval"], r["model"]): r for r in tables["common"]}
    last = {m: lookup[BINS[-1], m] for m in MODELS}
    top_ci = max(MODELS, key=lambda m: last[m]["CI"])
    top_rmse = min(MODELS, key=lambda m: last[m]["RMSE"])
    lines = ["# LP-PDBBind 蛋白相似度互斥区间评估（至 50%）", "",
             "新增区间 [45%%,50%%] 共 %d 条测试记录，Full 有 %d 条预测，七模型共同覆盖 %d 条。"
             % tuple(coverage[-1][field] for field in ("N_raw", "N_full", "N_common")),
             "共同样本中，%s 的 CI 最高（%.4f），%s 的 RMSE 最低（%.4f）。"
             % (NAMES[top_ci], last[top_ci]["CI"], NAMES[top_rmse], last[top_rmse]["RMSE"]), "",
             "## 45%–50% 共同样本", "",
             format_table(["模型"] + list(METRIC_NAMES),
                          [[NAMES[m]] + ["%.6f" % last[m][k] for k in METRIC_NAMES] for m in MODELS]), "",
             "## 各区间样本量", "",
             format_table(["相似度", "原始测试集", "Full 可评估", "七模型共同样本"],
                          [[r[k] for k in ("interval", "N_raw", "N_full", "N_common")] for r in coverage]), "",
             "六组共 %d 个共同样本，每个 PDB 只出现一次。没有样本恰好等于 45%%，"
             "原 40%%–45%% 组改写为 [40%%,45%%) 后，样本和指标不变。"
             "恰好等于 50%% 的 %d 条原始记录计入最后一组。"
             % (audit["common_count"], len(audit["at_50_pdb_ids"])), ""]
    for field in METRIC_NAMES:
        lines.extend(["## 共同样本上的 " + field, "",
                      format_table(["模型"] + list(BINS),
                                   [[NAMES[m]] + ["%.6f" % lookup[b, m][field] for b in BINS] for m in MODELS]), ""])
    lines.extend(["## 统计方法", "",
                  "七个模型共用 Full 历史实际训练集 11,037 条记录作为相似度参考。外部模型自身训练池有差异。"
                  "取测试蛋白相对训练集的最大全局序列一致性，沿用 Needleman–Wunsch、BLOSUM62、"
                  "gap open −10 和 gap extend −0.5，按首条最优路径的匹配数除以含 gap 的对齐长度。", "",
                  "原始测试集 4,860 条中，有 %d 条相对该参考集的最大一致性超过 50%%，未计入六组。"
                  "本次复用原始预测。CI 忽略真值差不超过 1e−8 的样本对，预测差不超过 1e−8 计半分。"
                  "Spearman 对并列值取平均秩。" % audit["excluded_above_50_raw"], "",
                  "共同样本表为 common_interval_metrics.csv。native_interval_metrics.csv 按各模型可用预测统计。"
                  "interval_predictions.csv 每行一个复合物，空白预测表示缺失。"
                  "max_identity_exact 留空表示仅确定了区间。"])
    (DEST / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    require(sha256(OLD / "MANIFEST.json") == OLD_SHA, "prior interval manifest differs")
    for name, expected in read_json(OLD / "MANIFEST.json").items():
        require(sha256(OLD / name) == expected, "prior result differs: " + name)
    labels = {r["pdb_id"]: r for r in read_rows(verified("test_similarity_labels.csv"))[1]}
    membership = {r["pdb_id"]: r for r in read_rows(verified("cohort_membership.csv"))[1]}
    require(len(labels) == 4860 and set(labels) == set(membership), "raw test keys differ")
    selected, excluded, at_50 = read_upper(labels)
    joined = read_rows(OLD / "interval_predictions.csv")[1]
    previous = {r["pdb_id"] for r in joined}
    require(previous == {pid for pid, r in labels.items() if boolean(r["le_45"], "le_45")},
            "prior interval membership differs")
    for row in joined:
        if row["interval"] == INTERVALS[-1]:
            row["interval"] = BINS[-2]
        label = labels[row["pdb_id"]]
        row.update(sequence_sha256=label["sequence_sha256"], max_identity_exact=label["max_identity_exact"])
    new = {}
    for pid, exact in sorted(selected.items()):
        m = membership[pid]
        new[pid] = dict(pdb_id=pid, interval=BINS[-1], exact_edge_pct=50 if pid in at_50 else "",
                        common_available=m["common_available"], y_true=m["y_true"],
                        **{model: "" for model in MODELS}, sequence_sha256=labels[pid]["sequence_sha256"],
                        max_identity_exact=exact)
    for row in read_rows(verified("predictions_with_similarity.csv"))[1]:
        pid, model = row["pdb_id"], row["model"]
        if pid not in new:
            continue
        require(not new[pid][model] and float(new[pid]["y_true"]) == float(row["y_true"]),
                "duplicate prediction or inconsistent label")
        new[pid][model] = row["prediction"]
    joined.extend(new.values())
    require(len(joined) == len({r["pdb_id"] for r in joined}) == len(labels)-len(excluded)
            and {r["pdb_id"] for r in joined} == set(labels)-excluded, "interval overlap or missing PDB")
    for row in joined:
        m = membership[row["pdb_id"]]
        require(all(bool(row[model]) == boolean(m[model + "_available"], model) for model in MODELS)
                and all(row[model] for model in MODELS) == boolean(row["common_available"], "common"),
                "wrong prediction coverage")
    coverage, tables = [], {"common": [], "native": []}
    for interval in BINS:
        group = [r for r in joined if r["interval"] == interval]
        common = [r for r in group if boolean(r["common_available"], "common")]
        coverage.append(dict(interval=interval, N_raw=len(group), N_full=sum(bool(r["full"]) for r in group),
                             N_common=len(common)))
        for model in MODELS:
            for cohort, records in (("common", common), ("native", [r for r in group if r[model]])):
                truth = [float(r["y_true"]) for r in records]
                pred = [float(r[model]) for r in records]
                values, reasons = metrics(truth, pred)
                other = independent_metrics(truth, pred)
                require(not reasons and all(math.isclose(values[k], other[k], abs_tol=1e-12, rel_tol=0)
                                            for k in METRIC_NAMES), "metric replay differs")
                tables[cohort].append(dict(cohort=cohort, interval=interval, model=model, model_name=NAMES[model],
                                           N=len(records), **values,
                                           cohort_key_sha256=digest_keys(r["pdb_id"] for r in records)))
    for cohort, rows in tables.items():
        filename = cohort + "_interval_metrics.csv"
        prior = read_rows(OLD / filename)[1]
        require(len(prior) == 35 and len(rows) == 42, "incomplete table")
        for before, after in zip(prior, rows):
            require(before["model"] == after["model"] and before["cohort_key_sha256"] == after["cohort_key_sha256"]
                    and int(before["N"]) == after["N"] and all(float(before[k]) == after[k] for k in METRIC_NAMES),
                    "previous five groups changed")
        write_csv(filename, rows, DEST)
    audit = dict(status="passed", interval_order=list(BINS), coverage=coverage,
                 common_count=sum(r["N_common"] for r in coverage), raw_count=len(joined),
                 excluded_above_50_raw=len(excluded), at_50_pdb_ids=sorted(at_50), at_45_count=0,
                 overlap_pdb_count=0, previous_five_groups_identical=True, independently_checked_metrics=420,
                 boundary_50_sha256=UPPER_SHA, previous_interval_manifest_sha256=OLD_SHA,
                 source_manifest_sha256=MANIFEST_SHA, model_retrained=False, model_inference_run=False)
    write_csv("interval_counts.csv", coverage, DEST)
    write_csv("interval_predictions.csv", joined, DEST)
    write_json(DEST / "validation.json", audit)
    report(coverage, tables, audit)
    shutil.copyfile(OLD / "boundary_30.csv", DEST / "boundary_30.csv")
    archive = package(DEST, ["RESULTS.md", "interval_counts.csv", "common_interval_metrics.csv",
                             "native_interval_metrics.csv", "interval_predictions.csv", "validation.json",
                             "boundary_30.csv", "boundary_50.csv"], ZIP_NAME)
    print(coverage[-1], "shared total", audit["common_count"], "ZIP bytes", archive.stat().st_size, sha256(archive))


if __name__ == "__main__":
    main()
