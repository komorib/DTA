#!/usr/bin/env python3
"""Reproduce the LP-PDBBind target-level case study from frozen predictions.

Targets are grouped by exact normalized full-chain sequence because the local
LP-PDBBind index contains sequences but no UniProt accession field. No model is
trained or rerun by this analysis.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results"
PREDICTIONS = {
    "Full early fusion": ROOT / ".codex_runtime/early-kv-full-model-test-gpu7-20261117/test_predictions.npz",
    "3DProtDTA": ROOT / "Model/LP_PDBBind_ExternalFair_v1/3dprot_seed42/test_predictions.npz",
    "GraphDTA": ROOT / "Model/LP_PDBBind_ExternalFair_v1/graphdta_seed42/test_predictions.npz",
    "DeepDTAGen": ROOT / "Model/LP_PDBBind_ExternalFair_v1/deepdtagen_seed42/test_predictions.npz",
    "TankBind": ROOT / "Model/LP_PDBBind_ExternalFair_v1/tankbind_seed42/test_predictions.npz",
    "CASTER-DTA": ROOT / "Model/LP_PDBBind_ExternalFair_v1/caster_seed42/test_predictions.npz",
    "AttentionMGT-DTA": ROOT / "Model/LP_PDBBind_ExternalFair_v1/attentionmgt_seed42/test_predictions.npz",
}
EXTERNAL_MODELS = tuple(name for name in PREDICTIONS if name != "Full early fusion")
BOOTSTRAP_REPETITIONS = 1000
BOOTSTRAP_SEED = 20261204
MIN_TARGET_N = 15
MIN_AFFINITY_SPAN = 2.0


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def c_index(y_true, y_pred, tolerance=1e-8):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    comparable = 0
    concordant = 0.0
    for index in range(len(y_true)):
        true_delta = y_true[index] - y_true[index + 1:]
        valid = np.abs(true_delta) > tolerance
        if not np.any(valid):
            continue
        pred_delta = y_pred[index] - y_pred[index + 1:]
        concordant += np.sum(true_delta[valid] * pred_delta[valid] > 0)
        concordant += 0.5 * np.sum(np.abs(pred_delta[valid]) <= tolerance)
        comparable += int(np.sum(valid))
    return float(concordant / comparable) if comparable else float("nan")


def bootstrap_spearman(y_true, y_pred, rng):
    values = []
    n = len(y_true)
    for _ in range(BOOTSTRAP_REPETITIONS):
        indices = rng.integers(0, n, size=n)
        rho = spearmanr(y_true[indices], y_pred[indices]).statistic
        if np.isfinite(rho):
            values.append(float(rho))
    require(values, "all bootstrap Spearman resamples were undefined")
    lower, upper = np.quantile(values, [0.025, 0.975])
    return float(lower), float(upper), len(values)


def normalize_sequence(value):
    return re.sub(r"[^A-Z:]", "", str(value or "").upper())


def load_predictions(paths, manifest_labels):
    arrays = {}
    key_sets = []
    archive_metadata = {}
    for model, path in paths.items():
        require(path.is_file(), "prediction archive is missing: %s" % path)
        with np.load(path, allow_pickle=False) as archive:
            require("keys" in archive.files and "predictions" in archive.files,
                    "prediction archive must contain keys and predictions: %s" % path)
            keys = archive["keys"].astype(str).tolist()
            predictions = np.asarray(archive["predictions"], dtype=np.float64)
            require(len(keys) == len(set(keys)), "duplicate prediction keys: %s" % model)
            require(predictions.shape == (len(keys),) and np.isfinite(predictions).all(),
                    "invalid prediction values: %s" % model)
            if "labels" in archive.files:
                labels = np.asarray(archive["labels"], dtype=np.float64)
                require(labels.shape == (len(keys),), "invalid label vector: %s" % model)
                for key, label in zip(keys, labels):
                    require(key in manifest_labels and math.isclose(
                        label, manifest_labels[key], rel_tol=0.0, abs_tol=1e-8),
                            "archived test label differs from official manifest: %s" % key)
            require(set(keys).issubset(manifest_labels),
                    "prediction keys include non-test samples: %s" % model)
            arrays[model] = dict(zip(keys, predictions.tolist()))
            key_sets.append(set(keys))
        archive_metadata[model] = {"path": str(path), "sha256": sha256(path),
                                   "prediction_count": len(keys)}
    common = sorted(set.intersection(*key_sets))
    require(len(common) == 4291, "seven-model common key count changed: %d" % len(common))
    return arrays, common, archive_metadata


def macro_summary(targets, model_names):
    means = {model: float(np.mean([target["rho"][model] for target in targets]))
             for model in model_names}
    wins = {model: 0 for model in model_names}
    for target in targets:
        best = max(target["rho"].values())
        for model in model_names:
            if math.isclose(target["rho"][model], best, rel_tol=0.0, abs_tol=1e-12):
                wins[model] += 1
    return means, wins


def create_target_table(targets, model_names, output_dir):
    ordered = sorted(targets, key=lambda target: (target["representative_pdb"], target["target_id"]))
    columns = ["target_id", "representative_pdb", "sequence_length", "test_n",
               "affinity_min", "affinity_max", "affinity_span", "assay_counts",
               "Full early fusion Spearman", "Full early fusion Spearman 95% CI"]
    columns.extend(model + " Spearman" for model in model_names if model != "Full early fusion")
    rows = []
    for target in ordered:
        row = {
            "target_id": target["target_id"],
            "representative_pdb": target["representative_pdb"],
            "sequence_length": target["sequence_length"],
            "test_n": target["n"],
            "affinity_min": target["affinity_min"],
            "affinity_max": target["affinity_max"],
            "affinity_span": target["affinity_span"],
            "assay_counts": json.dumps(target["assay_counts"], sort_keys=True),
            "Full early fusion Spearman": target["rho"]["Full early fusion"],
            "Full early fusion Spearman 95% CI": "[%.4f, %.4f]" % tuple(target["full_model_rho_ci95"][:2]),
        }
        for model in model_names:
            if model != "Full early fusion":
                row[model + " Spearman"] = target["rho"][model]
        rows.append(row)
    with (output_dir / "target_ranking.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return ordered


def make_markdown_table(ordered, model_names, means, wins):
    header = ["Target group", "Rep. PDB", "n", "pAffinity span", "Assay types",
              "Full early fusion (rho; 95% CI)"]
    header.extend(model for model in model_names if model != "Full early fusion")
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    for target in sorted(ordered, key=lambda item: (-item["n"], item["representative_pdb"])):
        assay_text = ", ".join("%s %d" % (name, count)
                                for name, count in sorted(target["assay_counts"].items()))
        lo, hi = target["full_model_rho_ci95"][:2]
        row = [target["target_id"], target["representative_pdb"], str(target["n"]),
               "%.2f" % target["affinity_span"], assay_text,
               "%.3f [%.3f, %.3f]" % (target["rho"]["Full early fusion"], lo, hi)]
        row.extend("%.3f" % target["rho"][model]
                   for model in model_names if model != "Full early fusion")
        lines.append("| " + " | ".join(row) + " |")
    lines.extend(("", "| Macro mean rho | — | — | — | — | %.4f | %s |" % (
        means["Full early fusion"], " | ".join("%.4f" % means[model]
                                                 for model in model_names if model != "Full early fusion")),
        "| Target wins | — | — | — | — | %d/%d | %s |" % (
        wins["Full early fusion"], len(ordered), " | ".join("%d/%d" % (wins[model], len(ordered))
                                                               for model in model_names if model != "Full early fusion"))))
    return "\n".join(lines) + "\n"


def make_figure(group, predictions, baseline, output_path):
    y = group["y_true"].to_numpy(dtype=float)
    model_names = ("Full early fusion", baseline)
    palette = {"Full early fusion": "#2864a5", baseline: "#e07a28"}
    fig, ax = plt.subplots(figsize=(6.8, 5.8), constrained_layout=True)
    all_values = [y]
    annotation_lines = []
    for model in model_names:
        p = group[model].to_numpy(dtype=float)
        all_values.append(p)
        ax.scatter(y, p, s=27, alpha=0.62, edgecolors="none",
                   color=palette[model], label=model)
        rho = float(spearmanr(y, p).statistic)
        ci = group.attrs["rho_ci"][model]
        concordance = c_index(y, p)
        top10 = group.attrs["top10_overlap"][model]
        annotation_lines.append(
            "%s: rho %.3f (95%% CI %.3f–%.3f), C-index %.3f, top-10 overlap %d/10"
            % (model, rho, ci[0], ci[1], concordance, top10)
        )
    low = min(float(np.min(values)) for values in all_values)
    high = max(float(np.max(values)) for values in all_values)
    pad = max(0.25, 0.04 * (high - low))
    low -= pad
    high += pad
    ax.plot([low, high], [low, high], linestyle="--", linewidth=1.1,
            color="#666666", label="Perfect agreement")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("Experimental pAffinity (LP-PDBBind label)")
    ax.set_ylabel("Predicted pAffinity")
    ax.set_title("Largest qualifying sequence-defined target group: %s (n=%d)" %
                 (group.attrs["representative_pdb"].upper(), len(group)))
    ax.legend(loc="lower right", frameon=True)
    ax.text(0.02, 0.98, "\n".join(annotation_lines), transform=ax.transAxes,
            va="top", ha="left", fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.88,
                  "edgecolor": "#bbbbbb"})
    ax.grid(alpha=0.18, linewidth=0.6)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/test_manifest.json"
    index_path = ROOT / "data/LP_PDBBind.csv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(manifest.get("split") == "test" and manifest.get("split_method") == "lp_pdbbind_official",
            "expected the fixed LP-PDBBind official test manifest")
    manifest_labels = {str(row["lmdb_key"]): float(row["label"])
                       for row in manifest["samples"]}
    require(len(manifest_labels) == 4751, "official test manifest count changed")
    predictions, common, archive_metadata = load_predictions(PREDICTIONS, manifest_labels)

    frame = pd.read_csv(index_path, dtype={"Unnamed: 0": str})
    frame = frame[frame["new_split"].eq("test")].copy()
    frame["key"] = frame["Unnamed: 0"].str.lower() + "_protein"
    frame["target_sequence"] = frame["seq"].map(normalize_sequence)
    require(not frame["key"].duplicated().any(), "LP-PDBBind CSV has duplicate test PDB keys")
    frame = frame.set_index("key")
    require(set(common).issubset(frame.index), "a common prediction key lacks LP-PDBBind metadata")

    records = []
    for key in common:
        row = frame.loc[key]
        sequence = row["target_sequence"]
        require(sequence, "empty target sequence for %s" % key)
        assay = str(row["kd/ki"]).split("=", 1)[0].strip().upper()
        record = {"key": key, "pdb_id": key[:4], "target_sequence": sequence,
                  "y_true": manifest_labels[key], "assay": assay}
        record.update({model: predictions[model][key] for model in predictions})
        records.append(record)
    common_frame = pd.DataFrame.from_records(records)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    targets = []
    for sequence, group in common_frame.groupby("target_sequence", sort=True):
        y = group["y_true"].to_numpy(dtype=float)
        span = float(np.max(y) - np.min(y))
        if len(group) < MIN_TARGET_N or span < MIN_AFFINITY_SPAN:
            continue
        target_id = hashlib.sha256(sequence.encode("utf-8")).hexdigest()[:12]
        pdb_ids = sorted(group["pdb_id"].unique().tolist())
        rho = {model: float(spearmanr(y, group[model].to_numpy(dtype=float)).statistic)
               for model in predictions}
        ci = {model: c_index(y, group[model].to_numpy(dtype=float))
              for model in predictions}
        lower, upper, valid_bootstraps = bootstrap_spearman(
            y, group["Full early fusion"].to_numpy(dtype=float), rng,
        )
        assay_counts = group["assay"].value_counts().sort_index().to_dict()
        targets.append({
            "target_id": target_id,
            "target_sequence": sequence,
            "representative_pdb": pdb_ids[0],
            "pdb_ids": pdb_ids,
            "sequence_length": len(sequence.replace(":", "")),
            "n": int(len(group)),
            "affinity_min": float(np.min(y)),
            "affinity_max": float(np.max(y)),
            "affinity_span": span,
            "assay_counts": {str(k): int(v) for k, v in assay_counts.items()},
            "rho": rho,
            "c_index": ci,
            "full_model_rho_ci95": [lower, upper, valid_bootstraps],
        })
    require(targets, "no sequence-defined target passed the predeclared criteria")
    means, wins = macro_summary(targets, tuple(predictions))
    best_external = max(EXTERNAL_MODELS, key=lambda model: means[model])
    selected = sorted(targets, key=lambda item: (-item["n"], item["representative_pdb"], item["target_id"]))[0]
    selected_rows = common_frame[common_frame["target_sequence"].eq(
        selected["target_sequence"]
    )].copy()
    selected_rows = selected_rows.sort_values("pdb_id", kind="mergesort").reset_index(drop=True)
    selected_rows.attrs["representative_pdb"] = selected["representative_pdb"]
    baseline_ci = bootstrap_spearman(
        selected_rows["y_true"].to_numpy(dtype=float),
        selected_rows[best_external].to_numpy(dtype=float), rng,
    )
    selected_rows.attrs["rho_ci"] = {
        "Full early fusion": selected["full_model_rho_ci95"][:2],
        best_external: baseline_ci[:2],
    }
    selected_rows.attrs["top10_overlap"] = {}
    ordered_keys = selected_rows["key"].tolist()
    top_true = set(sorted(ordered_keys, key=lambda key: (-manifest_labels[key], key))[:10])
    for model in ("Full early fusion", best_external):
        model_values = dict(zip(selected_rows["key"], selected_rows[model]))
        top_pred = set(sorted(ordered_keys, key=lambda key: (-model_values[key], key))[:10])
        selected_rows.attrs["top10_overlap"][model] = len(top_true & top_pred)
    make_figure(selected_rows, predictions, best_external, output_dir / "figure_4a.png")
    ordered_targets = create_target_table(targets, tuple(predictions), output_dir)
    (output_dir / "table_2.md").write_text(
        "# Table 2. Within-group ligand ranking on LP-PDBBind test sequences\n\n"
        "Targets are grouped by exact normalized full-chain sequence. The common set is the "
        "intersection of the fixed early-fusion model and six external prediction archives.\n\n"
        + make_markdown_table(ordered_targets, tuple(predictions), means, wins),
        encoding="utf-8",
    )

    selected_group = common_frame[common_frame["target_sequence"].eq(
        selected["target_sequence"]
    )]
    selected_assays = selected_group["assay"].value_counts().sort_index().to_dict()
    summary = {
        "status": "target_level_case_study_from_fixed_predictions_complete",
        "analysis_type": "retrospective_descriptive_test_analysis",
        "training_or_optimizer_steps": 0,
        "selection_split": "LP-PDBBind official test, previously evaluated; no model/checkpoint/parameter selection performed here",
        "target_grouping": "exact normalized full-chain sequence from data/LP_PDBBind.csv; sequence ID is SHA-256 prefix",
        "target_grouping_note": "The local LP-PDBBind CSV/index has no UniProt accession field; accession-level merging is not claimed.",
        "common_count": len(common),
        "common_key_sha256": hashlib.sha256("\n".join(common).encode("utf-8")).hexdigest(),
        "common_set": "intersection of the fixed early-fusion model and six external prediction archives",
        "target_selection_criteria": {"minimum_common_test_complexes": MIN_TARGET_N,
                                      "minimum_affinity_span_log_units": MIN_AFFINITY_SPAN,
                                      "criteria_applied_before_target_metric_ranking": True},
        "qualifying_sequence_defined_targets": len(targets),
        "macro_mean_spearman_by_target": means,
        "target_win_count": wins,
        "best_external_by_macro_mean_spearman": best_external,
        "selected_largest_target": {
            "target_id": selected["target_id"],
            "representative_pdb": selected["representative_pdb"],
            "pdb_ids": selected["pdb_ids"],
            "test_n": selected["n"],
            "affinity_min": selected["affinity_min"],
            "affinity_max": selected["affinity_max"],
            "affinity_span": selected["affinity_span"],
            "assay_counts": {str(k): int(v) for k, v in selected_assays.items()},
            "spearman_by_model": selected["rho"],
            "c_index_by_model": selected["c_index"],
            "full_model_spearman_bootstrap_95_ci": selected["full_model_rho_ci95"][:2],
            "bootstrap_valid_resamples": selected["full_model_rho_ci95"][2],
            "macro_best_external_spearman_bootstrap_95_ci": baseline_ci[:2],
            "top_10_overlap": selected_rows.attrs["top10_overlap"],
        },
        "bootstrap": {"method": "complex-level percentile bootstrap within target",
                      "repetitions": BOOTSTRAP_REPETITIONS, "seed": BOOTSTRAP_SEED,
                      "reported_for": "Full early fusion Spearman correlation in every target"},
        "thresholds": {"minimum_n": MIN_TARGET_N, "minimum_affinity_span": MIN_AFFINITY_SPAN},
        "files": {
            "test_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
            "lp_pdbbind_csv": {"path": str(index_path), "sha256": sha256(index_path)},
            "prediction_archives": archive_metadata,
        },
        "outputs": {"target_table_csv": str(output_dir / "target_ranking.csv"),
                    "target_table_markdown": str(output_dir / "table_2.md"),
                    "largest_target_scatter": str(output_dir / "figure_4a.png")},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                               encoding="utf-8")
    print(json.dumps({"status": summary["status"], "common_count": len(common),
                      "qualifying_targets": len(targets), "macro_mean_spearman": means,
                      "target_wins": wins, "best_external": best_external,
                      "selected_target": summary["selected_largest_target"]},
                     indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.output_dir.expanduser().resolve())


if __name__ == "__main__":
    main()
