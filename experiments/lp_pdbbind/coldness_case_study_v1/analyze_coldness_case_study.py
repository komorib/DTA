#!/usr/bin/env python3
"""Build the LP-PDBBind coldness case study from fixed official-test predictions.

This script performs no model inference or training. It checks all joins and
labels before calculating the prespecified target-level analysis.
"""

import argparse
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
from scipy.stats import mannwhitneyu, spearmanr


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_COLDNESS = ROOT / "test_complex_coldness (1).csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results"
PREDICTION_PATHS = {
    "Model": ROOT / ".codex_runtime/early-kv-full-model-test-gpu7-20261117/test_predictions.npz",
    "GraphDTA": ROOT / "Model/LP_PDBBind_ExternalFair_v1/graphdta_seed42/test_predictions.npz",
    "DeepDTAGen": ROOT / "Model/LP_PDBBind_ExternalFair_v1/deepdtagen_seed42/test_predictions.npz",
    "TANKBind": ROOT / "Model/LP_PDBBind_ExternalFair_v1/tankbind_seed42/test_predictions.npz",
    "3DProtDTA": ROOT / "Model/LP_PDBBind_ExternalFair_v1/3dprot_seed42/test_predictions.npz",
    "AttentionMGT": ROOT / "Model/LP_PDBBind_ExternalFair_v1/attentionmgt_seed42/test_predictions.npz",
    "CASTER": ROOT / "Model/LP_PDBBind_ExternalFair_v1/caster_seed42/test_predictions.npz",
}
EXPECTED_PREDICTION_SHA256 = {
    "Model": "66136961dca14d5a16b85d0096abd12861206bdfdf2c8e83b7aee98d5cc5ea46",
    "GraphDTA": "34a2a9a4a234010de1d633f7a0ce3c3c7dd8cc0c38a1f21b851c408f0c2ad7b6",
    "DeepDTAGen": "1faaf15fe1cb276c2f234220d6e71cc4f38f79424b7207ff24faa5431db7fafe",
    "TANKBind": "698b85b39b016ce741149a74716b1a89b630d117fbc46783ec6fc348880ca617",
    "3DProtDTA": "778a813f3e388fffa6e453e0b0b57b4ff282ee1d776ad8815cc08235664a298a",
    "AttentionMGT": "d0dbdbdd86fb87ecc0f4cff97048c69d7d584b170d13bbcbdf2a49b6d511f781",
    "CASTER": "c779a3e3a354471416b724fa7ca61092c561baa1ceb2a535bad0d65308d8ea71",
}
MODEL_NAMES = tuple(PREDICTION_PATHS)
MAIN_MODEL = "Model"
FIXED_BASELINE = "TANKBind"
EXPECTED_TEST_COUNT = 4860
EXPECTED_COMMON_COUNT = 4291
EXPECTED_COMMON_KEY_SHA256 = "c4a475c98d08b6c347c8fc0c4298c7d2c4197e7400bc47733b7c98087df0517f"
BOOTSTRAP_REPETITIONS = 1000
BOOTSTRAP_SEED = 20261204
MIN_TARGET_N = 10
MIN_AFFINITY_SPAN = 2.0
COLD_IDENTITY_MAX = 0.40
WARM_IDENTITY_MIN = 0.90


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_pdb_id(value):
    token = str(value).strip().lower()
    if token.endswith("_protein"):
        token = token[:-8]
    require(re.fullmatch(r"[a-z0-9]{4}", token) is not None,
            "prediction/test key is not a four-character PDB ID: %r" % value)
    return token


def c_index(y_true, y_pred, tolerance=1e-8):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    comparable = 0
    concordant = 0.0
    for i in range(len(y_true)):
        true_delta = y_true[i] - y_true[i + 1:]
        valid = np.abs(true_delta) > tolerance
        if not np.any(valid):
            continue
        pred_delta = y_pred[i] - y_pred[i + 1:]
        concordant += np.sum(true_delta[valid] * pred_delta[valid] > 0)
        concordant += 0.5 * np.sum(np.abs(pred_delta[valid]) <= tolerance)
        comparable += int(np.sum(valid))
    return float(concordant / comparable) if comparable else float("nan")


def spearman_value(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2 or np.all(y_true == y_true[0]) or np.all(y_pred == y_pred[0]):
        return float("nan")
    result = spearmanr(y_true, y_pred)
    return float(result.statistic) if np.isfinite(result.statistic) else float("nan")


def bootstrap_spearman_ci(y_true, y_pred, rng):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    values = []
    n = len(y_true)
    for _ in range(BOOTSTRAP_REPETITIONS):
        indices = rng.integers(0, n, size=n)
        value = spearman_value(y_true[indices], y_pred[indices])
        if np.isfinite(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan"), 0
    lower, upper = np.quantile(values, [0.025, 0.975])
    return float(lower), float(upper), len(values)


def load_official_index(index_path):
    frame = pd.read_csv(index_path, dtype={"Unnamed: 0": str})
    required = {"Unnamed: 0", "new_split", "seq", "value", "kd/ki", "resolution"}
    require(required.issubset(frame.columns), "official LP-PDBBind index is missing columns")
    frame = frame[frame["new_split"].eq("test")].copy()
    frame["pdb_id"] = frame["Unnamed: 0"].map(normalize_pdb_id)
    require(not frame["pdb_id"].duplicated().any(), "official test index has duplicate PDB IDs")
    frame["sequence"] = frame["seq"].fillna("").astype(str)
    require(frame["sequence"].ne("").all(), "official test index contains an empty sequence")
    frame["y_true_official"] = pd.to_numeric(frame["value"], errors="raise")
    return frame.set_index("pdb_id", drop=False)


def load_coldness(path):
    frame = pd.read_csv(path)
    required = {
        "pdb_id", "target_group_id", "n_in_group", "pkd_span",
        "max_train_identity", "max_train_tanimoto", "y_true", "affinity_record",
        "header", "CL1", "CL2", "CL3", "covalent", "resolution",
    }
    require(required.issubset(frame.columns), "coldness CSV is missing required columns")
    frame["pdb_id"] = frame["pdb_id"].map(normalize_pdb_id)
    require(not frame["pdb_id"].duplicated().any(), "coldness CSV has duplicate PDB IDs")
    frame["target_group_id"] = frame["target_group_id"].astype(str)
    for col in ("n_in_group", "pkd_span", "max_train_identity", "y_true"):
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    frame["max_train_tanimoto"] = pd.to_numeric(frame["max_train_tanimoto"], errors="coerce")
    return frame.set_index("pdb_id", drop=False)


def load_prediction_archives(paths, official):
    prediction_maps = {}
    key_sets = []
    metadata = {}
    for model, path in paths.items():
        path = Path(path)
        require(path.is_file(), "prediction archive is missing: %s" % path)
        with np.load(str(path), allow_pickle=False) as archive:
            require({"keys", "predictions"}.issubset(archive.files),
                    "prediction archive needs keys and predictions: %s" % path)
            raw_keys = archive["keys"].astype(str).tolist()
            keys = [normalize_pdb_id(key) for key in raw_keys]
            predictions = np.asarray(archive["predictions"], dtype=np.float64)
            require(predictions.shape == (len(keys),) and np.isfinite(predictions).all(),
                    "invalid prediction array for %s" % model)
            require(len(keys) == len(set(keys)), "duplicate normalized keys for %s" % model)
            require(set(keys).issubset(set(official.index)),
                    "prediction archive contains keys outside official test: %s" % model)
            if "labels" in archive.files:
                labels = np.asarray(archive["labels"], dtype=np.float64)
                require(labels.shape == (len(keys),), "invalid label vector for %s" % model)
                for pdb_id, label in zip(keys, labels):
                    expected = float(official.loc[pdb_id, "y_true_official"])
                    require(math.isclose(float(label), expected, rel_tol=0.0, abs_tol=1e-8),
                            "archived label disagrees with official index: %s %s" % (model, pdb_id))
            prediction_maps[model] = dict(zip(keys, predictions.tolist()))
            key_sets.append(set(keys))

        archive_hash = sha256_file(path)
        require(archive_hash == EXPECTED_PREDICTION_SHA256[model],
                "prediction archive differs from the fixed case-study run: %s" % model)
        provenance_path = path.with_name("test_predictions.provenance.json")
        checkpoint = None
        if model == MAIN_MODEL:
            # The final early-KV test summary fixes this archive to the checkpoint below.
            checkpoint = {
                "path": str(ROOT / ".codex_runtime/molformer-early-kv-gpu7-20261112_222241-63318/aligned_msa/best.pt"),
                "sha256": "f5ecc499732ad62503b73b64d1488b1aa19032c052208d33ee6db4c2dee437ad",
            }
            require(archive_hash == "66136961dca14d5a16b85d0096abd12861206bdfdf2c8e83b7aee98d5cc5ea46",
                    "full-model prediction archive changed from the fixed test evaluation")
        elif provenance_path.is_file():
            prov = json.loads(provenance_path.read_text(encoding="utf-8"))
            checkpoint = {
                "path": prov.get("checkpoint_path"),
                "sha256": prov.get("checkpoint_sha256"),
            }
        if checkpoint is not None:
            checkpoint_path = Path(checkpoint["path"])
            require(checkpoint_path.is_file(), "checkpoint file is missing for %s: %s" %
                    (model, checkpoint_path))
            actual_checkpoint_sha256 = sha256_file(checkpoint_path)
            require(actual_checkpoint_sha256 == checkpoint["sha256"],
                    "checkpoint checksum differs from prediction provenance: %s" % model)
        metadata[model] = {
            "prediction_archive": {"path": str(path), "sha256": archive_hash,
                                   "prediction_count": len(keys)},
            "prediction_scale": "original -log10 affinity scale; archive values are not z-scored",
            "checkpoint": checkpoint,
            "prediction_provenance": str(provenance_path) if provenance_path.is_file() else None,
        }

    common = sorted(set.intersection(*key_sets))
    require(len(common) == EXPECTED_COMMON_COUNT,
            "seven-model common-key count changed: %d" % len(common))
    common_hash = hashlib.sha256("\n".join(pdb_id + "_protein" for pdb_id in common).encode("utf-8")).hexdigest()
    require(common_hash == EXPECTED_COMMON_KEY_SHA256,
            "seven-model common key set differs from the sealed case-study set")
    return prediction_maps, common, common_hash, metadata


def check_target_groups(coldness, official):
    require(len(coldness) == EXPECTED_TEST_COUNT, "coldness input row count changed")
    require(set(coldness.index) == set(official.index),
            "coldness CSV and official test index do not have identical PDB ID sets")
    joined = coldness.join(official[["sequence", "y_true_official"]], how="inner", rsuffix="_idx")
    require(len(joined) == EXPECTED_TEST_COUNT, "coldness/index join changed row count")
    label_delta = np.abs(joined["y_true"].to_numpy(dtype=float) -
                         joined["y_true_official"].to_numpy(dtype=float))
    require(float(np.max(label_delta)) <= 1e-3, "coldness y_true differs from official index")

    group_to_seq = joined.groupby("target_group_id", sort=False)["sequence"].nunique()
    seq_to_group = joined.groupby("sequence", sort=False)["target_group_id"].nunique()
    require(int(group_to_seq.max()) == 1 and int(seq_to_group.max()) == 1,
            "target_group_id is not a one-to-one grouping of exact official seq strings")
    rows = []
    for group_id, group in joined.groupby("target_group_id", sort=True):
        y = group["y_true_official"].to_numpy(dtype=float)
        identities = group["max_train_identity"].to_numpy(dtype=float)
        require(np.max(identities) - np.min(identities) <= 1e-12,
                "max_train_identity varies within target group %s" % group_id)
        actual_span = float(np.max(y) - np.min(y))
        require(int(group["n_in_group"].iloc[0]) == len(group),
                "n_in_group disagrees for target group %s" % group_id)
        require(np.all(group["n_in_group"].to_numpy(dtype=int) == len(group)),
                "n_in_group is inconsistent within target group %s" % group_id)
        require(np.allclose(group["pkd_span"].to_numpy(dtype=float), actual_span,
                            rtol=0.0, atol=1e-8),
                "pkd_span disagrees with official labels for target group %s" % group_id)
        tanimoto = group["max_train_tanimoto"].dropna().to_numpy(dtype=float)
        # Choose the highest-resolution available test structure as the representative.
        resolutions = pd.to_numeric(group["resolution"], errors="coerce")
        valid_resolution = resolutions.notna()
        if valid_resolution.any():
            candidate_rows = group.loc[valid_resolution].reset_index(drop=True).copy()
            candidate_rows["_resolution"] = resolutions[valid_resolution]
            representative = candidate_rows.sort_values(["_resolution", "pdb_id"]).iloc[0]["pdb_id"]
        else:
            representative = sorted(group["pdb_id"].tolist())[0]
        sequence = str(group["sequence"].iloc[0])
        identity = float(identities[0])
        rows.append({
            "target_group_id": group_id,
            "target_sequence_sha256": sha256_text(sequence),
            "sequence_length": len(sequence),
            "representative_pdb": representative,
            "full_test_n": int(len(group)),
            "affinity_min": float(np.min(y)),
            "affinity_max": float(np.max(y)),
            "affinity_span": actual_span,
            "max_train_identity": identity,
            "coldness_class": "cold" if identity < COLD_IDENTITY_MAX else (
                "warm" if identity >= WARM_IDENTITY_MIN else "intermediate"),
            "median_max_tanimoto": float(np.median(tanimoto)) if len(tanimoto) else float("nan"),
            "max_tanimoto_nonmissing_n": int(len(tanimoto)),
            "assay_counts": json.dumps(group["affinity_record"].astype(str).str.split("=", n=1).str[0]
                                        .value_counts().sort_index().to_dict(), sort_keys=True),
            "pdb_ids": ";".join(sorted(group["pdb_id"].tolist())),
        })
    targets = pd.DataFrame.from_records(rows)
    targets["eligible"] = ((targets["full_test_n"] >= MIN_TARGET_N) &
                           (targets["affinity_span"] >= MIN_AFFINITY_SPAN))
    return joined, targets


def calculate_target_metrics(joined, target_table, predictions, common_ids):
    pred = pd.DataFrame({"pdb_id": common_ids})
    pred = pred.merge(joined.reset_index(drop=True), on="pdb_id", how="left", validate="one_to_one")
    require(pred["sequence"].notna().all(), "a common prediction lacks official sequence metadata")
    for model in MODEL_NAMES:
        pred["pred_" + model] = pred["pdb_id"].map(predictions[model])
        require(pred["pred_" + model].notna().all(), "a common prediction is missing for %s" % model)
    pred["target_group_id"] = pred["target_group_id"].astype(str)
    pred = pred.merge(target_table, on="target_group_id", how="left", validate="many_to_one",
                      suffixes=("", "_target"))
    pred["common_included"] = pred["eligible"].astype(bool)

    eligible_ids = set(target_table.loc[target_table["eligible"], "target_group_id"].astype(str))
    selected = pred[pred["target_group_id"].isin(eligible_ids)].copy()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    metric_rows = []
    for group_id, group in selected.groupby("target_group_id", sort=True):
        y = group["y_true_official"].to_numpy(dtype=float)
        metrics = {
            "target_group_id": group_id,
            "representative_pdb": str(group["representative_pdb"].iloc[0]),
            "target_sequence_sha256": str(group["target_sequence_sha256"].iloc[0]),
            "coldness_class": str(group["coldness_class"].iloc[0]),
            "common_n": int(len(group)),
            "common_affinity_span": float(np.max(y) - np.min(y)) if len(y) else float("nan"),
        }
        for model in MODEL_NAMES:
            y_pred = group["pred_" + model].to_numpy(dtype=float)
            metrics[model + "_spearman"] = spearman_value(y, y_pred) if len(group) >= 2 else float("nan")
            metrics[model + "_c_index"] = c_index(y, y_pred) if len(group) >= 2 else float("nan")
            if model == MAIN_MODEL:
                lower, upper, valid = bootstrap_spearman_ci(y, y_pred, rng) if len(group) >= 2 else (
                    float("nan"), float("nan"), 0)
                metrics[model + "_spearman_ci95_lower"] = lower
                metrics[model + "_spearman_ci95_upper"] = upper
                metrics[model + "_spearman_ci95_valid_bootstraps"] = valid
        metric_rows.append(metrics)
    metrics = pd.DataFrame.from_records(metric_rows)
    full_targets = target_table[target_table["eligible"]].copy()
    full_targets["target_group_id"] = full_targets["target_group_id"].astype(str)
    full_targets = full_targets.merge(metrics, on=["target_group_id", "representative_pdb",
                                                   "target_sequence_sha256", "coldness_class"],
                                      how="left", validate="one_to_one")
    return pred, selected, full_targets


def summarize_comparison(targets):
    result = {"fixed_baseline": FIXED_BASELINE, "groups": {}, "delta_rho_model_minus_baseline": {}}
    for group_name in ("cold", "intermediate", "warm"):
        subset = targets[targets["coldness_class"].eq(group_name)]
        group_info = {"eligible_target_count": int(len(subset)), "models": {}}
        for model in MODEL_NAMES:
            values = subset[model + "_spearman"].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            mean = float(np.mean(values)) if len(values) else float("nan")
            se = float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else float("nan")
            group_info["models"][model] = {"valid_target_count": int(len(values)),
                                            "mean_spearman": mean, "standard_error": se}
        result["groups"][group_name] = group_info

    targets = targets.copy()
    targets["delta_rho_model_minus_baseline"] = targets[MAIN_MODEL + "_spearman"] - targets[FIXED_BASELINE + "_spearman"]
    for group_name in ("cold", "warm"):
        values = targets.loc[targets["coldness_class"].eq(group_name),
                             "delta_rho_model_minus_baseline"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        result["delta_rho_model_minus_baseline"][group_name] = {
            "target_count": int(len(values)),
            "mean": float(np.mean(values)) if len(values) else float("nan"),
            "standard_error": float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else float("nan"),
        }
    cold = targets.loc[targets["coldness_class"].eq("cold"), "delta_rho_model_minus_baseline"].dropna().to_numpy(dtype=float)
    warm = targets.loc[targets["coldness_class"].eq("warm"), "delta_rho_model_minus_baseline"].dropna().to_numpy(dtype=float)
    if len(cold) and len(warm):
        test = mannwhitneyu(cold, warm, alternative="two-sided", method="auto")
        rank_biserial = 2.0 * float(test.statistic) / (len(cold) * len(warm)) - 1.0
        result["delta_rho_cold_vs_warm_mann_whitney"] = {
            "cold_target_count": len(cold), "warm_target_count": len(warm),
            "u_statistic": float(test.statistic), "p_value_two_sided": float(test.pvalue),
            "rank_biserial_effect_cold_greater_than_warm": rank_biserial,
        }
    else:
        result["delta_rho_cold_vs_warm_mann_whitney"] = {
            "cold_target_count": len(cold), "warm_target_count": len(warm),
            "u_statistic": None, "p_value_two_sided": None,
            "rank_biserial_effect_cold_greater_than_warm": None,
        }
    return targets, result


def make_fig4a(targets, output_path):
    colors = {
        "Model": "#2864a5", "GraphDTA": "#e07a28", "DeepDTAGen": "#278c62",
        "TANKBind": "#9862a8", "3DProtDTA": "#c84c4c", "AttentionMGT": "#6f7c91",
        "CASTER": "#b69622",
    }
    fig, ax = plt.subplots(figsize=(13.2, 6.2), constrained_layout=True)
    groups = ("cold", "intermediate", "warm")
    centers = np.arange(len(groups), dtype=float)
    width = 0.105
    offsets = (np.arange(len(MODEL_NAMES)) - (len(MODEL_NAMES) - 1) / 2.0) * width
    for model_index, model in enumerate(MODEL_NAMES):
        means = []
        errors = []
        for group_name in groups:
            values = targets.loc[targets["coldness_class"].eq(group_name), model + "_spearman"].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            means.append(float(np.mean(values)) if len(values) else float("nan"))
            errors.append(float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0)
        x_cold_warm = np.array([centers[0] + offsets[model_index], centers[2] + offsets[model_index]])
        ax.bar(x_cold_warm, [means[0], means[2]], width=width * 0.92, color=colors[model],
               yerr=[errors[0], errors[2]], capsize=2, label=model, alpha=0.9)
        middle = targets[targets["coldness_class"].eq("intermediate")]
        x_middle = centers[1] + offsets[model_index]
        for _, row in middle.iterrows():
            val = row[model + "_spearman"]
            if np.isfinite(val):
                ax.scatter([x_middle], [val], color=colors[model], s=33, marker="o",
                           edgecolor="white", linewidth=0.5, zorder=5)
    counts = {name: int((targets["coldness_class"] == name).sum()) for name in groups}
    ax.set_xticks(centers)
    ax.set_xticklabels(["Cold (<40%%; %d targets)" % counts["cold"],
                        "Intermediate (40–90%%; %d targets)" % counts["intermediate"],
                        "Warm (≥90%%; %d targets)" % counts["warm"]])
    ax.set_ylabel("Mean within-target Spearman correlation")
    ax.set_title("Ligand ranking by measured protein-sequence coldness")
    ax.axhline(0.0, color="#777777", linewidth=0.8, alpha=0.6)
    ax.grid(axis="y", alpha=0.2, linewidth=0.6)
    ax.legend(ncol=4, frameon=False, loc="upper right")
    ax.text(0.01, 0.02, "Bars: target-level mean ± SE; points: individual intermediate targets.",
            transform=ax.transAxes, fontsize=9, va="bottom")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4b(predictions, joined, target_results, output_path):
    pim1 = target_results[(target_results["eligible"]) &
                          (target_results["representative_pdb"].str.lower().eq("1xws"))]
    # The fixed case is the PIM1 group named in the prespecified experiment specification.
    if len(pim1) != 1:
        pim1 = target_results[(target_results["eligible"]) &
                              (target_results["target_group_id"].astype(str).eq("1630"))]
    require(len(pim1) == 1, "the prespecified PIM1 (1XWS) target group was not identified")
    group_id = str(pim1.iloc[0]["target_group_id"])
    group = joined[joined["target_group_id"].astype(str).eq(group_id)].copy()
    common_ids = set.intersection(*[
        set(pd.Series(list(predictions[model].keys()), dtype=str)) for model in MODEL_NAMES
    ])
    group = group[group["pdb_id"].isin(common_ids)].copy()
    require(len(group) >= 2, "PIM1 has too few common model predictions")
    y = group["y_true_official"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    colors = {MAIN_MODEL: "#2864a5", FIXED_BASELINE: "#e07a28"}
    annotations = []
    for model in (MAIN_MODEL, FIXED_BASELINE):
        p = group["pdb_id"].map(predictions[model]).to_numpy(dtype=float)
        ax.scatter(y, p, s=42, alpha=0.72, color=colors[model], edgecolors="white",
                   linewidth=0.35, label=model)
        rho = spearman_value(y, p)
        if model == MAIN_MODEL:
            lower = float(pim1.iloc[0][model + "_spearman_ci95_lower"])
            upper = float(pim1.iloc[0][model + "_spearman_ci95_upper"])
            annotations.append("%s: rho %.3f (95%% bootstrap CI %.3f–%.3f), C-index %.3f" %
                               (model, rho, lower, upper, c_index(y, p)))
        else:
            annotations.append("%s: rho %.3f, C-index %.3f" % (model, rho, c_index(y, p)))
    values = np.concatenate([y] + [group["pdb_id"].map(predictions[m]).to_numpy(dtype=float)
                                  for m in (MAIN_MODEL, FIXED_BASELINE)])
    low, high = float(np.min(values)), float(np.max(values))
    pad = max(0.25, 0.04 * (high - low))
    low -= pad
    high += pad
    ax.plot([low, high], [low, high], linestyle="--", color="#666666", linewidth=1.0,
            label="Perfect agreement")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("Experimental pAffinity")
    ax.set_ylabel("Predicted pAffinity")
    ax.set_title("PIM1 (1XWS representative), %d common test complexes" % len(group))
    ax.legend(loc="lower right", frameon=True)
    ax.text(0.02, 0.98, "\n".join(annotations), transform=ax.transAxes, va="top", ha="left",
            fontsize=9, bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9,
                              "edgecolor": "#bbbbbb"})
    ax.grid(alpha=0.18, linewidth=0.6)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return group_id, int(len(group))


def write_csv(frame, path):
    frame.to_csv(path, index=False, na_rep="", lineterminator="\n")


def run(coldness_path, output_dir, index_path):
    output_dir.mkdir(parents=True, exist_ok=True)
    official = load_official_index(index_path)
    coldness = load_coldness(coldness_path)
    joined, target_table = check_target_groups(coldness, official)
    predictions, common_ids, common_hash, model_metadata = load_prediction_archives(PREDICTION_PATHS, official)

    prediction_rows = []
    official_by_id = official
    for pdb_id in common_ids:
        row = {
            "pdb_id": pdb_id,
            "target_group_id": str(joined.loc[pdb_id, "target_group_id"]),
            "y_true": float(official_by_id.loc[pdb_id, "y_true_official"]),
        }
        for model in MODEL_NAMES:
            row["pred_" + model] = float(predictions[model][pdb_id])
        prediction_rows.append(row)
    prediction_frame = pd.DataFrame.from_records(prediction_rows)
    write_csv(prediction_frame, output_dir / "predictions.csv")

    prediction_with_metadata, eligible_predictions, target_results = calculate_target_metrics(
        joined, target_table, predictions, common_ids)
    write_csv(target_results.sort_values(["max_train_identity", "representative_pdb"]),
              output_dir / "table2_per_target.csv")
    write_csv(prediction_with_metadata.sort_values(["target_group_id", "pdb_id"]),
              output_dir / "fig4_underlying_data.csv")

    target_results, comparison = summarize_comparison(target_results)
    write_csv(target_results.sort_values(["max_train_identity", "representative_pdb"]),
              output_dir / "table2_per_target.csv")
    fig4a_path = output_dir / "fig4a.png"
    make_fig4a(target_results, fig4a_path)
    pim1_group_id, pim1_common_n = make_fig4b(predictions, joined, target_results, output_dir / "fig4b.png")

    eligible_groups = target_table[target_table["eligible"]]
    full_test_class_counts = eligible_groups["coldness_class"].value_counts().to_dict()
    common_group_counts = target_results.groupby("coldness_class").size().to_dict()
    common_complex_counts = eligible_predictions.groupby("coldness_class").size().to_dict()
    # The prior full-test comparison identifies TANKBind as the strongest baseline
    # by pooled common-set Spearman; it is fixed before target-level subgroup results.
    pooled_metrics = {}
    prediction_outliers = []
    y = prediction_frame["y_true"].to_numpy(dtype=float)
    for model in MODEL_NAMES:
        p = prediction_frame["pred_" + model].to_numpy(dtype=float)
        for pdb_id, prediction in zip(prediction_frame["pdb_id"].tolist(), p.tolist()):
            if prediction < 0.0 or prediction > 14.0:
                prediction_outliers.append({"model": model, "pdb_id": pdb_id,
                                            "prediction": float(prediction),
                                            "label": float(prediction_frame.loc[
                                                prediction_frame["pdb_id"].eq(pdb_id), "y_true"].iloc[0])})
        pooled_metrics[model] = {
            "spearman": spearman_value(y, p),
            "pearson": float(np.corrcoef(y, p)[0, 1]),
            "rmse": float(np.sqrt(np.mean(np.square(y - p)))),
            "mae": float(np.mean(np.abs(y - p))),
            "c_index": c_index(y, p),
            "prediction_min": float(np.min(p)),
            "prediction_max": float(np.max(p)),
        }

    # Check the fixed baseline claim against the pooled predictions without using subgroup results.
    best_external = max((name for name in MODEL_NAMES if name != MAIN_MODEL),
                        key=lambda name: pooled_metrics[name]["spearman"])
    require(best_external == FIXED_BASELINE,
            "prespecified fixed baseline %s is not strongest pooled external baseline (%s); stop and review" %
            (FIXED_BASELINE, best_external))

    identities_complex = joined["max_train_identity"].to_numpy(dtype=float)
    unique_target_rows = joined.drop_duplicates("target_group_id")
    identities_unique = unique_target_rows["max_train_identity"].to_numpy(dtype=float)
    tanimoto_values = joined["max_train_tanimoto"].dropna().to_numpy(dtype=float)
    official_train = pd.read_csv(index_path, dtype={"Unnamed: 0": str})
    official_train = official_train[official_train["new_split"].eq("train")].copy()
    train_manifest_path = ROOT / "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/train_manifest.json"
    train_manifest = json.loads(train_manifest_path.read_text(encoding="utf-8"))
    model_train_ids = {str(row["pdb_id"]).lower() for row in train_manifest["samples"]}
    official_train_ids = set(official_train["Unnamed: 0"].astype(str).str.lower())
    train_overlap = {
        "official_train_rows": int(len(official_train)),
        "model_train_manifest_rows": int(len(model_train_ids)),
        "official_train_rows_in_model_manifest": int(len(official_train_ids & model_train_ids)),
        "official_train_rows_absent_from_model_manifest": int(len(official_train_ids - model_train_ids)),
        "official_CL1_non_covalent_rows": int(((official_train["CL1"].astype(str).str.lower() == "true") &
                                                 (official_train["covalent"].astype(str).str.lower() == "false")).sum()),
        "official_train_rows_selected_by_CL1_non_covalent_filter": int(len(official_train_ids & model_train_ids &
            set(official_train.loc[(official_train["CL1"].astype(str).str.lower() == "true") &
                                   (official_train["covalent"].astype(str).str.lower() == "false"),
                                   "Unnamed: 0"].astype(str).str.lower()))),
    }
    pim1_metric = target_results[target_results["target_group_id"].astype(str).eq(pim1_group_id)].iloc[0]

    summary = {
        "status": "complete",
        "analysis_type": "retrospective_coldness_stratified_target_ranking",
        "training_or_optimizer_steps": 0,
        "test_labels_passed_to_model": False,
        "split": "LP-PDBBind official test",
        "coldness_reference": "maximum sequence identity to all official new_split=train entries in the supplied coldness CSV",
        "sequence_identity_method": "Smith-Waterman local alignment with BLOSUM62, gap-open 11, gap-extension 1; exact matches divided by query-sequence length, as specified for the supplied coldness table",
        "ligand_similarity_method": "maximum ECFP4 Tanimoto (radius 2, 2048 bits), as specified for the supplied coldness table",
        "coldness_reference_note": "The model's fixed train manifest contains 11,037 entries versus 11,513 official train rows; the project did not apply CL1/non-covalent filtering. Supplied identity values were therefore retained as official-split measurements, as specified.",
        "target_grouping": "exact raw sequence string from data/LP_PDBBind.csv; one-to-one correspondence with supplied target_group_id verified",
        "prediction_count_all_official_test": EXPECTED_TEST_COUNT,
        "prediction_count_common": len(common_ids),
        "common_key_sha256": common_hash,
        "labels_max_abs_difference_vs_official_index": float(np.max(np.abs(
            joined["y_true"].to_numpy(dtype=float) - joined["y_true_official"].to_numpy(dtype=float)))),
        "thresholds": {
            "minimum_full_official_test_complexes_per_target": MIN_TARGET_N,
            "minimum_full_official_test_affinity_span": MIN_AFFINITY_SPAN,
            "cold_max_train_identity_lt": COLD_IDENTITY_MAX,
            "warm_max_train_identity_gte": WARM_IDENTITY_MIN,
            "intermediate_range": "[0.40, 0.90)",
            "selection_applied_before_prediction_metrics": True,
        },
        "eligible_target_counts_on_full_official_test": {
            name: int(full_test_class_counts.get(name, 0)) for name in ("cold", "intermediate", "warm")
        },
        "eligible_common_prediction_target_counts": {
            name: int(common_group_counts.get(name, 0)) for name in ("cold", "intermediate", "warm")
        },
        "eligible_common_prediction_complex_counts": {
            name: int(common_complex_counts.get(name, 0)) for name in ("cold", "intermediate", "warm")
        },
        "bootstrap": {"method": "complex-level percentile bootstrap within each target",
                      "repetitions": BOOTSTRAP_REPETITIONS, "seed": BOOTSTRAP_SEED,
                      "reported_for": MAIN_MODEL},
        "fixed_baseline": FIXED_BASELINE,
        "fixed_baseline_selection": "TANKBind, selected from prior pooled full-test comparison; verified as the best external model by pooled Spearman on this same 4,291-key common set before subgroup comparison",
        "pooled_common_set_metrics": pooled_metrics,
        "predictions_outside_nominal_0_14_range": {
            "count": len(prediction_outliers),
            "values_retained_without_clipping": prediction_outliers,
        },
        "official_test_coldness_distribution": {
            "complex_weighted": {
                "n": int(len(identities_complex)),
                "median_max_train_identity": float(np.median(identities_complex)),
                "fraction_identity_gte_0_90": float(np.mean(identities_complex >= 0.90)),
                "fraction_identity_lt_0_30": float(np.mean(identities_complex < 0.30)),
            },
            "unique_exact_sequence_groups": {
                "n": int(len(identities_unique)),
                "median_max_train_identity": float(np.median(identities_unique)),
                "fraction_identity_gte_0_90": float(np.mean(identities_unique >= 0.90)),
            },
            "ligand_max_tanimoto": {
                "nonmissing_n": int(len(tanimoto_values)),
                "missing_n": int(joined["max_train_tanimoto"].isna().sum()),
                "median": float(np.median(tanimoto_values)),
                "fraction_gte_0_80": float(np.mean(tanimoto_values >= 0.80)),
            },
        },
        "training_set_audit": train_overlap,
        "target_level_group_comparison": comparison,
        "pim1_case": {"target_group_id": pim1_group_id, "representative_pdb": "1xws",
                      "full_test_n": int(target_table.loc[target_table["target_group_id"].astype(str).eq(pim1_group_id), "full_test_n"].iloc[0]),
                      "common_n": pim1_common_n,
                      "max_train_identity": float(pim1_metric["max_train_identity"]),
                      "affinity_span_full_test": float(pim1_metric["affinity_span"]),
                      "median_max_tanimoto": float(pim1_metric["median_max_tanimoto"]),
                      "model_spearman": float(pim1_metric[MAIN_MODEL + "_spearman"]),
                      "model_spearman_ci95": [float(pim1_metric[MAIN_MODEL + "_spearman_ci95_lower"]),
                                               float(pim1_metric[MAIN_MODEL + "_spearman_ci95_upper"])],
                      "model_c_index": float(pim1_metric[MAIN_MODEL + "_c_index"]),
                      "baseline_spearman": float(pim1_metric[FIXED_BASELINE + "_spearman"]),
                      "baseline_c_index": float(pim1_metric[FIXED_BASELINE + "_c_index"])},
        "inputs": {
            "coldness_csv": {"path": str(coldness_path), "sha256": sha256_file(coldness_path),
                             "rows": len(coldness)},
            "official_index": {"path": str(index_path), "sha256": sha256_file(index_path),
                               "test_rows": len(official)},
            "model_predictions": model_metadata,
            "full_model_test_summary": {
                "path": str(ROOT / ".codex_runtime/early-kv-full-model-test-gpu7-20261117/summary.json"),
                "sha256": sha256_file(ROOT / ".codex_runtime/early-kv-full-model-test-gpu7-20261117/summary.json"),
            },
            "official_test_manifest": {
                "path": str(ROOT / "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/test_manifest.json"),
                "sha256": sha256_file(ROOT / "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/test_manifest.json"),
            },
            "model_training_manifest": {
                "path": str(train_manifest_path),
                "sha256": sha256_file(train_manifest_path),
                "sample_count": len(train_manifest["samples"]),
            },
        },
        "outputs": {"predictions": str(output_dir / "predictions.csv"),
                    "per_target_table": str(output_dir / "table2_per_target.csv"),
                    "fig4a": str(fig4a_path), "fig4b": str(output_dir / "fig4b.png"),
                    "underlying_data": str(output_dir / "fig4_underlying_data.csv")},
    }
    (output_dir / "provenance.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                                 encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coldness", type=Path, default=DEFAULT_COLDNESS)
    parser.add_argument("--index", type=Path, default=ROOT / "data/LP_PDBBind.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.coldness, args.output, args.index)


if __name__ == "__main__":
    main()
