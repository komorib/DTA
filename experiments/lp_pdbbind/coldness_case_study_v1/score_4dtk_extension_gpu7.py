#!/usr/bin/env python3
"""Score the omitted 4DTK poses with the sealed fixed checkpoint, then finalize Task B.

This adds one out-of-manifest inference for 4dtk. The original 18 fixed-test
predictions and their regression checks are read and retained unchanged. The
4dtk label is used only when assembling the report, after label-free inference.

Run from the repository root with physical GPU 7:
  bash experiments/lp_pdbbind/coldness_case_study_v1/run_4dtk_extension_gpu7.sh
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR))

import score_pose_variants_gpu7 as base  # noqa: E402

SNAPSHOT = base.SNAPSHOT
MOLFORMER_SNAPSHOT = ROOT / ".codex_runtime/molformer-official-compatv4-20261109"
TASK_B = ROOT / ".codex_runtime/pim1_docking/task_b_vina_v3"
PREPARED = ROOT / ".codex_runtime/pim1_docking/rcsb_prepared_v6"
BASE_SCORES = ROOT / ".codex_runtime/pim1_docking/pose_scores_v1"
V3_BUNDLE = ROOT / ".codex_runtime/pim1_docking/PIM1_pose_calibration_transfer_20261206_v3"
RUNTIME_ROOT = ROOT / ".codex_runtime/pim1_docking"
EXPECTED_4DTK_SMILES = "CC(C)Oc1cccc(C=C2SC(=O)NC2=O)c1N1CCCC(N)C1"
EXPECTED_4DTK_SMILES_SHA256 = "004723b2d204c732622b2b31d2b44775962e0871d3fc5a554953e9c2f630b1ca"
REGRESSION_TOLERANCE = base.REGRESSION_TOLERANCE


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def vector_sha(value):
    array = np.ascontiguousarray(np.asarray(value, dtype="<f4"))
    return hashlib.sha256(array.tobytes()).hexdigest()


def json_read(path):
    return base.read(path)


def read_csv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def read_4dtk_label():
    labels = base.load_labels()
    return float(labels["4dtk"])


def load_fixed_source_record(lineage, key):
    env = base.open_lmdb(lineage["source_lmdb"])
    try:
        with env.begin(write=False) as txn:
            raw = txn.get(str(key).encode("utf-8"))
            if raw is None:
                raise KeyError("fixed source LMDB is missing %s" % key)
            return pickle.loads(bytes(raw))
    finally:
        env.close()


def extract_4dtk_records(source_1xws):
    # These are the exact receptor and native ligand files used for Task B.
    sys.path.insert(0, str(ROOT / "lmdb"))
    from extract_molecule_features import extract_molecule_features
    from extract_protein_features import extract_protein_features
    from dta.lp_pdbbind_fullchain_molformer_branch_v1.prepare import canonical_smiles

    receptor_path = PREPARED / "receptors/4dtk_protein.pdb"
    ligand_path = PREPARED / "ligands/4dtk_ligand.sdf"
    protein_chain = extract_protein_features(str(receptor_path), "A", use_pdbfixer=False)
    protein_sequence = "".join(str(value) for value in protein_chain["sequence"])
    source_chains = dict(base.ordered_chain_items(source_1xws["protein_features"]))
    if set(source_chains) != {"A"}:
        raise ValueError("the fixed 1xws source must contain only chain A")
    source_chain = source_chains["A"]
    source_sequence = "".join(str(value) for value in source_chain["sequence"])
    if protein_sequence != source_sequence or len(protein_sequence) != 273:
        raise ValueError("4dtk chain A does not exactly match fixed 1xws chain A")
    source_esm = np.asarray(source_chain["esm2_embedding"], dtype=np.float32)
    if source_esm.shape != (273, 640):
        raise ValueError("fixed 1xws ESM embedding has an unexpected shape")
    protein_chain["esm2_embedding"] = source_esm.copy()

    ligand_features = extract_molecule_features(str(ligand_path))
    smiles = canonical_smiles(ligand_features["mol"])
    smiles_sha = hashlib.sha256(smiles.encode("utf-8")).hexdigest()
    if smiles != EXPECTED_4DTK_SMILES or smiles_sha != EXPECTED_4DTK_SMILES_SHA256:
        raise ValueError("4dtk ligand identity differs from the verified source molecule")
    if int(ligand_features["num_atoms"]) != 25:
        raise ValueError("4dtk native ligand does not have 25 heavy atoms")

    native = np.asarray(ligand_features["atom_coords"], dtype=np.float32)
    if native.shape != (25, 3) or not np.isfinite(native).all():
        raise ValueError("4dtk native ligand coordinates are invalid")
    paths = {}
    coordinates = {"crystal": native}
    mappings = {}
    for variant in base.VARIANTS:
        pose_path = TASK_B / "docking" / variant / "4dtk" / ("4dtk_%s_top1.sdf" % variant)
        if not pose_path.is_file():
            raise FileNotFoundError("Task B 4dtk pose is missing: %s" % pose_path)
        pose_coords, mapping = base.read_sdf_pose(pose_path, ligand_features["mol"])
        if pose_coords.shape != native.shape:
            raise ValueError("4dtk %s pose atom count differs from native ligand" % variant)
        coordinates[variant] = pose_coords
        paths[variant] = pose_path
        mappings[variant] = {
            **mapping,
            "pose_sdf": str(pose_path),
            "pose_sdf_sha256": base.sha256(pose_path),
            "coordinate_frame": "4dtk" if variant == "redock" else "1xws",
        }
    return {
        "protein_features": {"A": protein_chain},
        "ligand_features": ligand_features,
    }, coordinates, mappings, paths, {
        "receptor_pdb": str(receptor_path),
        "receptor_pdb_sha256": file_sha(receptor_path),
        "ligand_sdf": str(ligand_path),
        "ligand_sdf_sha256": file_sha(ligand_path),
        "chain_id": "A",
        "protein_sequence_sha256": hashlib.sha256(protein_sequence.encode("ascii")).hexdigest(),
        "residue_count": 273,
        "esm_source": "fixed 1xws test-cache full-chain ESM; identical 273-aa sequence",
        "esm_sha256": vector_sha(source_esm),
        "ligand_smiles": smiles,
        "ligand_smiles_sha256": smiles_sha,
        "ligand_heavy_atom_count": 25,
        "ligand_directed_bond_count": int(ligand_features["num_bonds"]),
    }


def build_4dtk_item(variant, target_row, context_row, target_record, context_record,
                    sample_row, coords, occurrence_by_chain, profile_txn, lineage):
    item, metadata = base.build_model_item(
        "4dtk", variant, target_row, context_row, target_record, context_record,
        sample_row, coords, occurrence_by_chain, profile_txn, lineage,
    )
    if str(item["key"]) != "4dtk_extension_protein" or str(item["pdb_id"]) != "4dtk":
        raise ValueError("4dtk extension key or PDB identity changed")
    if not np.array_equal(np.asarray(item["molformer_molecule"]),
                          np.asarray(target_row["molformer_molecule"])):
        raise ValueError("4dtk MoLFormer vector was not retained")
    return item, metadata


def predict_in_1xws_test_block(model, target_item, original_block, target_offset,
                              collator, checkpoint, archived):
    if len(original_block) != 6 or target_offset < 0 or target_offset >= 6:
        raise ValueError("4dtk must replace exactly one row in the original six-sample 1xws block")
    items = list(original_block)
    items[target_offset] = target_item
    reference_batch = collator(original_block)
    batch = collator(items)
    for key, reference in reference_batch.items():
        current = batch.get(key)
        if torch.is_tensor(reference):
            if not torch.is_tensor(current) or tuple(current.shape) != tuple(reference.shape):
                raise ValueError("4dtk replacement changed fixed batch tensor shape for %s" % key)
    if len(batch["keys"]) != 6 or batch["keys"][target_offset] != "4dtk_extension_protein":
        raise ValueError("4dtk did not occupy the original 1xws row in the fixed six-sample batch")
    label_free_batch = base.without_affinity_labels(batch)
    if any(name in label_free_batch for name in ("labels", "label", "y")):
        raise ValueError("affinity labels were not fully removed from model input")
    moved = base.move_batch_to_device(label_free_batch, torch.device("cuda:0"))
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        prediction = model(moved).prediction.float().reshape(-1)
    if prediction.shape != (6,) or not bool(torch.isfinite(prediction).all()):
        raise ValueError("fixed model returned invalid predictions for the original six-sample batch")
    values = prediction.detach().cpu().numpy().astype(np.float64)
    values = values * float(checkpoint["label_std"]) + float(checkpoint["label_mean"])
    target_prediction = float(values[target_offset])
    peer_checks = []
    for index, (item, value) in enumerate(zip(original_block, values)):
        if index == target_offset:
            continue
        key = str(item["key"])
        if key not in archived:
            raise ValueError("archived prediction is missing fixed-batch peer %s" % key)
        delta = abs(float(value) - float(archived[key]["prediction"]))
        if delta > REGRESSION_TOLERANCE:
            raise ValueError("unchanged peer prediction drifted in the 4dtk replacement batch: %s (%.9g)" % (key, delta))
        peer_checks.append({"key": key, "absolute_difference_from_archived": delta, "status": "pass"})
    return target_prediction, peer_checks


def metrics_for(rows, variant):
    chosen = [row for row in rows if row["variant"] == variant]
    y = np.asarray([float(row["y_true"]) for row in chosen], dtype=np.float64)
    p = np.asarray([float(row["prediction"]) for row in chosen], dtype=np.float64)
    return {"count": len(chosen), "metrics": base.affinity_metrics(y, p)}


def create_complete_outputs(extension, extension_dir, complete_dir):
    if complete_dir.exists():
        raise FileExistsError("complete result directory already exists: %s" % complete_dir)
    old_summary = json_read(BASE_SCORES / "summary.json")
    old_rows = read_csv(BASE_SCORES / "pose_predictions.csv")
    if len(old_rows) != 57:
        raise ValueError("original fixed scorer must contain 57 rows before 4dtk merge")
    expected_pairs = {(pdb_id, variant) for pdb_id in base.PIM1_IDS
                      for variant in ("crystal",) + base.VARIANTS}
    old_pairs = [(str(row["pdb_id"]).lower(), str(row["variant"]).lower()) for row in old_rows]
    if len(set(old_pairs)) != 57 or set(old_pairs) != expected_pairs:
        raise ValueError("original fixed scorer rows are not the exact 19-by-3 PIM1 cohort")
    predictions = extension["predictions"]
    final_rows = []
    for raw in old_rows:
        row = dict(raw)
        if row["pdb_id"] == "4dtk":
            variant = row["variant"]
            row["prediction"] = "%.17g" % float(predictions[variant])
            row["status"] = "scored_out_of_manifest_fixed_checkpoint_inference"
            # This is null because 4dtk has no original archived test prediction.
            row["archived_crystal_prediction"] = ""
            row["delta_from_archived_crystal"] = ""
        final_rows.append(row)
    if len([row for row in final_rows if row["prediction"] not in ("", None)]) != 57:
        raise ValueError("the complete 19-complex prediction table still has empty scores")
    final_pairs = [(str(row["pdb_id"]).lower(), str(row["variant"]).lower()) for row in final_rows]
    if len(set(final_pairs)) != 57 or set(final_pairs) != expected_pairs:
        raise ValueError("complete prediction rows are not the exact unique 19-by-3 PIM1 cohort")
    complete_dir.mkdir(parents=True)
    predictions_path = complete_dir / "pose_predictions.csv"
    write_csv(predictions_path, final_rows)

    complete_metrics = {variant: metrics_for(final_rows, variant)
                        for variant in ("crystal",) + base.VARIANTS}
    official_18_metrics = {}
    for variant in ("crystal",) + base.VARIANTS:
        official_rows = [row for row in final_rows
                         if row["variant"] == variant and row["pdb_id"] != "4dtk"]
        official_18_metrics[variant] = metrics_for(official_rows, variant)
        old_metrics = old_summary["metrics"][variant]["metrics_on_scored_rows_only"]
        for metric in ("CI", "MAE", "Pearson", "RMSE", "Spearman"):
            if abs(float(official_18_metrics[variant]["metrics"][metric])
                   - float(old_metrics[metric])) > 1.0e-12:
                raise ValueError("the preserved official 18-row %s metric changed for %s"
                                 % (metric, variant))

    crystal_rho = float(complete_metrics["crystal"]["metrics"]["Spearman"])
    redock_rho = float(complete_metrics["redock"]["metrics"]["Spearman"])
    signed_redock_minus_crystal = redock_rho - crystal_rho
    spearman_drop = crystal_rho - redock_rho
    task_b_gate = {
        "cohort_count": 19,
        "crystal_spearman": crystal_rho,
        "redock_spearman": redock_rho,
        "redock_minus_crystal_spearman": signed_redock_minus_crystal,
        "spearman_drop_crystal_minus_redock": spearman_drop,
        "threshold": 0.10,
        "criterion": "crystal_spearman - redock_spearman < 0.10",
        "passed": bool(spearman_drop < 0.10),
    }

    calibration_path = TASK_B / "pose_calibration.csv"
    raw_calibration = read_csv(calibration_path)
    if len(raw_calibration) != 19:
        raise ValueError("Task B docking calibration must have exactly 19 structures")
    labels = base.load_labels()
    predictions_by_key = {(row["pdb_id"], row["variant"]): float(row["prediction"])
                          for row in final_rows}
    calibration_rows = []
    for original in raw_calibration:
        pdb_id = str(original["pdb_id"]).lower()
        calibration_rows.append({
            "pdb_id": pdb_id,
            "y_true": float(labels[pdb_id]),
            "pred_crystal": predictions_by_key[(pdb_id, "crystal")],
            "pred_redock": predictions_by_key[(pdb_id, "redock")],
            "pred_crossdock": predictions_by_key[(pdb_id, "crossdock")],
            "rmsd_redock": float(original["rmsd_redock"]),
            "rmsd_crossdock": float(original["rmsd_crossdock"]),
        })
    calibration_out = complete_dir / "pose_calibration.csv"
    write_csv(calibration_out, calibration_rows)

    original_regression = json_read(BASE_SCORES / "regression_preflight.json")
    regression_rows = list(original_regression["rows"])
    if sum(row["status"] == "pass" for row in regression_rows) != 18:
        raise ValueError("the original fixed-model 18-row regression gate no longer passes")
    extension_checks = {
        "status": "passed_out_of_manifest_inference_preflight",
        "pdb_id": "4dtk",
        "official_test_manifest_member": False,
        "sequence_matches_1xws_exactly": True,
        "labels_passed_to_model": False,
        "optimizer_steps": 0,
        "predictions_written": list(predictions),
        "model_state_unchanged": True,
        "molecule_encoder_identity_matches_training_cache": True,
        "protein_features": extension["protein_features"],
    }
    preflight = {
        "status": "pass",
        "official_test_manifest_archived_regression": {
            "count": 18,
            "passed": 18,
            "tolerance": REGRESSION_TOLERANCE,
            "rows": regression_rows,
        },
        "additional_4dtk_inference": extension_checks,
        "scope_note": "The 4dtk result is fixed-checkpoint out-of-manifest inference. It is included in the 19-structure case-study metrics and is not represented as an archived official-test prediction.",
    }
    with (complete_dir / "regression_preflight.json").open("w", encoding="utf-8") as handle:
        json.dump(preflight, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    with (complete_dir / "4dtk_extension.json").open("w", encoding="utf-8") as handle:
        json.dump(extension, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")

    model_summary = {
        "status": "complete_19_structure_pose_case_study",
        "version": "lp-pdbbind-pim1-pose-calibration-v4",
        "fixed_model_version": old_summary["fixed_model_version"],
        "cohort_ids": list(base.PIM1_IDS),
        "cohort_count": 19,
        "pose_variants": ["crystal", "redock", "crossdock"],
        "official_test_manifest_metrics_18": official_18_metrics,
        "complete_case_study_metrics_19": complete_metrics,
        "task_b_spearman_gate": task_b_gate,
        "4dtk_scope": "out_of_manifest_fixed_checkpoint_inference",
        "test_used_for_selection": False,
        "labels_passed_to_model": False,
        "optimizer_steps": 0,
        "official_test_archived_regression_count": 18,
        "official_test_archived_regression_pass_count": 18,
        "4dtk_extension": extension_checks,
        "docking_calibration": {
            "redock_rmsd_below_2A": sum(int(float(row["rmsd_redock"]) < 2.0) for row in calibration_rows),
            "crossdock_rmsd_below_2A": sum(int(float(row["rmsd_crossdock"]) < 2.0) for row in calibration_rows),
            "count": 19,
        },
        "pose_predictions_csv": str(predictions_path),
        "pose_calibration_csv": str(calibration_out),
        "regression_preflight": str(complete_dir / "regression_preflight.json"),
        "base_18_predictions_sha256": base.sha256(BASE_SCORES / "pose_predictions.csv"),
        "extension_json_sha256": file_sha(extension_dir / "4dtk_extension.json"),
    }
    with (complete_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(model_summary, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    return model_summary, calibration_rows, final_rows, preflight


def write_portable_manifests(bundle_dir, calibration_rows):
    input_path = bundle_dir / "results/input_manifest_portable.csv"
    input_rows = read_csv(input_path)
    for row in input_rows:
        if row["pdb_id"].lower() == "4dtk":
            row["source_description"] = (
                "RCSB 4DTK chain A, ligand 7LI/I; absent from official fixed-model test cache; "
                "scored by label-free fixed-checkpoint out-of-manifest inference; its 273-aa chain "
                "matches 1XWS chain A exactly"
            )
    write_csv(input_path, input_rows)

    pose_rows = []
    for pdb_id in base.PIM1_IDS:
        for variant in base.VARIANTS:
            relative = "../docking_run/task_b_vina_v3/docking/%s/%s/%s_%s_top1.sdf" % (
                variant, pdb_id, pdb_id, variant,
            )
            absolute = (bundle_dir / "results" / relative).resolve()
            if not absolute.is_file():
                raise FileNotFoundError("portable pose manifest target is missing: %s" % absolute)
            pose_rows.append({
                "pdb_id": pdb_id,
                "variant": variant,
                "pose_sdf": relative,
                "coordinate_frame": pdb_id if variant == "redock" else "1xws",
            })
    write_csv(bundle_dir / "results/pose_manifest_portable.csv", pose_rows)


def build_transfer_archive(model_summary, calibration_rows, final_rows, preflight,
                           extension, complete_dir, zip_path):
    if not V3_BUNDLE.is_dir():
        raise FileNotFoundError("completed docking transfer bundle is missing: %s" % V3_BUNDLE)
    bundle_dir = RUNTIME_ROOT / "PIM1_pose_calibration_transfer_20261207_v4"
    if bundle_dir.exists() or zip_path.exists():
        raise FileExistsError("final transfer bundle or zip already exists")
    shutil.copytree(str(V3_BUNDLE), str(bundle_dir))
    shutil.copy2(str(EXPERIMENT_DIR / Path(__file__).name), str(bundle_dir / "code/score_4dtk_extension_gpu7.py"))
    shutil.copy2(str(EXPERIMENT_DIR / "score_pose_variants_gpu7.py"),
                 str(bundle_dir / "code/score_pose_variants_gpu7.py"))
    shutil.copy2(str(EXPERIMENT_DIR / "run_4dtk_extension_gpu7.sh"),
                 str(bundle_dir / "code/run_4dtk_extension_gpu7.sh"))

    historical_scores = bundle_dir / "model_scoring/pose_scores_v1"
    if historical_scores.is_dir():
        historical_scores.rename(bundle_dir / "model_scoring/pose_scores_v1_historical_incomplete")
    complete_scores_dir = bundle_dir / "model_scoring/pose_scores_v2_complete"
    complete_scores_dir.mkdir(parents=True, exist_ok=False)

    write_csv(bundle_dir / "results/pose_calibration.csv", calibration_rows)
    portable_prediction_rows = []
    for source_row in final_rows:
        row = dict(source_row)
        if row.get("pose_sdf"):
            pdb_id, variant = row["pdb_id"], row["variant"]
            row["pose_sdf"] = "../docking_run/task_b_vina_v3/docking/%s/%s/%s_%s_top1.sdf" % (
                variant, pdb_id, pdb_id, variant,
            )
        portable_prediction_rows.append(row)
    write_csv(bundle_dir / "results/pose_predictions.csv", portable_prediction_rows)
    write_csv(bundle_dir / "results/pose_predictions_raw.csv", portable_prediction_rows)
    portable_summary = json_read(complete_dir / "summary.json")
    portable_summary["pose_predictions_csv"] = "results/pose_predictions.csv"
    portable_summary["pose_calibration_csv"] = "results/pose_calibration.csv"
    portable_summary["regression_preflight"] = "results/regression_preflight.json"
    (bundle_dir / "results/summary.json").write_text(
        json.dumps(portable_summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(str(complete_dir / "regression_preflight.json"),
                 str(bundle_dir / "results/regression_preflight.json"))
    shutil.copy2(str(complete_dir / "4dtk_extension.json"),
                 str(bundle_dir / "results/4dtk_extension.json"))
    write_csv(complete_scores_dir / "pose_predictions.csv", portable_prediction_rows)
    shutil.copy2(str(bundle_dir / "results/summary.json"), str(complete_scores_dir / "summary.json"))
    shutil.copy2(str(bundle_dir / "results/regression_preflight.json"),
                 str(complete_scores_dir / "regression_preflight.json"))
    shutil.copy2(str(bundle_dir / "results/4dtk_extension.json"),
                 str(complete_scores_dir / "4dtk_extension.json"))
    write_portable_manifests(bundle_dir, calibration_rows)

    metrics18 = model_summary["official_test_manifest_metrics_18"]
    metrics19 = model_summary["complete_case_study_metrics_19"]
    lines = [
        "# PIM1 Task B pose calibration results (complete 19-structure cohort)",
        "",
        "This archive contains the completed redocking/cross-docking results and fixed-checkpoint scoring for all 19 PIM1 structures.",
        "",
        "## Model metrics",
        "",
        "| Input pose | N | CI | MAE | Pearson | RMSE | Spearman |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"crystal": "Crystal", "redock": "Redock", "crossdock": "Crossdock"}
    for cohort_name, metrics in (("18 official test cache", metrics18), ("19 structure case study", metrics19)):
        for variant in ("crystal",) + base.VARIANTS:
            record = metrics[variant]
            values = record["metrics"]
            lines.append("| %s (%s) | %d | %.4f | %.4f | %.4f | %.4f | %.4f |" % (
                labels[variant], cohort_name, record["count"], values["CI"], values["MAE"],
                values["Pearson"], values["RMSE"], values["Spearman"],
            ))
    redock_below = model_summary["docking_calibration"]["redock_rmsd_below_2A"]
    crossdock_below = model_summary["docking_calibration"]["crossdock_rmsd_below_2A"]
    lines += [
        "",
        "The 18-cache metrics use the original fixed LP-PDBBind test records. `4dtk` is outside that test manifest and is scored by a separate, label-free inference with the same fixed checkpoint; it is included only in the expanded 19-structure case-study metrics. The original 18 crystal predictions pass the archived regression check at absolute tolerance 1e-4. No labels were passed to the model, no optimizer steps were taken, and no test-based selection was performed.",
        "",
        "Task B gate on all 19 structures: crystal Spearman %.4f; redock Spearman %.4f; signed change (redock minus crystal) %.4f; Spearman drop (crystal minus redock) %.4f. Criterion: drop <0.10. Result: %s." % (
            model_summary["task_b_spearman_gate"]["crystal_spearman"],
            model_summary["task_b_spearman_gate"]["redock_spearman"],
            model_summary["task_b_spearman_gate"]["redock_minus_crystal_spearman"],
            model_summary["task_b_spearman_gate"]["spearman_drop_crystal_minus_redock"],
            "PASS" if model_summary["task_b_spearman_gate"]["passed"] else "FAIL",
        ),
        "",
        "Docking QC: redock RMSD <2 Å for %d/19; crossdock RMSD <2 Å for %d/19." % (redock_below, crossdock_below),
        "",
        "## Files",
        "",
        "- `results/pose_calibration.csv`: all 19 docking measurements plus crystal, redock, and crossdock model predictions.",
        "- `results/pose_predictions.csv`: 57 model predictions, including all three 4dtk scores.",
        "- `results/docking_pose_calibration_raw.csv`: original docking affinities, RMSDs, alignment measurements, and mode counts.",
        "- `results/summary.json`, `results/regression_preflight.json`, and `results/4dtk_extension.json`: full metrics, checkpoint regression, and 4dtk provenance.",
        "- `model_scoring/pose_scores_v2_complete/`: complete final scoring outputs. `model_scoring/pose_scores_v1_historical_incomplete/` preserves the earlier 18-structure-only run for audit; it is not the final result.",
        "- `results/input_manifest_portable.csv` and `results/pose_manifest_portable.csv`: archive-relative input and pose paths.",
        "- `docking_run/task_b_vina_v3/`: receptor/ligand preparation, Vina logs and outputs, all modes, and top-1 poses.",
        "- `source_inputs/`: the receptor PDB and native ligand SDF for each of the 19 structures.",
        "- `code/` and `protocol/`: docking, scoring, and extension scripts plus the task specification.",
        "",
        "Run the additional scoring step from the repository root with `bash experiments/lp_pdbbind/coldness_case_study_v1/run_4dtk_extension_gpu7.sh` on physical GPU 7. The existing 18-row fixed-test scoring output must already be present at `.codex_runtime/pim1_docking/pose_scores_v1/`.",
        "",
    ]
    (bundle_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
    (bundle_dir / "archive_provenance.json").write_text(json.dumps({
        "archive_version": "pim1-task-b-transfer-v2-complete-19",
        "created_from": {
            "docking_run": str(TASK_B),
            "original_model_scoring": str(BASE_SCORES),
            "4dtk_extension": str(complete_dir / "4dtk_extension.json"),
        },
        "docking_cohort_count": 19,
        "model_predictions": 57,
        "official_test_archived_regression_count": 18,
        "official_test_archived_regression_pass_count": 18,
        "out_of_manifest_fixed_checkpoint_inference_ids": ["4dtk"],
        "labels_passed_to_model": False,
        "optimizer_steps": 0,
    }, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    manifest = []
    for path in sorted(p for p in bundle_dir.rglob("*") if p.is_file() and p.name != "archive_manifest.json"):
        manifest.append({
            "path": str(path.relative_to(bundle_dir)),
            "bytes": int(path.stat().st_size),
            "sha256": file_sha(path),
        })
    (bundle_dir / "archive_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(p for p in bundle_dir.rglob("*") if p.is_file()):
            archive.write(str(path), str(Path(bundle_dir.name) / path.relative_to(bundle_dir)))
    with zipfile.ZipFile(str(zip_path), "r") as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError("transfer archive integrity check failed at %s" % bad)
        names = archive.namelist()
    if len(names) != len(manifest) + 1:
        raise ValueError("transfer archive file count differs from the file manifest")
    return bundle_dir


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension-output", default=".codex_runtime/pim1_docking/pose_scores_v2_4dtk_extension")
    parser.add_argument("--complete-output", default=".codex_runtime/pim1_docking/pose_scores_v2_complete")
    parser.add_argument("--archive", default=".codex_runtime/pim1_docking/PIM1_pose_calibration_transfer_20261207_v4.zip")
    return parser.parse_args()


def resolve_rooted(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def main():
    args = parse_args()
    extension_dir = resolve_rooted(args.extension_output)
    complete_dir = resolve_rooted(args.complete_output)
    zip_path = resolve_rooted(args.archive)
    if extension_dir.exists() or complete_dir.exists() or zip_path.exists():
        raise FileExistsError("extension, final output, and archive paths must be new")
    if not (BASE_SCORES / "pose_predictions.csv").is_file():
        raise FileNotFoundError("run the original 18-sample fixed-checkpoint scorer first")

    physical_gpu = os.environ.get("GPU_ID")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    base.require(physical_gpu == "7" and visible == "7",
                 "GPU_ID and CUDA_VISIBLE_DEVICES must both be 7")
    base.require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                 "physical GPU 7 must be the only visible CUDA device")
    torch.cuda.init()
    torch.cuda.set_device(0)
    torch.empty(1, device="cuda:0")
    torch.cuda.synchronize()

    manifest, samples, sample_by_id, index_by_id, _labels = base.load_cached_test(base.TEST_MANIFEST)
    if "4dtk" in sample_by_id:
        raise ValueError("4dtk unexpectedly entered the fixed official test manifest")
    if "1xws" not in sample_by_id:
        raise ValueError("fixed test manifest no longer contains the 1xws source context")
    lineage = json_read(base.COMPLEX_LINEAGE)
    source_1xws = load_fixed_source_record(lineage, sample_by_id["1xws"]["lmdb_key"])

    cache = base.RandomMoleculeCache(base.MOLECULE_CACHE)
    training_cache = base.MoleculeCache(
        json_read(base.TRAIN_RUN / "plan.json")["feature_cache"],
        json_read(base.TRAIN_RUN / "summary.json")["molecule_cache_signature"],
    )
    random_policy = json_read(cache.meta["binding"]["policy"]["path"])
    from dta.lp_pdbbind_random_molformer_v1.encoder import RandomEncoder
    if not (MOLFORMER_SNAPSHOT / "snapshot_lock.json").is_file():
        raise FileNotFoundError("verified official MoLFormer snapshot is missing: %s" % MOLFORMER_SNAPSHOT)
    molformer_encoder = RandomEncoder(MOLFORMER_SNAPSHOT, "cuda:0", random_policy)
    if molformer_encoder.base_identity != training_cache.meta["binding"]["encoder"]:
        raise ValueError("4dtk MoLFormer encoder identity differs from the fixed training cache")
    encoder_identity = molformer_encoder.base_identity

    target_record, coordinates, mappings, pose_paths, feature_provenance = extract_4dtk_records(source_1xws)
    ligand_mol = target_record["ligand_features"]["mol"]
    from dta.lp_pdbbind_fullchain_molformer_branch_v1.prepare import canonical_smiles
    smiles = canonical_smiles(ligand_mol)
    token_ids = molformer_encoder.tokenizer(smiles, add_special_tokens=True, truncation=False)["input_ids"]
    unk_count = sum(int(token_id == molformer_encoder.tokenizer.unk_token_id) for token_id in token_ids)
    if unk_count != 0:
        raise ValueError("4dtk input unexpectedly contains unknown tokens")
    molformer_vector = molformer_encoder.encode([smiles])[0]
    if molformer_vector.shape != (768,) or not np.isfinite(molformer_vector).all():
        raise ValueError("4dtk MoLFormer vector has invalid shape or values")
    del molformer_encoder
    torch.cuda.empty_cache()

    data = base.OriginalTestDataset(ROOT, base.TEST_MANIFEST, cache)
    source_env = base.open_lmdb(lineage["source_lmdb"])
    profile_env = base.open_lmdb(lineage["profile_lmdb"])
    try:
        data.coverage()
        context_row = data[index_by_id["1xws"]]
        target_index = int(index_by_id["1xws"])
        block_start = (target_index // 6) * 6
        block_end = min(block_start + 6, len(data))
        original_block = [data[index] for index in range(block_start, block_end)]
        target_offset = target_index - block_start
        if len(original_block) != 6:
            raise ValueError("the fixed 1xws test row is not in a complete six-sample evaluation block")
        target_row = dict(context_row)
        target_row["molformer_molecule"] = np.asarray(molformer_vector, dtype=np.float32)
        sample_row = {"lmdb_key": "4dtk_extension_protein", "label": 0.0}
        source_record_1xws = source_1xws
        receptor_record_4dtk = target_record
        sequence_manifest = json_read(lineage["sequence_manifest"])
        occurrence_by_chain = base._occurrence_index(sequence_manifest)
        collator = base.MoLFormerCollator()
        archived_predictions = base.load_archived_predictions(base.ARCHIVED_PREDICTIONS)

        predictions = {}
        peer_batch_regression = {}
        item_metadata = {}
        model, checkpoint, training_summary, plan, model_before, identities = base.load_and_validate_fixed_model(
            torch.device("cuda:0")
        )
        config = base.MoLFormerBranchConfig(**checkpoint["config"])
        if config.amp_dtype != "bfloat16" or int(config.evaluation_batch_size) != 6:
            raise ValueError("fixed model inference precision or evaluation protocol changed")
        with profile_env.begin(write=False) as profile_txn:
            for variant in ("crystal",) + base.VARIANTS:
                context_record = source_record_1xws if variant == "crossdock" else receptor_record_4dtk
                item, metadata = build_4dtk_item(
                    variant, target_row, context_row, target_record, context_record,
                    sample_row, coordinates[variant], occurrence_by_chain,
                    profile_txn, lineage,
                )
                predictions[variant], peer_batch_regression[variant] = predict_in_1xws_test_block(
                    model, item, original_block, target_offset, collator, checkpoint,
                    archived_predictions,
                )
                item_metadata[variant] = {
                    **metadata,
                    "batch_size": 6,
                    "language_context_pdb_id": "1xws",
                    "msa_profile_ids": [str(value) for value in item["profile_ids"]],
                    "replaced_test_row_key": str(context_row["key"]),
                    "original_batch_indices": list(range(block_start, block_end)),
                    "original_batch_sample_keys": [str(value["key"]) for value in original_block],
                    "batch_sample_keys_after_replacement": [
                        str(value["key"]) for value in original_block[:target_offset]
                    ] + [str(item["key"])] + [
                        str(value["key"]) for value in original_block[target_offset + 1:]
                    ],
                    "unchanged_peer_archived_regression": peer_batch_regression[variant],
                }

        if base._fingerprint(model) != model_before:
            raise ValueError("fixed checkpoint parameters changed during 4dtk inference")
        extension_dir.mkdir(parents=True)
        extension = {
            "status": "complete_4dtk_fixed_checkpoint_inference",
            "version": "lp-pdbbind-pim1-pose-4dtk-extension-v1",
            "pdb_id": "4dtk",
            "official_test_manifest_member": False,
            "official_test_manifest_sha256": base.sha256(base.TEST_MANIFEST),
            "fixed_model_version": base.EARLY_KV_VERSION,
            "checkpoint": base.identity(identities[2]),
            "training_plan": base.identity(identities[1]),
            "training_summary": base.identity(identities[0]),
            "molecule_encoder_identity_matches_training_cache": True,
            "molecule_encoder_identity": encoder_identity,
            "molecule_smiles": smiles,
            "molecule_smiles_sha256": hashlib.sha256(smiles.encode("utf-8")).hexdigest(),
            "molecule_token_count_including_special": int(len(token_ids)),
            "molecule_unknown_token_count": int(unk_count),
            "molformer_vector_sha256": vector_sha(molformer_vector),
            "molformer_vector_norm": float(np.linalg.norm(molformer_vector.astype(np.float64))),
            "protein_features": feature_provenance,
            "pose_mapping_provenance": mappings,
            "feature_rebuild_provenance": item_metadata,
            "unchanged_peer_predictions_match_archived": all(
                row["status"] == "pass"
                for rows in peer_batch_regression.values() for row in rows
            ),
            "predictions": predictions,
            "model_state_unchanged": True,
            "labels_passed_to_model": False,
            "label_used_only_for_reporting": read_4dtk_label(),
            "optimizer_steps": 0,
            "test_used_for_selection": False,
            "physical_gpu": "7",
            "device_name": torch.cuda.get_device_name(0),
        }
        with (extension_dir / "4dtk_extension.json").open("w", encoding="utf-8") as handle:
            json.dump(extension, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
    finally:
        profile_env.close()
        source_env.close()
        data.close()

    model_summary, calibration_rows, final_rows, preflight = create_complete_outputs(
        extension, extension_dir, complete_dir
    )
    bundle_dir = build_transfer_archive(
        model_summary, calibration_rows, final_rows, preflight,
        extension, complete_dir, zip_path,
    )
    print(json.dumps({
        "status": "complete_19_structure_pose_case_study",
        "summary": model_summary,
        "pose_calibration": str(complete_dir / "pose_calibration.csv"),
        "pose_predictions": str(complete_dir / "pose_predictions.csv"),
        "transfer_directory": str(bundle_dir),
        "transfer_zip": str(zip_path),
        "transfer_zip_bytes": zip_path.stat().st_size,
        "transfer_zip_sha256": file_sha(zip_path),
    }, ensure_ascii=False, sort_keys=True, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
