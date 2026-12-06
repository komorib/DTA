#!/usr/bin/env python3
"""Score PIM1 native/redocked/cross-docked poses with the fixed early-KV model.

Pose manifest CSV columns:
    pdb_id,variant,pose_sdf,coordinate_frame

There must be one ``redock`` and one ``crossdock`` row for every PIM1 ID in
PIM1_IDS, including 4dtk. ``redock`` coordinates are in that complex's crystal
receptor frame; ``crossdock`` coordinates are in the 1xws frame. ``4dtk`` must
have a blank SDF path because it has no record in the fixed model test cache,
source LMDB, or archived predictions. It remains in the output cohort with an
explicit missing-input status; no score is produced for it.

This script only runs fixed-checkpoint inference. It never trains or selects a
model. It first rebuilds native geometry for the 18 cached samples with the
same feature builder and cache lineage, and requires every prediction to match
the archived fixed-checkpoint value within 1e-4 before scoring docked poses.

Example (from repository root):
  GPU_ID=7 CUDA_VISIBLE_DEVICES=7 \
    /home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python \
    experiments/lp_pdbbind/coldness_case_study_v1/score_pose_variants_gpu7.py \
    --pose-manifest .codex_runtime/pim1_docking/pose_manifest.csv \
    --output .codex_runtime/pim1_docking/pose_scores_v1
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import lmdb
import numpy as np
import torch
from rdkit import Chem


ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = ROOT / ".codex_runtime/fullchain-molformer-early-kv-v1-20261112"
if not SNAPSHOT.is_dir():
    raise FileNotFoundError("fixed-model source snapshot is missing: %s" % SNAPSHOT)
sys.path.insert(0, str(SNAPSHOT))

from dta.lp_pdbbind_fullchain_molformer_early_kv_v1 import VERSION as EARLY_KV_VERSION  # noqa: E402
from dta.lp_pdbbind_fullchain_molformer_early_kv_v1.model import FullChainMoLFormerEarlyKVV1  # noqa: E402
from dta.lp_pdbbind_fullchain_molformer_branch_v1.cache import MoleculeCache  # noqa: E402
from dta.lp_pdbbind_fullchain_molformer_branch_v1.common import (  # noqa: E402
    digest,
    identity,
    read,
    require,
    write,
)
from dta.lp_pdbbind_fullchain_molformer_branch_v1.dataset import MoLFormerCollator  # noqa: E402
from dta.lp_pdbbind_fullchain_molformer_branch_v1.model import MoLFormerBranchConfig  # noqa: E402
from dta.lp_pdbbind_fullchain_molformer_branch_v1.training import validate_checkpoint  # noqa: E402
from dta.lp_pdbbind_fullchain_esm_msa_cross_v1.run_training import _fingerprint  # noqa: E402
from dta.lp_pdbbind_original_molformer_test_v1.dataset import (  # noqa: E402
    OriginalTestDataset,
    without_affinity_labels,
)
from dta.lp_pdbbind_random_molformer_v1.molecules import RandomMoleculeCache  # noqa: E402
from dta.msa_pocket_expert_v9.complex_cache import (  # noqa: E402
    _build_complex,
    _occurrence_index,
)
from dta.msa_pocket_expert_v9.dataset import move_batch_to_device  # noqa: E402
from dta.rank_fusion_v4.metrics import affinity_metrics  # noqa: E402
from data_utils.lmdb_dataset import ordered_chain_items  # noqa: E402


TRAIN_RUN = ROOT / ".codex_runtime/molformer-early-kv-gpu7-20261112_222241-63318"
TEST_MANIFEST = ROOT / "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/test_manifest.json"
COLDNESS_CSV = ROOT / "test_complex_coldness (1).csv"
MOLECULE_CACHE = ROOT / ".codex_runtime/random-molformer-coldstart-gpu7-20261110_085516-83204/molformer_cache"
ARCHIVED_PREDICTIONS = ROOT / ".codex_runtime/early-kv-full-model-test-gpu7-20261117/test_predictions.npz"
COMPLEX_LINEAGE = ROOT / "data/LP_PDBBind_MSA_v9/complex_cache_full/test/lineage.json"
PIM1_IDS = (
    "1xws", "3c4e", "4dtk", "4k1b", "4rpv", "4ty1", "4wrs", "4wsy",
    "4wt6", "4xh6", "5dgz", "5dhj", "5dia", "5eol", "5ipj", "5kzi",
    "6bsk", "6mt0", "6no9",
)
VARIANTS = ("redock", "crossdock")
GEOMETRY_FIELDS = (
    "pocket_esm", "pocket_scalar", "pocket_aa", "pocket_coords",
    "pocket_chain_index", "pocket_sequence_position", "residue_ligand_distance",
    "contact_label", "ligand_categorical", "ligand_continuous", "ligand_coords",
    "bond_edges", "bond_features",
)
REGRESSION_TOLERANCE = 1.0e-4
PHYSICAL_GPU = "7"


def sha256(path):
    return digest(Path(path))


def norm_text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    return str(value)


def open_lmdb(path):
    return lmdb.open(
        str(path), readonly=True, lock=False, readahead=False, meminit=False,
        subdir=True, max_readers=256,
    )


def read_pose_manifest(path):
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"pdb_id", "variant", "pose_sdf", "coordinate_frame"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError("pose manifest requires columns: %s" % ",".join(sorted(required)))
        rows = list(reader)
    result = {}
    expected = {(pdb_id, variant) for pdb_id in PIM1_IDS for variant in VARIANTS}
    for row in rows:
        pdb_id = str(row.get("pdb_id", "")).strip().lower()
        variant = str(row.get("variant", "")).strip().lower()
        frame = str(row.get("coordinate_frame", "")).strip().lower()
        raw_pose = str(row.get("pose_sdf", "")).strip()
        if pdb_id not in PIM1_IDS or variant not in VARIANTS:
            raise ValueError("unexpected pose-manifest pair: %s/%s" % (pdb_id, variant))
        pair = (pdb_id, variant)
        if pair in result:
            raise ValueError("duplicate pose-manifest row: %s/%s" % pair)
        expected_frame = pdb_id if variant == "redock" else "1xws"
        if frame != expected_frame:
            raise ValueError("%s/%s must declare coordinate_frame=%s" % (pdb_id, variant, expected_frame))
        if pdb_id == "4dtk":
            if raw_pose:
                raise ValueError(
                    "4dtk must have a blank pose_sdf: it has no fixed source ligand/cache record for atom mapping"
                )
            pose_path = None
        else:
            if not raw_pose:
                raise ValueError("pose_sdf is required for cached sample %s/%s" % pair)
            pose_path = Path(raw_pose).expanduser()
            if not pose_path.is_absolute():
                pose_path = path.parent / pose_path
            pose_path = pose_path.resolve()
            if not pose_path.is_file():
                raise FileNotFoundError("pose SDF is missing: %s" % pose_path)
        result[pair] = {
            "pdb_id": pdb_id,
            "variant": variant,
            "coordinate_frame": frame,
            "pose_sdf": None if pose_path is None else str(pose_path),
        }
    missing = expected - set(result)
    extra = set(result) - expected
    if missing or extra:
        raise ValueError(
            "pose manifest must contain all 38 fixed PIM1 variant rows; missing=%s extra=%s"
            % (sorted(missing), sorted(extra))
        )
    return path, result


def load_labels():
    if not COLDNESS_CSV.is_file():
        raise FileNotFoundError("fixed coldness label table is missing: %s" % COLDNESS_CSV)
    labels = {}
    with COLDNESS_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            pdb_id = str(row["pdb_id"]).strip().lower()
            if pdb_id not in PIM1_IDS:
                continue
            if int(row["target_group_id"]) != 1630:
                raise ValueError("fixed PIM1 ID %s has an unexpected target_group_id" % pdb_id)
            if pdb_id in labels:
                raise ValueError("duplicate fixed PIM1 label: %s" % pdb_id)
            labels[pdb_id] = float(row["y_true"])
    if set(labels) != set(PIM1_IDS):
        raise ValueError("coldness table does not contain exactly the fixed 19 PIM1 labels")
    return labels


def load_cached_test(test_manifest):
    doc = read(test_manifest)
    if doc.get("split") != "test" or doc.get("split_method") != "lp_pdbbind_official":
        raise ValueError("test manifest is not the sealed official LP-PDBBind test split")
    samples = list(doc.get("samples", ()))
    keys = [str(row["lmdb_key"]) for row in samples]
    labels = [float(row["label"]) for row in samples]
    if len(samples) != 4751 or len(set(keys)) != 4751:
        raise ValueError("fixed model test manifest must contain 4,751 unique samples")
    by_id = {}
    index_by_id = {}
    for index, row in enumerate(samples):
        pdb_id = str(row.get("pdb_id", row["lmdb_key"].split("_", 1)[0])).lower()
        if pdb_id in PIM1_IDS:
            if pdb_id in by_id:
                raise ValueError("duplicate PIM1 ID in fixed test manifest: %s" % pdb_id)
            by_id[pdb_id] = dict(row)
            index_by_id[pdb_id] = index
    expected_cached = set(PIM1_IDS) - {"4dtk"}
    if set(by_id) != expected_cached:
        raise ValueError(
            "fixed model PIM1 cache coverage changed: expected 18 cached IDs, missing=%s extra=%s"
            % (sorted(expected_cached - set(by_id)), sorted(set(by_id) - expected_cached))
        )
    return doc, samples, by_id, index_by_id, np.asarray(labels, dtype=np.float64)


def load_archived_predictions(path):
    with np.load(str(path), allow_pickle=False) as archive:
        keys = [norm_text(value) for value in archive["keys"]]
        labels = np.asarray(archive["labels"], dtype=np.float64)
        predictions = np.asarray(archive["predictions"], dtype=np.float64)
    if len(keys) != 4751 or len(set(keys)) != 4751:
        raise ValueError("archived fixed-model prediction keys are incomplete or duplicated")
    if labels.shape != predictions.shape or labels.shape != (len(keys),):
        raise ValueError("archived fixed-model prediction arrays have inconsistent shapes")
    result = {}
    for key, label, prediction in zip(keys, labels, predictions):
        if not np.isfinite(label) or not np.isfinite(prediction):
            raise ValueError("archived fixed-model prediction contains nonfinite values")
        result[key] = {"label": float(label), "prediction": float(prediction)}
    return result


def read_sdf_pose(path, source_molecule):
    supplier = Chem.SDMolSupplier(str(path), removeHs=True, sanitize=True)
    molecules = list(supplier)
    if len(molecules) != 1 or molecules[0] is None:
        raise ValueError("pose SDF must contain exactly one valid molecule: %s" % path)
    pose = molecules[0]
    if pose.GetNumConformers() != 1:
        raise ValueError("pose SDF must contain exactly one 3D conformer: %s" % path)
    if not pose.GetConformer().Is3D():
        raise ValueError("pose SDF conformer is not marked 3D: %s" % path)
    original = Chem.RemoveHs(Chem.Mol(source_molecule))
    if original.GetNumAtoms() != source_molecule.GetNumAtoms():
        raise ValueError("fixed PIM1 source ligand unexpectedly contains explicit hydrogens")
    # Cached 3D source molecules can retain chiral tags on atoms that are not
    # stereogenic. Clean those stale tags while preserving valid stereochemistry
    # before requiring a stereochemical graph match.
    Chem.AssignStereochemistry(original, cleanIt=True, force=True)
    Chem.AssignStereochemistry(pose, cleanIt=True, force=True)
    if pose.GetNumAtoms() != original.GetNumAtoms():
        raise ValueError(
            "pose/source ligand heavy-atom counts differ for %s: %d vs %d"
            % (path, pose.GetNumAtoms(), original.GetNumAtoms())
        )
    matches = pose.GetSubstructMatches(
        original, uniquify=False, useChirality=True, maxMatches=10000
    )
    if not matches:
        raise ValueError("pose ligand graph/stereochemistry differs from fixed source: %s" % path)
    # Isomorphism tuples are indexed by original query-atom order and contain
    # pose-atom indices. Choosing the lexical minimum makes symmetry handling
    # deterministic while preserving each atom's cached features.
    atom_map = min(tuple(int(index) for index in match) for match in matches)
    pose_coords = np.asarray(pose.GetConformer().GetPositions(), dtype=np.float64)
    if pose_coords.shape != (pose.GetNumAtoms(), 3) or not np.isfinite(pose_coords).all():
        raise ValueError("pose SDF contains invalid coordinates: %s" % path)
    mapped = pose_coords[np.asarray(atom_map, dtype=np.int64)]
    return mapped.astype(np.float32), {
        "atom_mapping_count": int(len(matches)),
        "source_to_pose_atom_index": [int(index) for index in atom_map],
        "source_heavy_atom_count": int(original.GetNumAtoms()),
        "pose_heavy_atom_count": int(pose.GetNumAtoms()),
        "atom_mapping_sha256": hashlib.sha256(
            np.asarray(atom_map, dtype="<i8").tobytes()
        ).hexdigest(),
    }


def _coordinate_hash(value):
    array = np.ascontiguousarray(np.asarray(value, dtype="<f4"))
    return hashlib.sha256(array.tobytes()).hexdigest()


def _require_same_array(name, rebuilt, cached, tolerance=0.0):
    left = np.asarray(rebuilt)
    right = np.asarray(cached)
    if left.shape != right.shape:
        raise ValueError("rebuilt native %s shape differs from original cache: %s vs %s" % (name, left.shape, right.shape))
    if tolerance == 0.0:
        same = np.array_equal(left, right)
    else:
        same = np.allclose(left, right, rtol=0.0, atol=tolerance)
    if not same:
        if left.dtype.kind in "fiu" and right.dtype.kind in "fiu":
            max_abs = float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))
            raise ValueError("rebuilt native %s differs from original cache (max abs %.9g)" % (name, max_abs))
        raise ValueError("rebuilt native %s differs from original cache" % name)


def compare_native_geometry(rebuilt, cached):
    for name in GEOMETRY_FIELDS:
        if name not in rebuilt or name not in cached:
            raise ValueError("native geometry field %s is missing" % name)
        _require_same_array(name, rebuilt[name], cached[name], tolerance=0.0)
    _require_same_array(
        "profile_ids", np.asarray(rebuilt["profile_ids"]),
        np.asarray(cached["profile_ids"]), tolerance=0.0,
    )


def compare_native_item(rebuilt, cached):
    compare_native_geometry(rebuilt, cached)
    for name in ("fullchain_esm", "fullchain_msa", "fullchain_nonpocket_mask", "molformer_molecule"):
        if name not in rebuilt or name not in cached:
            raise ValueError("native model input field %s is missing" % name)
        _require_same_array(name, rebuilt[name], cached[name], tolerance=0.0)
    if str(rebuilt["key"]) != str(cached["key"]):
        raise ValueError("rebuilt native test key differs from the original cache")
    if float(rebuilt["label"]) != float(cached["label"]):
        raise ValueError("rebuilt native label differs from the original cache")


def build_model_item(
    pdb_id,
    variant,
    target_row,
    context_row,
    target_record,
    context_record,
    sample_row,
    coords,
    occurrence_by_chain,
    profile_transaction,
    lineage,
):
    target_key = str(sample_row["lmdb_key"])
    context_id = "1xws" if variant == "crossdock" else pdb_id
    context_key = str(context_row["key"])
    ligand_features = dict(target_record["ligand_features"])
    native_coords = np.asarray(ligand_features.get("atom_coords"), dtype=np.float32)
    if native_coords.ndim != 2 or native_coords.shape[1] != 3 or native_coords.shape[0] == 0:
        raise ValueError("source ligand coordinates are invalid for %s" % pdb_id)
    if np.asarray(coords).shape != native_coords.shape or not np.isfinite(coords).all():
        raise ValueError("mapped pose coordinates do not match source atom order for %s" % pdb_id)
    ligand_features["atom_coords"] = np.ascontiguousarray(coords, dtype=np.float32)
    builder_item = {
        "protein_features": context_record["protein_features"],
        "ligand_features": ligand_features,
    }
    builder_sample = {
        # _build_complex uses this exact key to look up the chain occurrence.
        "lmdb_key": context_key,
        "pdb_id": context_id,
        "label": float(sample_row["label"]),
    }
    rebuilt = _build_complex(
        builder_item,
        builder_sample,
        "test",
        occurrence_by_chain,
        profile_transaction,
        float(lineage["pocket_radius"]),
        int(lineage["minimum_pocket_residues"]),
        int(lineage["maximum_pocket_residues"]),
        int(lineage["maximum_ligand_atoms"]),
    )

    # Retain the fixed protein language features from the selected receptor
    # context (the target itself for crystal/redock; 1xws for crossdock), and
    # retain the ligand's own frozen MoLFormer vector and affinity label.
    result = dict(context_row)
    result.update(rebuilt)
    result.pop("pocket_msa", None)  # all-chain collator inserts the original zero placeholder
    result["key"] = target_key
    result["pdb_id"] = pdb_id
    result["label"] = float(sample_row["label"])
    result["molformer_molecule"] = target_row["molformer_molecule"]

    chains = ordered_chain_items(context_record["protein_features"])
    if len(chains) != len(result["profile_ids"]):
        raise ValueError("rebuilt context chain count differs from cached full-chain embeddings")
    lengths = [len(chain["sequence"]) for _chain_id, chain in chains]
    if sum(lengths) != len(result["fullchain_esm"]) or len(result["fullchain_msa"]) != sum(lengths):
        raise ValueError("cached full-chain sequence features do not match receptor context")
    offsets = np.cumsum([0] + lengths[:-1]).astype(np.int64)
    nonpocket = np.ones((sum(lengths),), dtype=np.bool_)
    chain_index = np.asarray(rebuilt["pocket_chain_index"], dtype=np.int64)
    positions = np.asarray(rebuilt["pocket_sequence_position"], dtype=np.int64)
    if chain_index.shape != positions.shape:
        raise ValueError("rebuilt pocket chain/position indices differ")
    for chain_id, position in zip(chain_index, positions):
        if chain_id < 0 or chain_id >= len(lengths) or position < 0 or position >= lengths[int(chain_id)]:
            raise ValueError("rebuilt pocket-to-full-chain mapping is out of range")
        nonpocket[int(offsets[int(chain_id)] + position)] = False
    result["fullchain_nonpocket_mask"] = nonpocket
    if tuple(str(value) for value in result["profile_ids"]) != tuple(str(value) for value in context_row["profile_ids"]):
        raise ValueError("rebuilt MSA profile identity differs from receptor context")
    return result, {
        "context_pdb_id": context_id,
        "ligand_coordinate_sha256": _coordinate_hash(coords),
        "pocket_residue_count": int(len(rebuilt["pocket_aa"])),
        "ligand_atom_count": int(len(rebuilt["ligand_coords"])),
    }


def load_and_validate_fixed_model(device):
    summary_path = TRAIN_RUN / "summary.json"
    plan_path = TRAIN_RUN / "plan.json"
    checkpoint_path = TRAIN_RUN / "aligned_msa/best.pt"
    summary = read(summary_path)
    plan = read(plan_path)
    arm = summary["aligned_msa"]
    require(summary.get("status") == "single_model_training_complete", "fixed-model training is incomplete")
    require(summary.get("architecture_flags") == {
        "molecule_kv_enabled": True,
        "molecule_branch_enabled": False,
    }, "checkpoint is not the selected early-only K/V model")
    require(summary.get("test_manifest_read") is False and summary.get("test_used_for_selection") is False,
            "selected run accessed test data during training or selection")
    require(arm["checkpoint"]["path"] == str(checkpoint_path)
            and sha256(checkpoint_path) == arm["checkpoint"]["sha256"],
            "selected checkpoint identity differs from the training summary")
    require(arm["optimizer_steps"] == 20700 and arm["selected_variant"] == "ema",
            "selected checkpoint does not match the fixed training protocol")
    require(plan["molecule_cache_signature"] == summary["molecule_cache_signature"],
            "training plan and summary molecule-cache signatures differ")
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    validate_checkpoint(checkpoint, dict(
        plan,
        identity=identity(plan_path),
        molecule_cache_signature=summary["molecule_cache_signature"],
    ), version=EARLY_KV_VERSION)
    require(checkpoint.get("architecture_flags") == {
        "molecule_kv_enabled": True,
        "molecule_branch_enabled": False,
    }, "checkpoint architecture flags differ")
    model = FullChainMoLFormerEarlyKVV1(**checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model_before = _fingerprint(model)
    model.to(device).eval()
    return model, checkpoint, summary, plan, model_before, (summary_path, plan_path, checkpoint_path)


def score_blocks(model, data, config, collator, target_context, target_indices,
                 pose_coordinates, variant, sample_by_id, source_records,
                 occurrence_by_chain, profile_transaction, lineage,
                 label_mean, label_std, prebuilt_items=None):
    """Score only original test batches containing a PIM1 row, preserving batch layout."""
    target_index_to_id = {int(target_indices[pdb_id]): pdb_id for pdb_id in target_context}
    block_starts = sorted({(index // 6) * 6 for index in target_index_to_id})
    predictions = {}
    feature_metadata = {}
    device = torch.device("cuda:0")
    if config.amp_dtype != "bfloat16":
        raise ValueError("fixed test inference requires the archived bfloat16 autocast mode")
    with torch.inference_mode():
        for block_start in block_starts:
            block_end = min(block_start + 6, len(data))
            items = []
            candidate_ids = []
            for index in range(block_start, block_end):
                row = data[index]
                pdb_id = target_index_to_id.get(index)
                if pdb_id is None:
                    items.append(row)
                    continue
                if prebuilt_items is not None and pdb_id in prebuilt_items:
                    items.append(prebuilt_items[pdb_id])
                    candidate_ids.append(pdb_id)
                    feature_metadata[pdb_id] = {
                        "variant": variant,
                        "context_pdb_id": pdb_id,
                        "ligand_coordinate_sha256": _coordinate_hash(pose_coordinates[pdb_id]),
                        "pocket_residue_count": int(len(prebuilt_items[pdb_id]["pocket_aa"])),
                        "ligand_atom_count": int(len(prebuilt_items[pdb_id]["ligand_coords"])),
                    }
                    continue
                coords = pose_coordinates[pdb_id]
                target_row = target_context[pdb_id]
                context_id = "1xws" if variant == "crossdock" else pdb_id
                context_row = target_context[context_id]
                target_record = source_records[pdb_id]
                context_record = source_records[context_id]
                rebuilt, metadata = build_model_item(
                    pdb_id, variant, target_row, context_row, target_record,
                    context_record, sample_by_id[pdb_id], coords,
                    occurrence_by_chain, profile_transaction, lineage,
                )
                if variant == "crystal":
                    compare_native_item(rebuilt, row)
                items.append(rebuilt)
                candidate_ids.append(pdb_id)
                feature_metadata[pdb_id] = {"variant": variant, **metadata}

            batch = collator(items)
            moved = move_batch_to_device(without_affinity_labels(batch), device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                values = model(moved).prediction.float().reshape(-1)
            values = (
                values.detach().cpu().numpy().astype(np.float64)
                * float(label_std)
                + float(label_mean)
            )
            if values.shape != (len(items),) or not np.isfinite(values).all():
                raise ValueError("fixed model returned invalid pose predictions")
            batch_keys = [str(key) for key in batch["keys"]]
            for key, value in zip(batch_keys, values):
                pdb_id = key.split("_", 1)[0].lower()
                if pdb_id in candidate_ids:
                    predictions[pdb_id] = float(value)
    if set(predictions) != set(target_index_to_id.values()):
        raise ValueError("pose scoring did not return every cached PIM1 sample for %s" % variant)
    return predictions, feature_metadata


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pose-manifest", required=True, help="CSV with the fixed 38 redock/crossdock rows")
    parser.add_argument("--output", required=True, help="new output directory; it must not already exist")
    return parser.parse_args()


def main():
    args = parse_args()
    pose_manifest_path, pose_manifest = read_pose_manifest(args.pose_manifest)
    output_dir = Path(args.output).expanduser()
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError("pose scoring output already exists: %s" % output_dir)
    labels = load_labels()
    for pdb_id, label in labels.items():
        if not np.isfinite(label):
            raise ValueError("fixed test label is nonfinite for %s" % pdb_id)

    if not TEST_MANIFEST.is_file() or not ARCHIVED_PREDICTIONS.is_file():
        raise FileNotFoundError("fixed test manifest or archived predictions are missing")
    manifest, samples, sample_by_id, index_by_id, all_labels = load_cached_test(TEST_MANIFEST)
    for pdb_id in set(sample_by_id):
        if abs(float(sample_by_id[pdb_id]["label"]) - labels[pdb_id]) > 1.0e-3:
            raise ValueError("fixed model manifest label differs from coldness table for %s" % pdb_id)
    archived = load_archived_predictions(ARCHIVED_PREDICTIONS)
    for pdb_id, sample in sample_by_id.items():
        key = str(sample["lmdb_key"])
        if key not in archived:
            raise ValueError("archived fixed-model prediction is missing %s" % key)
        if abs(archived[key]["label"] - float(sample["label"])) > 1.0e-6:
            raise ValueError("archived test label differs from the sealed manifest for %s" % pdb_id)

    lineage = read(COMPLEX_LINEAGE)
    required_lineage = (
        "source_lmdb", "source_manifest", "sequence_manifest", "profile_lmdb",
        "pocket_radius", "minimum_pocket_residues", "maximum_pocket_residues",
        "maximum_ligand_atoms",
    )
    if any(name not in lineage for name in required_lineage):
        raise ValueError("original geometry cache lineage is incomplete")
    if (lineage["source_manifest_sha256"] != sha256(TEST_MANIFEST)
            or int(lineage["maximum_ligand_atoms"]) != 256
            or float(lineage["pocket_radius"]) != 10.0
            or int(lineage["minimum_pocket_residues"]) != 32
            or int(lineage["maximum_pocket_residues"]) != 160):
        raise ValueError("original geometry cache lineage differs from the sealed input protocol")
    sequence_manifest = read(lineage["sequence_manifest"])
    occurrence_by_chain = _occurrence_index(sequence_manifest)
    for path_name in ("source_lmdb", "profile_lmdb", "sequence_manifest"):
        if not Path(lineage[path_name]).exists():
            raise FileNotFoundError("lineage input is missing: %s" % lineage[path_name])

    cache = RandomMoleculeCache(MOLECULE_CACHE)
    training_cache = MoleculeCache(
        read(TRAIN_RUN / "plan.json")["feature_cache"],
        read(TRAIN_RUN / "summary.json")["molecule_cache_signature"],
    )
    if cache.meta["binding"]["encoder"]["base_encoder"] != training_cache.meta["binding"]["encoder"]:
        raise ValueError("test and training MoLFormer vectors use different base encoders")
    data = OriginalTestDataset(ROOT, TEST_MANIFEST, cache)
    if tuple(data.keys) != tuple(row["lmdb_key"] for row in samples) or not np.array_equal(data.labels, all_labels):
        raise ValueError("fixed test dataset order or labels differ from the sealed manifest")
    data.coverage()

    source_env = open_lmdb(lineage["source_lmdb"])
    profile_env = open_lmdb(lineage["profile_lmdb"])
    source_records = {}
    sample_by_key = {str(row["lmdb_key"]): row for row in samples}
    try:
        with source_env.begin(write=False) as source_txn:
            for pdb_id in PIM1_IDS:
                if pdb_id not in sample_by_id:
                    continue
                key = str(sample_by_id[pdb_id]["lmdb_key"])
                raw = source_txn.get(key.encode("utf-8"))
                if raw is None:
                    raise KeyError("fixed source LMDB is missing %s" % key)
                source_records[pdb_id] = pickle.loads(bytes(raw))
        if "1xws" not in source_records:
            raise ValueError("1xws source record is required for crossdock context")
        with profile_env.begin(write=False) as profile_txn:
            pose_coordinates = {"crystal": {}, "redock": {}, "crossdock": {}}
            mapping_provenance = {"redock": {}, "crossdock": {}}
            for pdb_id in PIM1_IDS:
                if pdb_id not in sample_by_id:
                    continue
                ligand_features = source_records[pdb_id]["ligand_features"]
                native = np.asarray(ligand_features["atom_coords"], dtype=np.float32)
                molecule = ligand_features["mol"]
                if molecule.GetNumAtoms() != native.shape[0]:
                    raise ValueError("cached ligand atom order/count differs for %s" % pdb_id)
                pose_coordinates["crystal"][pdb_id] = native
                for variant in VARIANTS:
                    manifest_row = pose_manifest[(pdb_id, variant)]
                    path = manifest_row["pose_sdf"]
                    coords, mapping = read_sdf_pose(path, molecule)
                    pose_coordinates[variant][pdb_id] = coords
                    mapping_provenance[variant][pdb_id] = {
                        **mapping,
                        "pose_sdf": path,
                        "pose_sdf_sha256": sha256(path),
                        "coordinate_frame": manifest_row["coordinate_frame"],
                    }

            # Rebuild native features from the original source LMDB and the
            # exact sequence/profile lineage. The collator uses an all-zero
            # legacy pocket-MSA placeholder, so this builder's profile field is
            # discarded exactly as in the fixed model test path.
            collator = MoLFormerCollator()
            native_probe = {}
            for pdb_id in PIM1_IDS:
                if pdb_id not in sample_by_id:
                    continue
                row = data[index_by_id[pdb_id]]
                sample = sample_by_id[pdb_id]
                rebuilt, _metadata = build_model_item(
                    pdb_id, "crystal", row, row, source_records[pdb_id],
                    source_records[pdb_id], sample, pose_coordinates["crystal"][pdb_id],
                    occurrence_by_chain, profile_txn, lineage,
                )
                compare_native_item(rebuilt, row)
                native_probe[pdb_id] = rebuilt

            physical_gpu = os.environ.get("GPU_ID", PHYSICAL_GPU)
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            require(physical_gpu == PHYSICAL_GPU and visible == PHYSICAL_GPU,
                    "CUDA_VISIBLE_DEVICES and GPU_ID must both be 7")
            require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                    "physical GPU 7 must be the only visible CUDA device")
            torch.cuda.init()
            torch.cuda.set_device(0)
            torch.empty(1, device="cuda:0")
            torch.cuda.synchronize()

            model, checkpoint, training_summary, plan, model_before, identities = load_and_validate_fixed_model(
                torch.device("cuda:0")
            )
            config = MoLFormerBranchConfig(**checkpoint["config"])
            require(int(config.evaluation_batch_size) == 6,
                    "fixed test evaluation batch size must remain 6")
            model_kwargs = {
                "model": model,
                "data": data,
                "config": config,
                "collator": collator,
                "target_context": {
                    pdb_id: data[index_by_id[pdb_id]]
                    for pdb_id in PIM1_IDS if pdb_id in sample_by_id
                },
                "target_indices": index_by_id,
                "pose_coordinates": pose_coordinates["crystal"],
                "variant": "crystal",
                "sample_by_id": sample_by_id,
                "source_records": source_records,
                "occurrence_by_chain": occurrence_by_chain,
                "profile_transaction": profile_txn,
                "lineage": lineage,
                "label_mean": float(checkpoint["label_mean"]),
                "label_std": float(checkpoint["label_std"]),
                "prebuilt_items": native_probe,
            }
            crystal_predictions, crystal_features = score_blocks(**model_kwargs)

            regression = []
            for pdb_id in PIM1_IDS:
                if pdb_id == "4dtk":
                    regression.append({
                        "pdb_id": pdb_id,
                        "status": "no_fixed_model_test_cache_or_archived_prediction",
                        "archived_prediction": None,
                        "crystal_prediction": None,
                        "absolute_difference": None,
                    })
                    continue
                key = str(sample_by_id[pdb_id]["lmdb_key"])
                reference = archived[key]["prediction"]
                actual = crystal_predictions[pdb_id]
                difference = abs(actual - reference)
                regression.append({
                    "pdb_id": pdb_id,
                    "status": "pass" if difference <= REGRESSION_TOLERANCE else "fail",
                    "archived_prediction": reference,
                    "crystal_prediction": actual,
                    "absolute_difference": difference,
                    "tolerance": REGRESSION_TOLERANCE,
                })
            regression_failures = [row for row in regression if row["status"] == "fail"]

            output_dir.mkdir(parents=True, exist_ok=False)
            write(output_dir / "regression_preflight.json", {
                "status": "pass" if not regression_failures else "fail",
                "cohort_ids": list(PIM1_IDS),
                "cohort_count": len(PIM1_IDS),
                "cached_model_count": len(sample_by_id),
                "archived_regression_count": sum(row["status"] == "pass" for row in regression),
                "missing_archived_ids": [row["pdb_id"] for row in regression if row["status"].startswith("no_")],
                "tolerance": REGRESSION_TOLERANCE,
                "rows": regression,
            })
            if regression_failures:
                raise ValueError(
                    "native pose regression exceeded 1e-4 for %s; redock/crossdock scoring was stopped"
                    % [row["pdb_id"] for row in regression_failures]
                )

            prediction_rows = []
            variants = {"crystal": crystal_predictions}
            feature_metadata = {"crystal": crystal_features}
            for variant in VARIANTS:
                current_kwargs = dict(model_kwargs)
                current_kwargs.update(
                    pose_coordinates=pose_coordinates[variant],
                    variant=variant,
                    prebuilt_items=None,
                )
                predictions, metadata = score_blocks(**current_kwargs)
                variants[variant] = predictions
                feature_metadata[variant] = metadata

            for variant in ("crystal",) + VARIANTS:
                predictions = variants[variant]
                for pdb_id in PIM1_IDS:
                    sample = sample_by_id.get(pdb_id)
                    key = None if sample is None else str(sample["lmdb_key"])
                    archived_value = None if key is None else archived[key]["prediction"]
                    prediction = predictions.get(pdb_id)
                    status = "scored" if prediction is not None else "not_in_fixed_model_test_cache"
                    prediction_rows.append({
                        "pdb_id": pdb_id,
                        "variant": variant,
                        "y_true": labels[pdb_id],
                        "prediction": prediction,
                        "archived_crystal_prediction": archived_value,
                        "delta_from_archived_crystal": None if prediction is None or archived_value is None else prediction - archived_value,
                        "status": status,
                        "pose_sdf": None if variant == "crystal" or pose_manifest[(pdb_id, variant)]["pose_sdf"] is None else pose_manifest[(pdb_id, variant)]["pose_sdf"],
                        "coordinate_frame": "native" if variant == "crystal" else pose_manifest[(pdb_id, variant)]["coordinate_frame"],
                    })

            with (output_dir / "pose_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
                columns = list(prediction_rows[0])
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                writer.writerows(prediction_rows)

            metrics = {}
            for variant in ("crystal",) + VARIANTS:
                scored = [row for row in prediction_rows if row["variant"] == variant and row["prediction"] is not None]
                y = np.asarray([row["y_true"] for row in scored], dtype=np.float64)
                p = np.asarray([row["prediction"] for row in scored], dtype=np.float64)
                metrics[variant] = {
                    "status": "complete" if len(scored) == len(PIM1_IDS) else "incomplete_fixed_19_cohort",
                    "cohort_count": len(PIM1_IDS),
                    "scored_count": len(scored),
                    "missing_ids": [row["pdb_id"] for row in prediction_rows if row["variant"] == variant and row["prediction"] is None],
                    "metrics_on_scored_rows_only": affinity_metrics(y, p) if len(scored) >= 2 else None,
                }

            if _fingerprint(model) != model_before:
                raise ValueError("fixed checkpoint parameters changed during inference")
            file_identities = {name: identity(path) for name, path in zip(
                ("training_summary", "training_plan", "checkpoint"), identities
            )}
            summary = {
                "status": "pose_scoring_complete_with_incomplete_19_sample_cohort",
                "version": "lp-pdbbind-early-kv-pose-scoring-v1",
                "fixed_model_version": EARLY_KV_VERSION,
                "cohort_ids": list(PIM1_IDS),
                "cohort_count": len(PIM1_IDS),
                "test_used_for_selection": False,
                "optimizer_steps": 0,
                "training_summary": file_identities["training_summary"],
                "training_plan": file_identities["training_plan"],
                "checkpoint": file_identities["checkpoint"],
                "test_manifest": identity(TEST_MANIFEST),
                "archived_predictions": identity(ARCHIVED_PREDICTIONS),
                "pose_manifest": identity(pose_manifest_path),
                "pose_manifest_rows": len(pose_manifest),
                "geometry_cache_lineage": identity(COMPLEX_LINEAGE),
                "regression_preflight": identity(output_dir / "regression_preflight.json"),
                "regression_tolerance": REGRESSION_TOLERANCE,
                "regression_pass_count": sum(row["status"] == "pass" for row in regression),
                "regression_missing_ids": [row["pdb_id"] for row in regression if row["status"].startswith("no_")],
                "explicit_missing_sample_note": "4dtk is retained in the 19-ID cohort but is absent from the fixed model test manifest, source LMDB, and archived prediction file; no score is emitted for it.",
                "metrics": metrics,
                "feature_rebuild_provenance": {
                    variant: feature_metadata[variant] for variant in feature_metadata
                },
                "atom_mapping_provenance": mapping_provenance,
                "pose_predictions_csv": str(output_dir / "pose_predictions.csv"),
                "physical_gpu": PHYSICAL_GPU,
                "device_name": torch.cuda.get_device_name(0),
                "model_state_unchanged": True,
                "labels_passed_to_model": False,
                "full_cohort_metrics_claimed": False,
            }
            write(output_dir / "summary.json", summary)
            print(json.dumps(summary, sort_keys=True, indent=2), flush=True)
            return 0
    finally:
        profile_env.close()
        source_env.close()
        data.close()


if __name__ == "__main__":
    raise SystemExit(main())
