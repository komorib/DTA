#!/usr/bin/env python3
"""Capture learned pair-pooling weights for the preselected 1AQ7 complex."""

import csv
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = ROOT / ".codex_runtime/fullchain-molformer-early-kv-v1-20261112"
TRAIN_RUN = ROOT / ".codex_runtime/molformer-early-kv-gpu7-20261112_222241-63318"
TEST_MANIFEST = ROOT / "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/test_manifest.json"
MOLECULE_CACHE = ROOT / ".codex_runtime/random-molformer-coldstart-gpu7-20261110_085516-83204/molformer_cache"
TEST_EVALUATION_SUMMARY = ROOT / ".codex_runtime/early-kv-full-model-test-gpu7-20261117/summary.json"
OUTPUT = Path(__file__).resolve().parent / "results/structure_readout_1aq7"
TARGET_KEY = "1aq7_protein"
GPU_ID = os.environ.get("GPU_ID", "7")

if not SNAPSHOT.is_dir():
    raise FileNotFoundError("fixed-model source snapshot is missing: %s" % SNAPSHOT)
sys.path.insert(0, str(SNAPSHOT))

from dta.lp_pdbbind_fullchain_molformer_early_kv_v1 import VERSION  # noqa: E402
from dta.lp_pdbbind_fullchain_molformer_early_kv_v1.model import (  # noqa: E402
    FullChainMoLFormerEarlyKVV1,
)
from dta.lp_pdbbind_fullchain_molformer_branch_v1.common import (  # noqa: E402
    check_identity, digest, identity, read, require, write,
)
from dta.lp_pdbbind_fullchain_molformer_branch_v1.dataset import (  # noqa: E402
    MoLFormerCollator,
)
from dta.lp_pdbbind_fullchain_molformer_branch_v1.training import (  # noqa: E402
    validate_checkpoint,
)
from dta.lp_pdbbind_original_molformer_test_v1.dataset import (  # noqa: E402
    OriginalTestDataset, without_affinity_labels,
)
from dta.lp_pdbbind_random_molformer_v1.molecules import (  # noqa: E402
    RandomMoleculeCache,
)
from dta.msa_pocket_expert_v9.dataset import move_batch_to_device  # noqa: E402
from dta.lp_pdbbind_fullchain_esm_msa_cross_v1.run_training import (  # noqa: E402
    _fingerprint,
)


def capture_pair_indices(module, arguments):
    evolutionary, batch = arguments
    valid = (batch["contact_mask"]
             & batch["pocket_mask"][:, :, None]
             & batch["ligand_mask"][:, None, :])
    flat_distance = torch.where(
        valid,
        batch["residue_ligand_distance"],
        torch.full_like(batch["residue_ligand_distance"], float("inf")),
    ).reshape(valid.shape[0], -1)
    token_count = min(int(module.token_count), flat_distance.shape[1])
    token_distance, flat_index = torch.topk(
        flat_distance, k=token_count, dim=1, largest=False, sorted=True,
    )
    token_mask = torch.isfinite(token_distance)
    absent = ~token_mask.any(dim=1)
    if absent.any():
        token_mask = token_mask.clone()
        token_mask[absent, 0] = True
    module._case_study_pair_state = {
        "flat_index": flat_index.detach().cpu(),
        "token_mask": token_mask.detach().cpu(),
        "pocket_count": int(batch["pocket_mask"].shape[1]),
        "ligand_count": int(batch["ligand_mask"].shape[1]),
    }


def capture_score_weights(pair_pool):
    def hook(_module, _arguments, output):
        state = getattr(pair_pool, "_case_study_pair_state", None)
        require(state is not None, "pair indices were not captured before the score layer")
        logits = output.squeeze(-1)
        token_mask = state["token_mask"].to(device=logits.device)
        logits = logits.masked_fill(~token_mask, -1.0e4)
        # Keep the readout in FP32 so the saved values are representable by NumPy
        # and the normalization check is not limited by autocast BF16 rounding.
        state["weights"] = torch.softmax(logits, dim=1).float().detach().cpu()
    return hook


def create_pair_figure(item, residue_rows, output_path):
    pocket_coords = np.asarray(item["pocket_coords"], dtype=float)
    ligand_coords = np.asarray(item["ligand_coords"], dtype=float)
    residue_weights = np.asarray([row["pooling_weight"] for row in residue_rows], dtype=float)
    fig = plt.figure(figsize=(8.4, 6.5), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    sizes = 24.0 + 420.0 * np.sqrt(residue_weights / max(residue_weights.max(), 1e-12))
    cloud = ax.scatter(
        pocket_coords[:, 0], pocket_coords[:, 1], pocket_coords[:, 2],
        c=residue_weights, s=sizes, cmap="magma", vmin=0.0,
        vmax=max(float(residue_weights.max()), 1e-8), alpha=0.95,
        edgecolors="black", linewidths=0.25,
    )
    edges = np.asarray(item["bond_edges"], dtype=np.int64)
    for edge_index in range(edges.shape[1]):
        left, right = int(edges[0, edge_index]), int(edges[1, edge_index])
        points = ligand_coords[[left, right]]
        ax.plot(points[:, 0], points[:, 1], points[:, 2],
                color="#252525", linewidth=1.4, alpha=0.85)
    ax.scatter(ligand_coords[:, 0], ligand_coords[:, 1], ligand_coords[:, 2],
               color="#63b3d1", s=18, edgecolors="#202020", linewidths=0.35,
               label="Ligand atoms")
    top = sorted(residue_rows, key=lambda row: (-row["pooling_weight"], row["residue_index"]))[:5]
    for row in top:
        i = int(row["residue_index"])
        ax.text(pocket_coords[i, 0], pocket_coords[i, 1], pocket_coords[i, 2],
                "c%d:%d" % (row["chain_index"] + 1, row["sequence_position"]),
                fontsize=7.0, color="black")
    colorbar = fig.colorbar(cloud, ax=ax, pad=0.08, shrink=0.72)
    colorbar.set_label("Summed pair-pooling weight")
    ax.set_title("Learned residue–ligand pair pooling for 1AQ7")
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    ax.set_zlabel("z (Å)")
    ax.legend(loc="upper right")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    require(not OUTPUT.exists(), "case-study output already exists: %s" % OUTPUT)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    require(visible == GPU_ID, "CUDA_VISIBLE_DEVICES must equal GPU_ID=%s" % GPU_ID)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "only the requested physical GPU must be visible")
    torch.cuda.init()
    torch.cuda.set_device(0)

    summary_path = TRAIN_RUN / "summary.json"
    plan_path = TRAIN_RUN / "plan.json"
    checkpoint_path = TRAIN_RUN / "aligned_msa/best.pt"
    train_summary = read(summary_path)
    check_identity(train_summary["plan"])
    check_identity(train_summary["candidate_sources"])
    test_evaluation_identity = identity(TEST_EVALUATION_SUMMARY)
    test_summary = read(TEST_EVALUATION_SUMMARY)
    check_identity(test_summary["test_manifest"])
    plan = read(plan_path)
    arm = train_summary["aligned_msa"]
    require(train_summary["status"] == "single_model_training_complete"
            and train_summary["architecture_flags"] == {
                "molecule_kv_enabled": True, "molecule_branch_enabled": False,
            }
            and not train_summary["test_manifest_read"]
            and not train_summary["test_used_for_selection"],
            "training summary is not the frozen full early-fusion run")
    require(arm["checkpoint"]["path"] == str(checkpoint_path)
            and digest(checkpoint_path) == arm["checkpoint"]["sha256"],
            "selected checkpoint identity differs from training summary")
    require(test_summary.get("status") == "fixed_early_kv_full_model_test_complete"
            and test_summary.get("checkpoint") == arm["checkpoint"]
            and Path(test_summary.get("test_manifest", {}).get("path", "")).resolve()
            == TEST_MANIFEST.resolve()
            and test_summary.get("test_manifest", {}).get("sha256") == digest(TEST_MANIFEST)
            and test_summary.get("molecule_cache_signature")
            == read(MOLECULE_CACHE / "metadata.json").get("signature")
            and test_summary.get("test_count") == 4751
            and not test_summary.get("labels_passed_to_model")
            and not test_summary.get("test_used_for_selection"),
            "readout inputs differ from the completed fixed-checkpoint test evaluation")
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    validate_checkpoint(checkpoint, dict(
        plan, identity=identity(plan_path),
        molecule_cache_signature=train_summary["molecule_cache_signature"],
    ), version=VERSION)
    require(checkpoint.get("architecture_flags") == {
        "molecule_kv_enabled": True, "molecule_branch_enabled": False,
    }, "checkpoint architecture flags differ")
    model = FullChainMoLFormerEarlyKVV1(**checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    state_before = _fingerprint(model)
    model.to("cuda:0").eval()

    manifest = read(TEST_MANIFEST)
    require(manifest.get("split") == "test" and any(
        row["lmdb_key"] == TARGET_KEY for row in manifest["samples"]
    ), "the preselected target key is absent from the fixed test manifest")
    molecules = RandomMoleculeCache(MOLECULE_CACHE)
    data = OriginalTestDataset(ROOT, TEST_MANIFEST, molecules)
    index = data.keys.index(TARGET_KEY)
    item = data[index]
    batch = MoLFormerCollator()([item])
    batch = without_affinity_labels(batch)
    batch = move_batch_to_device(batch, torch.device("cuda:0"))

    pair_pool = model.pair_token_pool
    pair_pool._case_study_pair_state = None
    pair_hook = pair_pool.register_forward_pre_hook(capture_pair_indices)
    score_hook = pair_pool.score.register_forward_hook(capture_score_weights(pair_pool))
    try:
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model(batch)
        captured = pair_pool._case_study_pair_state
        require(captured is not None and "weights" in captured,
                "the fixed model did not execute the expected pair-token pooling path")
        require(_fingerprint(model) == state_before,
                "model parameters changed during fixed-checkpoint inference")
    finally:
        pair_hook.remove()
        score_hook.remove()
        data.close()

    flat_index = captured["flat_index"][0].numpy().astype(np.int64)
    token_mask = captured["token_mask"][0].numpy().astype(bool)
    weights = captured["weights"][0].numpy().astype(np.float64)
    pocket_count = int(np.asarray(item["pocket_coords"]).shape[0])
    ligand_count = int(np.asarray(item["ligand_coords"]).shape[0])
    residue_index = flat_index // ligand_count
    ligand_index = flat_index % ligand_count
    valid_positions = np.flatnonzero(token_mask)
    pair_weights = weights[valid_positions]
    require(np.isfinite(pair_weights).all() and np.isclose(pair_weights.sum(), 1.0, atol=1e-5),
            "captured valid pair weights do not sum to one")
    pair_mass = np.bincount(
        residue_index[valid_positions], weights=pair_weights, minlength=pocket_count,
    ).astype(np.float64)
    if pair_mass.sum() > 0:
        pair_mass /= pair_mass.sum()

    chain_index = np.asarray(item["pocket_chain_index"], dtype=np.int64)
    sequence_position = np.asarray(item["pocket_sequence_position"], dtype=np.int64)
    residue_rows = []
    for i in range(pocket_count):
        residue_rows.append({
            "pdb_id": "1aq7",
            "residue_index": i,
            "chain_index": int(chain_index[i]),
            "sequence_position": int(sequence_position[i]) + 1,
            "amino_acid_index": int(np.asarray(item["pocket_aa"])[i]),
            "x": float(item["pocket_coords"][i][0]),
            "y": float(item["pocket_coords"][i][1]),
            "z": float(item["pocket_coords"][i][2]),
            "selected_pair_count": int(np.sum(residue_index[valid_positions] == i)),
            "pooling_weight": float(pair_mass[i]),
        })
    pair_rows = []
    atomic_numbers = np.asarray(item["ligand_categorical"][:, 0], dtype=np.int64)
    distances = np.asarray(item["residue_ligand_distance"], dtype=float)
    for rank, position in enumerate(valid_positions, start=1):
        r, a = int(residue_index[position]), int(ligand_index[position])
        pair_rows.append({
            "rank_by_distance": rank,
            "residue_index": r,
            "chain_index": int(chain_index[r]),
            "sequence_position": int(sequence_position[r]) + 1,
            "ligand_atom_index": a,
            "ligand_atomic_number": int(atomic_numbers[a]),
            "distance_angstrom": float(distances[r, a]),
            "pooling_weight": float(weights[position]),
        })

    OUTPUT.mkdir(parents=True, exist_ok=False)
    for name, rows in (("residue_weights.csv", residue_rows),
                       ("selected_pair_weights.csv", pair_rows)):
        with (OUTPUT / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    create_pair_figure(item, residue_rows, OUTPUT / "figure_4b.png")
    top_residues = sorted(residue_rows, key=lambda row: (-row["pooling_weight"], row["residue_index"]))[:5]
    result = {
        "status": "fixed_checkpoint_pair_pooling_readout_captured",
        "version": VERSION,
        "pdb_id": "1aq7",
        "key": TARGET_KEY,
        "checkpoint": identity(checkpoint_path),
        "training_summary": identity(summary_path),
        "test_evaluation_summary": test_evaluation_identity,
        "test_molecule_cache": identity(MOLECULE_CACHE / "metadata.json"),
        "test_molecule_cache_signature": test_summary["molecule_cache_signature"],
        "test_manifest": identity(TEST_MANIFEST),
        "test_labels_passed_to_model": False,
        "optimizer_steps": 0,
        "model_state_unchanged": True,
        "hooked_module": "pair_token_pool.score",
        "captured_weight_definition": "softmax of the model's masked scalar pair-pooling logits",
        "pair_candidate_selection": "the model's original distance top-k over valid residue-ligand pairs",
        "candidate_pair_count": int(len(pair_rows)),
        "weight_sum_over_candidates": float(sum(row["pooling_weight"] for row in pair_rows)),
        "residue_weight_aggregation": "sum selected residue-atom pair weights by pocket residue, then normalize to sum one",
        "top_five_residues": top_residues,
        "prediction_normalized_output": float(output.prediction.detach().float().cpu().reshape(-1)[0]),
        "outputs": {name: str(OUTPUT / name) for name in (
            "residue_weights.csv", "selected_pair_weights.csv", "figure_4b.png",
        )},
    }
    write(OUTPUT / "summary.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
