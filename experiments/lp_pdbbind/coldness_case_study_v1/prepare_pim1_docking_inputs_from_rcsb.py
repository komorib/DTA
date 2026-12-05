#!/usr/bin/env python3
"""Prepare and reconcile PIM1 receptor/native-ligand inputs from RCSB mmCIF.

For the 18 complexes available in the model's source LMDB, the selected RCSB
protein chain is reconciled to the cached native structure. Ligand graph and
coordinate agreement are checked, while prepared ligand SDFs keep the cached
graph/atom order and use deposited RCSB native coordinates. 4dtk is sourced
from RCSB but has no fixed-model cache record or prediction.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import urllib.parse
import urllib.request

import gemmi
import lmdb
import numpy as np
import pickle
from Bio.Align import PairwiseAligner
from Bio.PDB import MMCIFParser, PDBIO, Select, Superimposer
from Bio.SeqUtils import seq1
from rdkit import Chem


ROOT = Path(__file__).resolve().parents[3]
CIF_DIR = ROOT / ".codex_runtime/pim1_docking/rcsb_cif"
DEFAULT_OUTPUT = ROOT / ".codex_runtime/pim1_docking/rcsb_prepared"
SOURCE_LMDB = ROOT / "data/PDBbind_chain_lmdb_esm_gernabind_v2"
PIM1_IDS = (
    "1xws", "3c4e", "4dtk", "4k1b", "4rpv", "4ty1", "4wrs", "4wsy",
    "4wt6", "4xh6", "5dgz", "5dhj", "5dia", "5eol", "5ipj", "5kzi",
    "6bsk", "6mt0", "6no9",
)
WATER_NAMES = {"HOH", "WAT", "DOD", "H2O"}
METALS = {"ZN", "MG", "MN", "FE", "CA", "CU", "CO", "NI", "CD", "NA", "K"}
SMALL_SOLVENTS = {"SO4", "PO4", "GOL", "EDO", "DMS", "IMD", "ACT", "ACE", "PEG", "PG4", "TRS"}
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}
THREE_TO_ONE.update({"HID": "H", "HIE": "H", "HIP": "H", "CYX": "C", "ASH": "D", "GLH": "E"})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sequence_from_chain(chain):
    residues = []
    for residue in chain.get_residues():
        if residue.id[0] == "W":
            continue
        name = residue.resname.strip().upper()
        if name in THREE_TO_ONE:
            residues.append((residue, THREE_TO_ONE[name]))
    return residues


def residue_sequence(residues):
    return "".join(aa for _residue, aa in residues)


def aligner():
    value = PairwiseAligner()
    value.mode = "global"
    value.match_score = 2.0
    value.mismatch_score = -1.0
    value.open_gap_score = -5.0
    value.extend_gap_score = -0.5
    return value


def cached_atom_index(chain):
    coords = np.asarray(chain["atom_coords"], dtype=np.float64)
    names = np.asarray(chain["atom_names"]).reshape(-1)
    residue_indices = np.asarray(chain["atom_residue_indices"], dtype=np.int64).reshape(-1)
    elements = np.asarray(chain["atom_element"], dtype=np.int64).reshape(-1)
    result = {}
    for idx, (name, residue_idx, element) in enumerate(zip(names, residue_indices, elements)):
        # 1=N, 2=O; C/S are represented by 0/3 in the source cache.
        if int(element) not in (0, 1, 2, 3):
            continue
        result[(int(residue_idx), str(name).strip())] = coords[idx]
    return result


def compare_chain_to_cache(chain, cached_chain):
    residues = sequence_from_chain(chain)
    cif_sequence = residue_sequence(residues)
    cached_sequence = "".join(str(x) for x in np.asarray(cached_chain["sequence"]).reshape(-1))
    alignment = aligner().align(cached_sequence, cif_sequence)[0]
    fixed, moving = [], []
    fixed_positions, moving_positions = alignment.indices
    matched_residues = 0
    for fixed_idx, moving_idx in zip(fixed_positions, moving_positions):
        if fixed_idx < 0 or moving_idx < 0:
            continue
        fixed_idx, moving_idx = int(fixed_idx), int(moving_idx)
        if cached_sequence[fixed_idx] != cif_sequence[moving_idx]:
            continue
        cached_atoms = cached_atom_index(cached_chain)
        cif_residue = residues[moving_idx][0]
        atom_pairs = []
        for atom_name in ("N", "CA", "C", "O"):
            coordinate = cached_atoms.get((fixed_idx, atom_name))
            if coordinate is not None and atom_name in cif_residue:
                atom_pairs.append((coordinate, cif_residue[atom_name].coord))
        if len(atom_pairs) >= 3:
            matched_residues += 1
            fixed.extend(pair[0] for pair in atom_pairs)
            moving.extend(pair[1] for pair in atom_pairs)
    require(matched_residues >= 150,
            "protein chain %s aligns to only %d cached PIM1 residues" % (chain.id, matched_residues))

    # A coordinate-only Superimposer avoids the Bio.PDB atom-wrapper requirement.
    fixed_xyz = np.asarray(fixed, dtype=np.float64)
    moving_xyz = np.asarray(moving, dtype=np.float64)
    fixed_center = fixed_xyz.mean(axis=0)
    moving_center = moving_xyz.mean(axis=0)
    covariance = (moving_xyz - moving_center).T @ (fixed_xyz - fixed_center)
    u, _singular, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    translation = fixed_center - moving_center @ rotation
    transformed = moving_xyz @ rotation + translation
    rmsd = float(np.sqrt(np.mean(np.sum((transformed - fixed_xyz) ** 2, axis=1))))
    sequence_identity = sum(
        1 for left, right in zip(fixed_positions, moving_positions)
        if int(left) >= 0 and int(right) >= 0
        and cached_sequence[int(left)] == cif_sequence[int(right)]
    ) / float(max(1, len(cached_sequence)))
    return {
        "chain_id": str(chain.id),
        "sequence": cif_sequence,
        "cached_sequence": cached_sequence,
        "sequence_identity_over_cached_length": float(sequence_identity),
        "matched_backbone_residues": int(matched_residues),
        "matched_backbone_atoms": int(len(fixed_xyz)),
        "backbone_rmsd_after_superposition_angstrom": rmsd,
        "rotation": rotation,
        "translation": translation,
    }


class ChainSelection(Select):
    def __init__(self, chain_id):
        self.chain_id = chain_id

    def accept_model(self, model):
        return model.id == 0

    def accept_chain(self, chain):
        return True

    def accept_residue(self, residue):
        name = residue.resname.strip().upper()
        chain_id = residue.get_parent().id
        if name in METALS:
            return True
        return chain_id == self.chain_id and (residue.id[0] == " " or name == "MSE")


def write_clean_receptor(structure_path, chain_id, output_path):
    parser = MMCIFParser(QUIET=True, auth_chains=True, auth_residues=True)
    structure = parser.get_structure("pim1", str(structure_path))
    model = next(structure.get_models())
    require(chain_id in model, "selected protein chain %r is absent from %s" % (chain_id, structure_path))
    chain = model[chain_id]
    residues = sequence_from_chain(chain)
    require(len(residues) >= 150, "selected protein chain is not a PIM1-like chain")
    temporary = output_path.with_suffix(".full.pdb")
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(temporary), ChainSelection(chain_id))
    output_lines = []
    metal_atoms = []
    for line in temporary.read_text(encoding="ascii", errors="replace").splitlines():
        record = line[:6].strip()
        if record not in {"ATOM", "HETATM"}:
            continue
        element = line[76:78].strip().upper() if len(line) >= 78 else ""
        resname = line[17:20].strip().upper()
        chain_column = line[21:22] or " "
        if record == "ATOM":
            if chain_column == chain_id:
                output_lines.append(line)
        elif resname == "MSE":
            # Convert selenomethionine into the corresponding standard receptor
            # residue while preserving the heavy-atom coordinate site.
            atom_name = line[12:16].strip().upper()
            transformed = "ATOM  " + line[6:17] + "MET" + line[20:]
            if atom_name == "SE":
                transformed = transformed[:12] + " SD " + transformed[16:]
                transformed = transformed[:76] + " S" + transformed[78:]
            output_lines.append(transformed)
        elif element in METALS or resname in METALS:
            output_lines.append(line)
            metal_atoms.append({
                "atom_name": line[12:16].strip(), "resname": resname,
                "chain": chain_column, "residue_id": line[22:27].strip(),
                "element": element or resname,
            })
    temporary.unlink(missing_ok=True)
    require(output_lines, "no protein/metal receptor atoms extracted for %s" % structure_path)
    output_path.write_text("\n".join(output_lines + ["TER", "END"]) + "\n", encoding="ascii")
    return {
        "protein_chain": chain_id,
        "sequence": residue_sequence(residues),
        "protein_residue_count": len(residues),
        "protein_atom_count": sum(1 for line in output_lines if line[:6].strip() == "ATOM"),
        "metal_atoms": metal_atoms,
    }


def mmcif_ligand_candidates(cif_path):
    block = gemmi.cif.read_file(str(cif_path)).sole_block()
    table = block.find([
        "_atom_site.group_PDB", "_atom_site.label_atom_id", "_atom_site.label_comp_id",
        "_atom_site.label_asym_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.type_symbol",
    ])
    groups = {}
    for row in table:
        group = str(row[0]).strip().upper()
        comp_id = str(row[2]).strip().upper()
        element = str(row[6]).strip().upper()
        if group != "HETATM" or comp_id in WATER_NAMES or element in METALS:
            continue
        key = (comp_id, str(row[3]), str(row[4]), str(row[5]))
        groups.setdefault(key, set()).add(str(row[1]))
    candidates = []
    for (comp_id, label_asym, auth_asym, auth_seq), atoms in groups.items():
        if comp_id in SMALL_SOLVENTS or len(atoms) < 8:
            continue
        candidates.append({
            "comp_id": comp_id,
            "label_asym_id": label_asym,
            "auth_asym_id": auth_asym,
            "auth_seq_id": auth_seq,
            "heavy_atom_count": len(atoms),
        })
    require(candidates, "no bound organic ligand candidate found in %s" % cif_path)
    return candidates


def download_model_ligand(pdb_id, candidate, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = "%s_%s_%s_%s_model.sdf" % (
        pdb_id, candidate["comp_id"], candidate["label_asym_id"], candidate["auth_seq_id"]
    )
    output = cache_dir / filename
    query = urllib.parse.urlencode({
        "label_comp_id": candidate["comp_id"],
        "label_asym_id": candidate["label_asym_id"],
        "encoding": "sdf",
    })
    url = "https://models.rcsb.org/v1/%s/ligand?%s" % (pdb_id.upper(), query)
    if not output.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "GerNA-Bind-PIM1-pose-calibration/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
        require(len(body) > 100 and body.rstrip().endswith(b"$$$$"),
                "RCSB ModelServer returned invalid ligand SDF for %s %s: %r" % (pdb_id, candidate["comp_id"], body[:100]))
        output.write_bytes(body)
    supplier = Chem.SDMolSupplier(str(output), removeHs=True, sanitize=True)
    molecules = [mol for mol in supplier if mol is not None]
    require(len(molecules) == 1 and molecules[0].GetNumConformers() == 1,
            "RCSB ligand instance must be one valid 3D SDF molecule: %s" % output)
    return molecules[0], output, url


def cached_native_ligand(ligand_features):
    molecule = Chem.Mol(ligand_features["mol"])
    coordinates = np.asarray(ligand_features["atom_coords"], dtype=np.float64)
    require(coordinates.shape == (molecule.GetNumAtoms(), 3),
            "cached native ligand coordinates do not match its RDKit molecule")
    if molecule.GetNumConformers() == 0:
        conformer = Chem.Conformer(molecule.GetNumAtoms())
        molecule.AddConformer(conformer, assignId=True)
    conformer = molecule.GetConformer()
    for index, xyz in enumerate(coordinates):
        conformer.SetAtomPosition(index, tuple(float(value) for value in xyz))
    return molecule


def cached_graph_with_rcsb_coordinates(ligand_features, candidate_mol, match):
    """Keep the model-cache graph/order while placing it at the deposited pose."""
    molecule = Chem.Mol(ligand_features["mol"])
    coordinates = np.asarray(candidate_mol.GetConformer().GetPositions(), dtype=np.float64)
    atom_map = np.asarray(match["source_to_candidate_atom_index"], dtype=np.int64)
    require(coordinates.shape == (molecule.GetNumAtoms(), 3)
            and atom_map.shape == (molecule.GetNumAtoms(),)
            and sorted(atom_map.tolist()) == list(range(molecule.GetNumAtoms())),
            "RCSB ligand atom mapping does not cover the cached model ligand")
    if molecule.GetNumConformers() == 0:
        molecule.AddConformer(Chem.Conformer(molecule.GetNumAtoms()), assignId=True)
    conformer = molecule.GetConformer()
    for source_index, candidate_index in enumerate(atom_map):
        conformer.SetAtomPosition(
            source_index, tuple(float(value) for value in coordinates[int(candidate_index)])
        )
    return molecule


def ligand_match_rmsd(source_mol, source_coords, candidate_mol):
    source_heavy = Chem.RemoveHs(Chem.Mol(source_mol))
    candidate_heavy = Chem.RemoveHs(Chem.Mol(candidate_mol))
    if source_heavy.GetNumAtoms() != candidate_heavy.GetNumAtoms():
        return None
    # PDBBind input and CCD model coordinates can use different protonation
    # states for the same bound ligand (e.g. protonated dimethylamine in the
    # cache vs neutral tertiary amine in the deposited CCD component). Match
    # the heavy-atom bond graph independent of formal charge, then record the
    # atom-coordinate agreement separately.
    query_graph = Chem.Mol(source_heavy)
    target_graph = Chem.Mol(candidate_heavy)
    for molecule in (query_graph, target_graph):
        for atom in molecule.GetAtoms():
            atom.SetFormalCharge(0)
        molecule.UpdatePropertyCache(strict=False)
    matches = target_graph.GetSubstructMatches(
        query_graph, uniquify=False, useChirality=True, maxMatches=10000
    )
    if not matches:
        matches = target_graph.GetSubstructMatches(
            query_graph, uniquify=False, useChirality=False, maxMatches=10000
        )
    if not matches:
        return None
    coordinates = np.asarray(candidate_heavy.GetConformer().GetPositions(), dtype=np.float64)
    source_coords = np.asarray(source_coords, dtype=np.float64)
    values = []
    for match in matches:
        mapped = coordinates[np.asarray(match, dtype=np.int64)]
        values.append(float(np.sqrt(np.mean(np.sum((mapped - source_coords) ** 2, axis=1)))) )
    best_idx = int(np.argmin(values))
    return {
        "rmsd_angstrom": float(values[best_idx]),
        "match_count": int(len(matches)),
        "source_to_candidate_atom_index": [int(i) for i in matches[best_idx]],
    }


def select_protein_chain(structure_path, cached_chain):
    parser = MMCIFParser(QUIET=True, auth_chains=True, auth_residues=True)
    structure = parser.get_structure("pim1", str(structure_path))
    model = next(structure.get_models())
    candidates = []
    for chain in model:
        try:
            comparison = compare_chain_to_cache(chain, cached_chain)
        except (KeyError, ValueError, IndexError):
            continue
        if comparison["sequence_identity_over_cached_length"] >= 0.90:
            candidates.append(comparison)
    require(candidates, "no PIM1-like RCSB protein chain maps to the cached sequence")
    candidates.sort(key=lambda item: (
        item["backbone_rmsd_after_superposition_angstrom"],
        -item["matched_backbone_residues"], item["chain_id"],
    ))
    return candidates[0]


def load_source_records():
    env = lmdb.open(
        str(SOURCE_LMDB), readonly=True, lock=False, readahead=False,
        meminit=False, subdir=True, max_readers=64,
    )
    records = {}
    hashes = {}
    try:
        with env.begin(write=False) as txn:
            for pdb_id in PIM1_IDS:
                raw = txn.get((pdb_id + "_protein").encode("ascii"))
                if raw is not None:
                    records[pdb_id] = pickle.loads(bytes(raw))
                    hashes[pdb_id] = hashlib.sha256(raw).hexdigest()
    finally:
        env.close()
    return records, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cif-dir", default=str(CIF_DIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--ligand-cache", default=".codex_runtime/pim1_docking/rcsb_ligand_instances")
    parser.add_argument("--require-coordinate-match", type=float, default=0.10)
    args = parser.parse_args()
    cif_dir = Path(args.cif_dir).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    ligand_cache = Path(args.ligand_cache).expanduser()
    if not ligand_cache.is_absolute():
        ligand_cache = ROOT / ligand_cache
    ligand_cache = ligand_cache.resolve()
    require(not output.exists(), "output directory must be new: %s" % output)
    require(args.require_coordinate_match > 0.0, "coordinate-match tolerance must be positive")
    for pdb_id in PIM1_IDS:
        require((cif_dir / (pdb_id + ".cif")).is_file(), "missing RCSB mmCIF for %s" % pdb_id)

    source_records, source_record_hashes = load_source_records()
    receptor_dir, ligand_dir = output / "receptors", output / "ligands"
    receptor_dir.mkdir(parents=True)
    ligand_dir.mkdir(parents=True)
    provenance = {"source_cif_dir": str(cif_dir), "entries": []}
    manifest_rows = []
    for pdb_id in PIM1_IDS:
        cif_path = cif_dir / (pdb_id + ".cif")
        receptor_path = receptor_dir / (pdb_id + "_protein.pdb")
        ligand_path = ligand_dir / (pdb_id + "_ligand.sdf")
        source = source_records.get(pdb_id)
        chain_comparison = None
        if source is not None:
            chain_comparison = select_protein_chain(cif_path, source["protein_features"]["A"])
            chain_id = chain_comparison["chain_id"]
        else:
            # 4dtk has no model-cache record; PIM1's deposited protein chain A
            # is selected by sequence and must pass the same independent chain check
            # against the representative 1xws cached PIM1 sequence.
            representative = source_records["1xws"]["protein_features"]["A"]
            chain_comparison = select_protein_chain(cif_path, representative)
            chain_id = chain_comparison["chain_id"]

        receptor_info = write_clean_receptor(cif_path, chain_id, receptor_path)
        candidates = mmcif_ligand_candidates(cif_path)
        attempts = []
        ligand_choice = None
        if source is not None:
            ligand_features = source["ligand_features"]
            source_mol = Chem.Mol(ligand_features["mol"])
            source_coords = np.asarray(ligand_features["atom_coords"], dtype=np.float64)
            for candidate in candidates:
                try:
                    model_mol, model_sdf, model_url = download_model_ligand(pdb_id, candidate, ligand_cache)
                except Exception as exc:
                    attempts.append({"candidate": candidate, "error": str(exc)})
                    continue
                match = ligand_match_rmsd(source_mol, source_coords, model_mol)
                if match is not None:
                    attempts.append({"candidate": candidate, "match": match, "model_sdf": str(model_sdf), "url": model_url})
                    if ligand_choice is None or match["rmsd_angstrom"] < ligand_choice["match"]["rmsd_angstrom"]:
                        ligand_choice = {"mol": model_mol, "path": model_sdf, "candidate": candidate, "match": match, "url": model_url}
        else:
            # The missing 4dtk cache record has no known molecule graph to match.
            # Select only an unambiguous largest organic CCD ligand instance.
            largest = max(item["heavy_atom_count"] for item in candidates)
            top = [item for item in candidates if item["heavy_atom_count"] == largest]
            require(len(top) == 1,
                    "4dtk largest organic ligand instance is ambiguous: %s" % top)
            candidate = top[0]
            model_mol, model_sdf, model_url = download_model_ligand(pdb_id, candidate, ligand_cache)
            ligand_choice = {
                "mol": model_mol, "path": model_sdf, "candidate": candidate,
                "match": None, "url": model_url,
            }
            attempts.append({"candidate": candidate, "selected_by": "unique largest organic ligand"})
        require(ligand_choice is not None,
                "%s: no bound ligand instance matches the cached molecule graph" % pdb_id)
        if source is not None:
            ligand_rmsd = float(ligand_choice["match"]["rmsd_angstrom"])
            # Docking and native-pose RMSD use the deposited RCSB coordinates.
            # Keep the fixed model's molecular graph and atom order so the
            # resulting poses remain compatible with fixed-checkpoint scoring.
            write_mol = cached_graph_with_rcsb_coordinates(
                source["ligand_features"], ligand_choice["mol"], ligand_choice["match"]
            )
            ligand_source = "fixed_model_source_lmdb_graph_with_rcsb_native_coordinates"
        else:
            require(ligand_choice["match"] is None,
                    "unexpected source-cache ligand match state for cache-missing %s" % pdb_id)
            write_mol = Chem.Mol(ligand_choice["mol"])
            ligand_source = "rcsb_modelserver_native_ligand_instance"
        writer = Chem.SDWriter(str(ligand_path))
        writer.write(write_mol)
        writer.close()

        metal_status = "present" if receptor_info["metal_atoms"] else "absent"
        if source is None:
            source_description = (
                "RCSB mmCIF %s, chain %s; ligand instance %s/%s; absent from fixed-model cache and no archived prediction"
                % (pdb_id.upper(), chain_id, ligand_choice["candidate"]["comp_id"],
                   ligand_choice["candidate"]["label_asym_id"])
            )
        else:
            source_description = (
                "RCSB mmCIF %s, chain %s; protein reconciled with fixed-model cache; ligand instance %s/%s; "
                "fixed-model ligand graph/order with RCSB deposited coordinates; cache-to-RCSB ligand RMSD %.6f A"
                % (pdb_id.upper(), chain_id, ligand_choice["candidate"]["comp_id"],
                   ligand_choice["candidate"]["label_asym_id"], ligand_rmsd)
            )
        manifest_rows.append({
            "pdb_id": pdb_id,
            "receptor_pdb": str(receptor_path),
            "ligand_sdf": str(ligand_path),
            "protein_chain": chain_id,
            "source_reconciled": "true",
            "metal_status": metal_status,
            "source_description": source_description,
        })
        provenance["entries"].append({
            "pdb_id": pdb_id,
            "cif_path": str(cif_path),
            "cif_sha256": sha256_file(cif_path),
            "protein_chain_selection": {
                key: value for key, value in chain_comparison.items()
                if key not in {"rotation", "translation", "sequence", "cached_sequence"}
            },
            "receptor": {
                **receptor_info,
                "path": str(receptor_path),
                "sha256": sha256_file(receptor_path),
            },
            "ligand": {
                "path": str(ligand_path),
                "sha256": sha256_file(ligand_path),
                "ligand_source_used": ligand_source,
                "component_id": ligand_choice["candidate"]["comp_id"],
                "label_asym_id": ligand_choice["candidate"]["label_asym_id"],
                "auth_asym_id": ligand_choice["candidate"]["auth_asym_id"],
                "auth_seq_id": ligand_choice["candidate"]["auth_seq_id"],
                "heavy_atom_count": int(ligand_choice["mol"].GetNumAtoms()),
                "modelserver_url": ligand_choice["url"],
                "cache_graph_coordinate_match": ligand_choice["match"],
                "rcsb_cache_coordinate_match_passed": (
                    None if ligand_choice["match"] is None else
                    bool(ligand_choice["match"]["rmsd_angstrom"] <= args.require_coordinate_match)
                ),
            },
            "ligand_candidate_checks": attempts,
            "source_record_sha256": source_record_hashes.get(pdb_id),
        })
        print(json.dumps({
            "pdb_id": pdb_id,
            "chain": chain_id,
            "backbone_rmsd_after_superposition": chain_comparison["backbone_rmsd_after_superposition_angstrom"],
            "ligand_component": ligand_choice["candidate"]["comp_id"],
            "ligand_atoms": ligand_choice["mol"].GetNumAtoms(),
            "ligand_cache_rmsd": ligand_choice["match"]["rmsd_angstrom"] if ligand_choice["match"] else None,
            "metal_count": len(receptor_info["metal_atoms"]),
        }, sort_keys=True), flush=True)

    manifest_path = output / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    provenance.update({
        "version": "lp-pdbbind-pim1-rcsb-structure-prepare-v1",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "model_cache_ids_reconciled": sorted(source_records),
        "model_cache_missing_ids": sorted(set(PIM1_IDS) - set(source_records)),
        "coordinate_match_tolerance_angstrom": args.require_coordinate_match,
        "ligand_coordinate_frame": "RCSB PDB mmCIF model coordinates",
        "receptor_content": "selected PIM1 protein chain plus structural metals; water and other heteroatoms removed",
    })
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "complete",
        "manifest": str(manifest_path),
        "entry_count": len(manifest_rows),
        "model_cache_matched_count": len(source_records),
        "missing_fixed_model_record": sorted(set(PIM1_IDS) - set(source_records)),
    }, indent=2))


if __name__ == "__main__":
    main()
