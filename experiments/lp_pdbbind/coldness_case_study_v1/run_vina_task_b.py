#!/usr/bin/env python3
"""Run the fixed PIM1 Vina pose-calibration protocol (Task B).

The input manifest must point to original/reconciled structures. Cache exports
from the model LMDB are rejected unless the manifest explicitly records that
each receptor and native ligand was compared with the original structure,
including the structural-metal check.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser, Superimposer
from Bio.SeqUtils import seq1
from rdkit import Chem
from spyrmsd import molecule as spy_molecule
from spyrmsd import rmsd as spy_rmsd


PIM1_IDS = (
    "1xws", "3c4e", "4dtk", "4k1b", "4rpv", "4ty1", "4wrs", "4wsy",
    "4wt6", "4xh6", "5dgz", "5dhj", "5dia", "5eol", "5ipj", "5kzi",
    "6bsk", "6mt0", "6no9",
)
BOX_CENTER_1XWS = np.asarray([-18.46, -37.06, 0.14], dtype=np.float64)
BOX_SIZE = (20.0, 20.0, 20.1)
EXHAUSTIVENESS = 32
NUM_MODES = 9
SEED = 20261001
PH = 7.4
BACKBONE_ATOMS = ("N", "CA", "C", "O")
METALS = {"ZN", "MG", "MN", "FE", "CA", "CU", "CO", "NI", "CD", "NA", "K"}
WATER_NAMES = {"HOH", "WAT", "DOD", "H2O"}
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}
TRUE_VALUES = {"1", "true", "yes", "y"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("Object of type %s is not JSON serializable" % type(value).__name__)


def version_of(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def run_capture(command):
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    return {"returncode": result.returncode, "output": result.stdout.strip()}


def truthy(value):
    return str(value or "").strip().lower() in TRUE_VALUES


def resolve_input_path(value, manifest_dir, field, pdb_id):
    path = Path(str(value or "").strip())
    require(str(value or "").strip(), "%s: manifest field %s is empty" % (pdb_id, field))
    if not path.is_absolute():
        path = manifest_dir / path
    path = path.resolve()
    require(path.is_file(), "%s: %s file does not exist: %s" % (pdb_id, field, path))
    return path


def load_manifest(path):
    path = Path(path).resolve()
    require(path.is_file(), "manifest does not exist: %s" % path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required_columns = {
            "pdb_id", "receptor_pdb", "ligand_sdf", "protein_chain",
            "source_reconciled", "metal_status",
        }
        fields = set(reader.fieldnames or [])
        missing_columns = sorted(required_columns - fields)
        require(not missing_columns,
                "manifest is missing required columns: %s" % ", ".join(missing_columns))
        rows = list(reader)

    by_id = {}
    for row in rows:
        pdb_id = str(row.get("pdb_id", "")).strip().lower()
        require(re.fullmatch(r"[a-z0-9]{4}", pdb_id) is not None,
                "invalid four-character pdb_id in manifest: %r" % row.get("pdb_id"))
        require(pdb_id not in by_id, "duplicate pdb_id in manifest: %s" % pdb_id)
        by_id[pdb_id] = row

    expected, actual = set(PIM1_IDS), set(by_id)
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    require(not missing and not extra,
            "manifest must contain exactly the 19 fixed PIM1 IDs; missing=%s; extra=%s"
            % (missing or "none", extra or "none"))

    manifest_dir = path.parent
    inputs = {}
    for pdb_id in PIM1_IDS:
        row = by_id[pdb_id]
        require(truthy(row.get("source_reconciled")),
                "%s: source_reconciled must be true after comparison with the original structure"
                % pdb_id)
        metal_status = str(row.get("metal_status", "")).strip().lower()
        require(metal_status in {"present", "absent"},
                "%s: metal_status must explicitly be present or absent after original-structure review"
                % pdb_id)
        chain_id = str(row.get("protein_chain", "")).strip()
        require(chain_id, "%s: protein_chain is required for backbone alignment" % pdb_id)
        if chain_id in {".", "-", "blank"}:
            chain_id = " "
        inputs[pdb_id] = {
            "pdb_id": pdb_id,
            "receptor_pdb": resolve_input_path(row.get("receptor_pdb"), manifest_dir,
                                                "receptor_pdb", pdb_id),
            "ligand_sdf": resolve_input_path(row.get("ligand_sdf"), manifest_dir,
                                              "ligand_sdf", pdb_id),
            "protein_chain": chain_id,
            "source_reconciled": True,
            "metal_status": metal_status,
            "source_description": str(row.get("source_description", "")).strip(),
        }
    return path, by_id, inputs


def selected_chain(path, chain_id):
    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("pdb", str(path))
    except Exception as exc:
        raise ValueError("cannot parse receptor PDB %s: %s" % (path, exc))
    models = list(structure.get_models())
    require(len(models) == 1, "%s: receptor PDB must contain exactly one model" % path)
    model = models[0]
    require(chain_id in model, "%s: protein_chain %r not found" % (path, chain_id.strip()))
    chain = model[chain_id]
    residues = []
    for residue in chain.get_residues():
        if residue.id[0] != " ":
            continue
        one = THREE_TO_ONE.get(residue.resname.strip().upper())
        if one is not None:
            residues.append((residue, one))
    require(len(residues) >= 20, "%s: selected chain has fewer than 20 standard amino acids" % path)
    return structure, chain, residues


def backbone_alignment(reference, moving):
    ref_structure, _, ref_residues = selected_chain(
        reference["receptor_pdb"], reference["protein_chain"])
    mov_structure, _, mov_residues = selected_chain(
        moving["receptor_pdb"], moving["protein_chain"])
    ref_seq = "".join(one for _, one in ref_residues)
    mov_seq = "".join(one for _, one in mov_residues)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    alignment = aligner.align(ref_seq, mov_seq)[0]
    fixed_atoms, moving_atoms = [], []
    matched_residue_count = 0
    ref_indices, mov_indices = alignment.indices
    for ref_idx, mov_idx in zip(ref_indices, mov_indices):
        if ref_idx < 0 or mov_idx < 0:
            continue
        ref_residue, ref_aa = ref_residues[int(ref_idx)]
        mov_residue, mov_aa = mov_residues[int(mov_idx)]
        if ref_aa != mov_aa:
            continue
        atom_pairs = []
        for atom_name in BACKBONE_ATOMS:
            if atom_name in ref_residue and atom_name in mov_residue:
                atom_pairs.append((ref_residue[atom_name], mov_residue[atom_name]))
        if len(atom_pairs) < 3:
            continue
        matched_residue_count += 1
        fixed_atoms.extend(pair[0] for pair in atom_pairs)
        moving_atoms.extend(pair[1] for pair in atom_pairs)

    require(len(fixed_atoms) >= 80 and matched_residue_count >= 20,
            "%s: insufficient identical backbone atom correspondences to align to 1XWS"
            % moving["pdb_id"])
    superimposer = Superimposer()
    superimposer.set_atoms(fixed_atoms, moving_atoms)
    rotation, translation = superimposer.rotran
    return {
        "rotation": np.asarray(rotation, dtype=np.float64),
        "translation": np.asarray(translation, dtype=np.float64),
        "backbone_rmsd": float(superimposer.rms),
        "matched_residue_count": int(matched_residue_count),
        "matched_backbone_atom_count": int(len(fixed_atoms)),
        "reference_sequence": ref_seq,
        "moving_sequence": mov_seq,
    }


def atom_element_from_pdb_line(line):
    element = line[76:78].strip().upper() if len(line) >= 78 else ""
    if element:
        return element
    resname = line[17:20].strip().upper()
    if resname in METALS:
        return resname
    return ""


def atom_identity(line):
    return (line[12:16].strip(), line[17:20].strip(), line[21:22],
            line[22:26], line[26:27])


def choose_altloc_lines(lines):
    groups = {}
    passthrough = []
    for line in lines:
        record = line[:6].strip()
        if record not in {"ATOM", "HETATM"}:
            continue
        key = (record,) + atom_identity(line)
        altloc = line[16:17].strip()
        try:
            occupancy = float(line[54:60].strip() or 0.0)
        except ValueError:
            occupancy = 0.0
        rank = (1 if not altloc else 0, occupancy, 1 if altloc == "A" else 0,
                altloc)
        current = groups.get(key)
        if current is None or rank > current[0]:
            groups[key] = (rank, line)
    return [value[1] for value in groups.values()]


def cleaned_receptor(input_row, output_path):
    raw_lines = input_row["receptor_pdb"].read_text(encoding="ascii", errors="replace").splitlines()
    atom_lines = choose_altloc_lines(raw_lines)
    protein_lines, metal_lines = [], []
    for line in atom_lines:
        record = line[:6].strip()
        name = line[12:16].strip().upper()
        element = atom_element_from_pdb_line(line)
        if element in {"H", "D"}:
            continue
        if record == "ATOM":
            chain_id = line[21:22] or " "
            if chain_id == input_row["protein_chain"]:
                protein_lines.append(line)
        elif record == "HETATM":
            resname = line[17:20].strip().upper()
            if resname in WATER_NAMES:
                continue
            if element in METALS:
                metal_lines.append(line)

    require(protein_lines, "%s: no protein ATOM records for selected chain"
            % input_row["pdb_id"])
    expected_metal = input_row["metal_status"] == "present"
    require(bool(metal_lines) == expected_metal,
            "%s: manifest metal_status=%s disagrees with receptor PDB (found %d metal atoms)"
            % (input_row["pdb_id"], input_row["metal_status"], len(metal_lines)))
    output_path.write_text("\n".join(protein_lines + metal_lines + ["TER", "END"]) + "\n",
                           encoding="ascii")
    return {
        "protein_atom_count": len(protein_lines),
        "metal_atom_count": len(metal_lines),
        "metal_atoms": [
            {"name": line[12:16].strip(), "resname": line[17:20].strip(),
             "chain": line[21:22], "residue_number": line[22:27].strip(),
             "element": atom_element_from_pdb_line(line)}
            for line in metal_lines
        ],
    }


def load_single_sdf(path, pdb_id):
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
    mols = [mol for mol in supplier if mol is not None]
    require(len(mols) == 1, "%s: ligand SDF must contain exactly one valid molecule; got %d"
            % (pdb_id, len(mols)))
    mol = mols[0]
    require(mol.GetNumConformers() == 1,
            "%s: native ligand SDF must contain exactly one 3D conformer" % pdb_id)
    coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
    require(coords.shape == (mol.GetNumAtoms(), 3) and np.isfinite(coords).all(),
            "%s: native ligand SDF has invalid coordinates" % pdb_id)
    require(np.linalg.matrix_rank(coords - coords.mean(axis=0)) >= 2,
            "%s: ligand coordinates appear to be 2D or degenerate" % pdb_id)
    return mol


def write_molecule(mol, path):
    writer = Chem.SDWriter(str(path))
    require(writer is not None, "cannot open SDF for writing: %s" % path)
    writer.write(mol)
    writer.close()


def transform_molecule(mol, rotation, translation):
    result = Chem.Mol(mol)
    conformer = result.GetConformer()
    positions = np.asarray(conformer.GetPositions(), dtype=np.float64)
    transformed = positions @ rotation + translation
    for index, xyz in enumerate(transformed):
        conformer.SetAtomPosition(index, tuple(float(value) for value in xyz))
    return result


def add_explicit_hydrogens(mol, path):
    hydrogenated = Chem.AddHs(Chem.Mol(mol), addCoords=True)
    heavy_count = mol.GetNumAtoms()
    original = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
    after = np.asarray(hydrogenated.GetConformer().GetPositions(), dtype=np.float64)[:heavy_count]
    require(np.allclose(original, after, rtol=0.0, atol=1e-6),
            "adding ligand hydrogens changed heavy-atom crystal coordinates")
    write_molecule(hydrogenated, path)
    return hydrogenated


def run_checked(command, log_path=None):
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    if log_path is not None:
        log_path.write_text(result.stdout, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError("command failed (%d): %s\n%s" %
                           (result.returncode, " ".join(map(str, command)), result.stdout[-5000:]))
    return result.stdout


def parse_pdbqt_metal_ids(path):
    ids = set()
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        if line[:6].strip() not in {"ATOM", "HETATM"}:
            continue
        element = line[76:78].strip().upper() if len(line) >= 78 else ""
        atom_type = line.split()[-1].upper() if line.split() else ""
        if element in METALS or atom_type in METALS:
            ids.add((line[12:16].strip(), line[17:20].strip(), line[21:22], line[22:27].strip()))
    return ids


def parse_vina_affinity(path):
    pattern = re.compile(r"^REMARK VINA RESULT:\s*(-?\d+(?:\.\d+)?)", re.MULTILINE)
    match = pattern.search(path.read_text(encoding="ascii", errors="replace"))
    require(match is not None, "Vina output contains no top-pose affinity: %s" % path)
    return float(match.group(1))


def first_pose_sdf(all_poses_path, top1_path, pdb_id):
    supplier = Chem.SDMolSupplier(str(all_poses_path), removeHs=False, sanitize=True)
    mols = [mol for mol in supplier if mol is not None]
    require(mols, "%s: Meeko produced no parseable Vina poses" % pdb_id)
    write_molecule(mols[0], top1_path)
    return len(mols)


def symmetry_rmsd(native, pose, pdb_id, pose_name):
    native_heavy = Chem.RemoveHs(Chem.Mol(native), sanitize=True)
    pose_heavy = Chem.RemoveHs(Chem.Mol(pose), sanitize=True)
    require(native_heavy.GetNumAtoms() == pose_heavy.GetNumAtoms(),
            "%s %s pose heavy-atom count differs from native ligand" % (pdb_id, pose_name))
    native_graph = spy_molecule.Molecule.from_rdkit(native_heavy)
    pose_graph = spy_molecule.Molecule.from_rdkit(pose_heavy)
    try:
        value = spy_rmsd.rmsdwrapper(
            native_graph, pose_graph, symmetry=True, center=False,
            minimize=False, strip=False,
        )[0]
    except Exception as exc:
        raise ValueError("%s %s symmetry RMSD failed: %s" % (pdb_id, pose_name, exc))
    require(math.isfinite(float(value)), "%s %s RMSD is nonfinite" % (pdb_id, pose_name))
    return float(value)


def validate_tools(args):
    names = {
        "vina": args.vina,
        "mk_prepare_ligand.py": args.mk_prepare_ligand,
        "mk_prepare_receptor.py": args.mk_prepare_receptor,
        "mk_export.py": args.mk_export,
        "pdb2pqr": args.pdb2pqr,
    }
    resolved = {}
    missing = []
    for name, value in names.items():
        path = shutil.which(value) if os.path.sep not in value else value
        if not path or not Path(path).is_file():
            missing.append("%s (%s)" % (name, value))
        else:
            resolved[name] = str(Path(path).resolve())
    require(not missing, "missing required CPU tools: %s" % ", ".join(missing))
    vina_version = run_capture([resolved["vina"], "--version"])
    require(vina_version["returncode"] == 0,
            "could not read Vina version: %s" % vina_version["output"])
    pqr_version = run_capture([resolved["pdb2pqr"], "--version"])
    require(pqr_version["returncode"] == 0,
            "could not read PDB2PQR version: %s" % pqr_version["output"])
    return {
        "paths": resolved,
        "vina_version_output": vina_version["output"],
        "pdb2pqr_version_output": pqr_version["output"],
        "python_packages": {
            "meeko": version_of("meeko"),
            "vina": version_of("vina"),
            "rdkit": version_of("rdkit"),
            "spyrmsd": version_of("spyrmsd"),
            "biopython": version_of("biopython"),
        },
    }


def clean_pqr_for_vina(pqr_path, output_path, expected_metals):
    lines = pqr_path.read_text(encoding="ascii", errors="replace").splitlines()
    atom_lines = [line for line in lines if line[:6].strip() in {"ATOM", "HETATM"}]
    require(atom_lines, "PDB2PQR produced no atom records: %s" % pqr_path)
    observed_metals = set()
    for line in atom_lines:
        element = line[76:78].strip().upper() if len(line) >= 78 else ""
        resname = line[17:20].strip().upper()
        if element in METALS or resname in METALS:
            observed_metals.add((line[12:16].strip(), resname, line[21:22], line[22:27].strip()))
    missing_metals = expected_metals - observed_metals
    require(not missing_metals,
            "PDB2PQR removed/changed structural metal atom records: %s" % sorted(missing_metals))
    output_path.write_text("\n".join(atom_lines + ["END"]) + "\n", encoding="ascii")


def prepare_receptor(input_row, cleaned_pdb, output_pqr, output_pdbqt, tools, work_dir):
    original_metal_ids = set()
    for line in cleaned_pdb.read_text(encoding="ascii", errors="replace").splitlines():
        if line[:6].strip() != "HETATM":
            continue
        if atom_element_from_pdb_line(line) in METALS:
            original_metal_ids.add((line[12:16].strip(), line[17:20].strip().upper(),
                                    line[21:22], line[22:27].strip()))
    pqr_log = work_dir / "pdb2pqr.log"
    command = [
        tools["paths"]["pdb2pqr"], "--ff=AMBER", "--titration-state-method=propka",
        "--with-ph", str(PH), "--drop-water", "--keep-chain", "--nodebump", "--noopt",
        str(cleaned_pdb), str(output_pqr),
    ]
    run_checked(command, pqr_log)
    if original_metal_ids:
        pqr_clean = work_dir / "receptor_ph7.4_clean.pqr"
        clean_pqr_for_vina(output_pqr, pqr_clean, original_metal_ids)
    else:
        pqr_clean = output_pqr
    meeko_log = work_dir / "mk_prepare_receptor.log"
    command = [
        sys.executable,
        str(Path(__file__).with_name("prepare_pqr_receptor_meeko.py")),
        "--pdb-id", input_row["pdb_id"],
        "--pqr", str(pqr_clean),
        "--pdbqt", str(output_pdbqt),
    ]
    run_checked(command, meeko_log)
    require(output_pdbqt.is_file() and output_pdbqt.stat().st_size > 0,
            "%s: Meeko did not create receptor PDBQT" % input_row["pdb_id"])
    if original_metal_ids:
        prepared_ids = parse_pdbqt_metal_ids(output_pdbqt)
        require(original_metal_ids <= prepared_ids,
                "%s: Meeko dropped structural metal atoms from receptor PDBQT; missing=%s"
                % (input_row["pdb_id"], sorted(original_metal_ids - prepared_ids)))


def prepare_ligand(input_sdf, output_pdbqt, tools, work_dir, label):
    prepared_sdf = work_dir / (label + "_explicit_h.sdf")
    mol = load_single_sdf(input_sdf, label)
    add_explicit_hydrogens(mol, prepared_sdf)
    log_path = work_dir / (label + "_mk_prepare_ligand.log")
    command = [
        tools["paths"]["mk_prepare_ligand.py"], "-i", str(prepared_sdf),
        "-o", str(output_pdbqt), "--add_index_map",
    ]
    run_checked(command, log_path)
    require(output_pdbqt.is_file() and output_pdbqt.stat().st_size > 0,
            "%s: Meeko did not create ligand PDBQT" % label)
    return mol, prepared_sdf


def vina_run(args, tools, receptor_pdbqt, ligand_pdbqt, output_pdbqt, log_path,
             center, cwd):
    command = [
        tools["paths"]["vina"], "--receptor", str(receptor_pdbqt),
        "--ligand", str(ligand_pdbqt),
        "--center_x", "%.4f" % float(center[0]),
        "--center_y", "%.4f" % float(center[1]),
        "--center_z", "%.4f" % float(center[2]),
        "--size_x", "%.4f" % BOX_SIZE[0],
        "--size_y", "%.4f" % BOX_SIZE[1],
        "--size_z", "%.4f" % BOX_SIZE[2],
        "--exhaustiveness", str(EXHAUSTIVENESS),
        "--num_modes", str(NUM_MODES),
        "--seed", str(SEED),
        "--cpu", "0",
        "--out", str(output_pdbqt),
    ]
    # This Vina build does not implement --log; capture its stdout, which
    # includes the affinity/mode table, directly to the per-pose log file.
    run_checked(command, log_path)
    require(output_pdbqt.is_file() and output_pdbqt.stat().st_size > 0,
            "Vina did not create output: %s" % output_pdbqt)


def export_top1_pose(pdbqt, all_sdf, top1_sdf, tools, pdb_id):
    log_path = all_sdf.with_suffix(".mk_export.log")
    run_checked([tools["paths"]["mk_export.py"], "--write_sdf", str(all_sdf), str(pdbqt)],
                log_path)
    mode_count = first_pose_sdf(all_sdf, top1_sdf, pdb_id)
    return mode_count


def prepare_inputs(args, manifest_path, raw_rows, inputs, tools, output):
    source_dir = output / "prepared"
    receptor_dir = source_dir / "receptors"
    ligand_dir = source_dir / "ligands"
    docking_dir = output / "docking"
    for directory in (receptor_dir, ligand_dir, docking_dir):
        directory.mkdir(parents=True, exist_ok=False)

    reference = inputs["1xws"]
    alignments = {}
    native_molecules = {}
    cleaned_receptors = {}
    metal_manifest = {}
    for pdb_id in PIM1_IDS:
        row = inputs[pdb_id]
        native_molecules[pdb_id] = load_single_sdf(row["ligand_sdf"], pdb_id)
        alignment = backbone_alignment(reference, row)
        alignments[pdb_id] = alignment

        receptor_output = receptor_dir / (pdb_id + "_receptor_clean.pdb")
        metal_manifest[pdb_id] = cleaned_receptor(row, receptor_output)
        receptor_work = receptor_dir / pdb_id
        receptor_work.mkdir()
        output_pqr = receptor_work / (pdb_id + "_receptor_ph7.4.pqr")
        output_pdbqt = receptor_work / (pdb_id + "_receptor.pdbqt")
        prepare_receptor(row, receptor_output, output_pqr, output_pdbqt, tools, receptor_work)
        cleaned_receptors[pdb_id] = {
            "pdb": receptor_output,
            "pqr": output_pqr,
            "pdbqt": output_pdbqt,
        }

        redock_dir = ligand_dir / "redock" / pdb_id
        crossdock_dir = ligand_dir / "crossdock" / pdb_id
        redock_dir.mkdir(parents=True, exist_ok=True)
        crossdock_dir.mkdir(parents=True, exist_ok=True)
        redock_sdf = redock_dir / (pdb_id + "_native.sdf")
        native_with_h = add_explicit_hydrogens(native_molecules[pdb_id],
                                               redock_dir / (pdb_id + "_native_explicit_h.sdf"))
        write_molecule(native_with_h, redock_sdf)

        cross_mol = transform_molecule(native_molecules[pdb_id], alignment["rotation"],
                                       alignment["translation"])
        cross_native_with_h = add_explicit_hydrogens(
            cross_mol, crossdock_dir / (pdb_id + "_native_aligned_explicit_h.sdf"))
        cross_sdf = crossdock_dir / (pdb_id + "_native_aligned.sdf")
        write_molecule(cross_native_with_h, cross_sdf)

        redock_pdbqt = redock_dir / (pdb_id + "_native.pdbqt")
        cross_pdbqt = crossdock_dir / (pdb_id + "_native_aligned.pdbqt")
        prepare_ligand(redock_sdf, redock_pdbqt, tools, redock_dir, pdb_id + "_redock")
        prepare_ligand(cross_sdf, cross_pdbqt, tools, crossdock_dir, pdb_id + "_crossdock")
        row["_native_mol"] = native_molecules[pdb_id]
        row["_redock_ligand_pdbqt"] = redock_pdbqt
        row["_crossdock_ligand_pdbqt"] = cross_pdbqt
        row["_redock_sdf"] = redock_sdf
        row["_crossdock_sdf"] = cross_sdf
        row["_receptor_pdbqt"] = cleaned_receptors[pdb_id]["pdbqt"]

    return alignments, native_molecules, cleaned_receptors, metal_manifest


def docking_center_redock(alignment):
    # alignment maps each native receptor frame to the 1XWS frame. Use the
    # inverse rigid transform to express the fixed 1XWS box center locally.
    rotation = alignment["rotation"]
    translation = alignment["translation"]
    return (BOX_CENTER_1XWS - translation) @ rotation.T


def run_task(args):
    manifest_path, raw_rows, inputs = load_manifest(args.manifest)
    tools = validate_tools(args)
    output = Path(args.output).resolve()
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())),
            "output directory must be new or empty: %s" % output)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(manifest_path, output / "input_manifest.csv")

    # Complete source, chemistry, chain, and common-frame checks and all
    # receptor/ligand preparation before the first Vina process is launched.
    alignments, native_molecules, receptors, metal_manifest = prepare_inputs(
        args, manifest_path, raw_rows, inputs, tools, output)

    results = []
    all_pose_counts = {}
    mode_root = output / "docking"
    ref_receptor_pdbqt = receptors["1xws"]["pdbqt"]
    for pdb_id in PIM1_IDS:
        row = inputs[pdb_id]
        redock_dir = mode_root / "redock" / pdb_id
        crossdock_dir = mode_root / "crossdock" / pdb_id
        redock_dir.mkdir(parents=True, exist_ok=True)
        crossdock_dir.mkdir(parents=True, exist_ok=True)

        redock_out = redock_dir / (pdb_id + "_redock.pdbqt")
        redock_log = redock_dir / (pdb_id + "_redock_vina.log")
        redock_center = docking_center_redock(alignments[pdb_id])
        vina_run(args, tools, row["_receptor_pdbqt"], row["_redock_ligand_pdbqt"],
                 redock_out, redock_log, redock_center, redock_dir)
        redock_all_sdf = redock_dir / (pdb_id + "_redock_all_modes.sdf")
        redock_top_sdf = redock_dir / (pdb_id + "_redock_top1.sdf")
        redock_modes = export_top1_pose(redock_out, redock_all_sdf, redock_top_sdf,
                                        tools, pdb_id)

        cross_out = crossdock_dir / (pdb_id + "_crossdock.pdbqt")
        cross_log = crossdock_dir / (pdb_id + "_crossdock_vina.log")
        vina_run(args, tools, ref_receptor_pdbqt, row["_crossdock_ligand_pdbqt"],
                 cross_out, cross_log, BOX_CENTER_1XWS, crossdock_dir)
        cross_all_sdf = crossdock_dir / (pdb_id + "_crossdock_all_modes.sdf")
        cross_top_sdf = crossdock_dir / (pdb_id + "_crossdock_top1.sdf")
        cross_modes = export_top1_pose(cross_out, cross_all_sdf, cross_top_sdf,
                                       tools, pdb_id)

        redock_pose = load_single_sdf(redock_top_sdf, pdb_id + " redock top pose")
        cross_pose = load_single_sdf(cross_top_sdf, pdb_id + " crossdock top pose")
        redock_rmsd = symmetry_rmsd(native_molecules[pdb_id], redock_pose, pdb_id, "redock")
        # Both the native ligand and top-1 pose are in the 1XWS frame here;
        # symmrmsd performs only graph-symmetry atom mapping, no geometric fit.
        aligned_native = load_single_sdf(row["_crossdock_sdf"], pdb_id + " aligned native")
        cross_rmsd = symmetry_rmsd(aligned_native, cross_pose, pdb_id, "crossdock")
        results.append({
            "pdb_id": pdb_id,
            "vina_affinity_redock": parse_vina_affinity(redock_out),
            "vina_affinity_crossdock": parse_vina_affinity(cross_out),
            "rmsd_redock": redock_rmsd,
            "rmsd_crossdock": cross_rmsd,
            "redock_below_2A": int(redock_rmsd < 2.0),
            "crossdock_below_2A": int(cross_rmsd < 2.0),
            "redock_modes_written": int(redock_modes),
            "crossdock_modes_written": int(cross_modes),
            "protein_alignment_rmsd_to_1xws": alignments[pdb_id]["backbone_rmsd"],
            "protein_alignment_matched_residues": alignments[pdb_id]["matched_residue_count"],
            "protein_alignment_matched_backbone_atoms": alignments[pdb_id]["matched_backbone_atom_count"],
            "redock_top1_sdf": str(redock_top_sdf),
            "crossdock_top1_sdf": str(cross_top_sdf),
        })
        all_pose_counts[pdb_id] = {"redock": redock_modes, "crossdock": cross_modes}

    result_path = output / "pose_calibration.csv"
    with result_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    score_manifest_path = output / "pose_manifest_for_model_scoring.csv"
    score_manifest_rows = []
    for pdb_id in PIM1_IDS:
        for variant, frame in (("redock", pdb_id), ("crossdock", "1xws")):
            pose_path = (mode_root / variant / pdb_id /
                         (pdb_id + "_" + variant + "_top1.sdf"))
            score_manifest_rows.append({
                "pdb_id": pdb_id,
                "variant": variant,
                "pose_sdf": "" if pdb_id == "4dtk" else str(pose_path),
                "coordinate_frame": frame,
            })
    with score_manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(score_manifest_rows[0]))
        writer.writeheader()
        writer.writerows(score_manifest_rows)

    provenance_rows = []
    for pdb_id in PIM1_IDS:
        source = inputs[pdb_id]
        redock_dir = mode_root / "redock" / pdb_id
        crossdock_dir = mode_root / "crossdock" / pdb_id
        provenance_rows.append({
            "pdb_id": pdb_id,
            "receptor_path": str(source["receptor_pdb"]),
            "receptor_sha256": sha256_file(source["receptor_pdb"]),
            "ligand_path": str(source["ligand_sdf"]),
            "ligand_sha256": sha256_file(source["ligand_sdf"]),
            "protein_chain": source["protein_chain"].strip() or "blank",
            "source_reconciled": source["source_reconciled"],
            "metal_status": source["metal_status"],
            "source_description": source["source_description"],
            "metal_atoms_retained": metal_manifest[pdb_id]["metal_atoms"],
            "protein_alignment": {
                key: value for key, value in alignments[pdb_id].items()
                if key not in {"reference_sequence", "moving_sequence"}
            },
            "prepared_files": {
                "receptor_clean_pdb": {
                    "path": str(receptors[pdb_id]["pdb"]),
                    "sha256": sha256_file(receptors[pdb_id]["pdb"]),
                },
                "receptor_ph7.4_pqr": {
                    "path": str(receptors[pdb_id]["pqr"]),
                    "sha256": sha256_file(receptors[pdb_id]["pqr"]),
                },
                "receptor_pdbqt": {
                    "path": str(receptors[pdb_id]["pdbqt"]),
                    "sha256": sha256_file(receptors[pdb_id]["pdbqt"]),
                },
                "receptor_preparation_log": {
                    "path": str(receptors[pdb_id]["pdbqt"].parent / "mk_prepare_receptor.log"),
                    "sha256": sha256_file(receptors[pdb_id]["pdbqt"].parent / "mk_prepare_receptor.log"),
                },
                "redock_ligand_pdbqt": {
                    "path": str(inputs[pdb_id]["_redock_ligand_pdbqt"]),
                    "sha256": sha256_file(inputs[pdb_id]["_redock_ligand_pdbqt"]),
                },
                "crossdock_ligand_pdbqt": {
                    "path": str(inputs[pdb_id]["_crossdock_ligand_pdbqt"]),
                    "sha256": sha256_file(inputs[pdb_id]["_crossdock_ligand_pdbqt"]),
                },
                "redock_top1_sdf": {
                    "path": str(redock_dir / (pdb_id + "_redock_top1.sdf")),
                    "sha256": sha256_file(redock_dir / (pdb_id + "_redock_top1.sdf")),
                },
                "crossdock_top1_sdf": {
                    "path": str(crossdock_dir / (pdb_id + "_crossdock_top1.sdf")),
                    "sha256": sha256_file(crossdock_dir / (pdb_id + "_crossdock_top1.sdf")),
                },
            },
        })
    provenance = {
        "version": "lp-pdbbind-pim1-vina-task-b-v1",
        "status": "complete",
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": sha256_file(manifest_path),
        "manifest_snapshot": str(output / "input_manifest.csv"),
        "protocol": {
            "pdb_ids": list(PIM1_IDS),
            "box_center_1xws": BOX_CENTER_1XWS.tolist(),
            "box_size_angstrom": list(BOX_SIZE),
            "exhaustiveness": EXHAUSTIVENESS,
            "num_modes": NUM_MODES,
            "seed": SEED,
            "top_pose": 1,
            "receptor_ph": PH,
            "receptor_topology_note": (
                "During Meeko topology perception, filter inferred inter-residue edges that include "
                "a hydrogen; these are noncovalent contacts, such as the 4K1B ARG A:57 HE--ASP A:60 "
                "OD2 hydrogen bond at 0.981141 A. PQR atoms, coordinates, pH 7.4 protonation, and "
                "partial charges are retained. Individual filtered edges are recorded in logs."
            ),
            "redock_box_center": "inverse-transform fixed 1XWS center into each receptor's native frame",
            "crossdock_frame": "1XWS receptor frame",
            "crossdock_alignment": "sequence-mapped identical protein backbone atoms N, CA, C, O",
            "pose_rmsd": "spyrmsd symmetry-corrected; no centering or geometric minimization",
        },
        "tools": tools,
        "output": {
            "pose_calibration_csv": str(result_path),
            "pose_manifest_for_model_scoring_csv": str(score_manifest_path),
            "pose_count_by_id": all_pose_counts,
            "redock_fraction_below_2A": float(np.mean([row["redock_below_2A"] for row in results])),
            "crossdock_fraction_below_2A": float(np.mean([row["crossdock_below_2A"] for row in results])),
        },
        "inputs": provenance_rows,
        "note": "Model rescoring and the archived <=1e-4 crystal-prediction regression gate are separate steps and are not performed by this runner.",
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=True, default=json_default) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": "complete",
        "output": str(output),
        "sample_count": len(results),
        "redock_fraction_below_2A": provenance["output"]["redock_fraction_below_2A"],
        "crossdock_fraction_below_2A": provenance["output"]["crossdock_fraction_below_2A"],
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True,
                        help="CSV with exactly the 19 PIM1 rows and audited original structures")
    parser.add_argument("--output", required=True,
                        help="new output directory; existing non-empty output is refused")
    parser.add_argument("--vina", default="vina")
    parser.add_argument("--pdb2pqr", default="pdb2pqr")
    parser.add_argument("--mk-prepare-ligand", dest="mk_prepare_ligand",
                        default="mk_prepare_ligand.py")
    parser.add_argument("--mk-prepare-receptor", dest="mk_prepare_receptor",
                        default="mk_prepare_receptor.py")
    parser.add_argument("--mk-export", dest="mk_export", default="mk_export.py")
    args = parser.parse_args()
    return run_task(args)


if __name__ == "__main__":
    main()
