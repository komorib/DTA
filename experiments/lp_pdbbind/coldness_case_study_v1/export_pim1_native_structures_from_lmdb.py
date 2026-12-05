#!/usr/bin/env python3
"""Export cached native PIM1 protein/ligand coordinates for docking preflight.

The source LMDB retains the structure-derived coordinates used by the model,
but not original PDB residue numbering, alternate locations, or non-protein
atoms. This exporter therefore creates a traceable first-pass reconstruction;
it does not claim to restore omitted metals or other heteroatoms.
"""

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import lmdb
import numpy as np
from rdkit import Chem

REPO_ROOT = Path(__file__).resolve().parents[3]
PIM1_IDS = (
    "1xws", "3c4e", "4dtk", "4k1b", "4rpv", "4ty1", "4wrs", "4wsy",
    "4wt6", "4xh6", "5dgz", "5dhj", "5dia", "5eol", "5ipj", "5kzi",
    "6bsk", "6mt0", "6no9",
)
ONE_TO_THREE = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    "X": "UNK",
}
ELEMENT_CODE = {0: "C", 1: "N", 2: "O", 3: "S"}


def sha256_array(array):
    canonical = np.ascontiguousarray(array, dtype="<f8")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def export_protein(record, path):
    chain_map = record.get("protein_features")
    if not isinstance(chain_map, dict) or len(chain_map) != 1:
        raise ValueError("expected one cached PIM1 protein chain")

    serial = 1
    lines = []
    chain_hashes = []
    for chain_key in sorted(chain_map):
        chain = chain_map[chain_key]
        coords = np.asarray(chain["atom_coords"], dtype=np.float64)
        names = np.asarray(chain["atom_names"]).reshape(-1)
        elements = np.asarray(chain["atom_element"], dtype=np.int64).reshape(-1)
        residue_ids = np.asarray(chain["atom_residue_indices"], dtype=np.int64).reshape(-1)
        residue_names = np.asarray(chain["atom_residue_names"]).reshape(-1)
        if coords.shape != (len(names), 3):
            raise ValueError("protein atom coordinate shape mismatch")
        if not (len(elements) == len(residue_ids) == len(residue_names) == len(names)):
            raise ValueError("protein atom metadata length mismatch")
        if not np.isfinite(coords).all():
            raise ValueError("protein coordinates contain nonfinite values")
        chain_id = str(chain.get("chain_id") or chain_key or "A")[0]
        for atom_name, element_code, residue_id, residue_name, xyz in zip(
            names, elements, residue_ids, residue_names, coords
        ):
            if int(element_code) not in ELEMENT_CODE:
                raise ValueError("unexpected protein element code: %s" % element_code)
            residue_name = str(residue_name).strip().upper()
            if residue_name not in ONE_TO_THREE:
                raise ValueError("unexpected one-letter residue code: %s" % residue_name)
            element = ELEMENT_CODE[int(element_code)]
            atom_name = str(atom_name).strip()[:4]
            x, y, z = (float(value) for value in xyz)
            lines.append(
                "ATOM  %5d %4s %3s %1s%4d    %8.3f%8.3f%8.3f"
                "  1.00  0.00          %2s\n"
                % (serial, atom_name, ONE_TO_THREE[residue_name], chain_id,
                   int(residue_id) + 1, x, y, z, element)
            )
            serial += 1
        sequence_value = chain.get("sequence", "")
        if isinstance(sequence_value, str):
            sequence_text = sequence_value
        else:
            sequence_text = "".join(str(residue) for residue in np.asarray(sequence_value).reshape(-1))
        chain_hashes.append({
            "chain_id": chain_id,
            "sequence": sequence_text,
            "residue_count": int(len(set(residue_ids.tolist()))),
            "atom_count": int(len(names)),
            "atom_coords_sha256": sha256_array(coords),
        })
    lines.extend(["TER\n", "END\n"])
    path.write_text("".join(lines), encoding="ascii")
    return chain_hashes


def export_ligand(record, heavy_path, explicit_h_path):
    features = record.get("ligand_features") or {}
    if "mol" not in features or "atom_coords" not in features:
        raise ValueError("cached ligand RDKit mol/coordinates are missing")
    mol = Chem.Mol(features["mol"])
    coords = np.asarray(features["atom_coords"], dtype=np.float64)
    if coords.shape != (mol.GetNumAtoms(), 3):
        raise ValueError("ligand coordinate shape does not match RDKit molecule")
    if not np.isfinite(coords).all():
        raise ValueError("ligand coordinates contain nonfinite values")

    mol.RemoveAllConformers()
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for atom_idx, xyz in enumerate(coords):
        conformer.SetAtomPosition(atom_idx, tuple(float(value) for value in xyz))
    mol.AddConformer(conformer, assignId=True)

    writer = Chem.SDWriter(str(heavy_path))
    writer.write(mol)
    writer.close()

    # Add explicit hydrogens with coordinates for Meeko; heavy-atom positions
    # and the cached source molecule's bond orders/formal charges are retained.
    mol_h = Chem.AddHs(mol, addCoords=True)
    heavy_after = np.asarray(mol_h.GetConformer().GetPositions())[:mol.GetNumAtoms()]
    if not np.allclose(heavy_after, coords, rtol=0.0, atol=1e-6):
        raise ValueError("adding hydrogens changed a cached ligand heavy-atom coordinate")
    writer = Chem.SDWriter(str(explicit_h_path))
    writer.write(mol_h)
    writer.close()
    return {
        "heavy_atom_count": int(mol.GetNumAtoms()),
        "explicit_h_atom_count": int(mol_h.GetNumAtoms()),
        "atom_coords_sha256": sha256_array(coords),
        "smiles": str(features.get("smiles", "")),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lmdb",
        default=str(REPO_ROOT / "data/PDBbind_chain_lmdb_esm_gernabind_v2"),
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / ".codex_runtime/pim1_docking/cache_export"),
    )
    args = parser.parse_args()
    output = Path(args.output).resolve()
    receptor_dir = output / "receptors"
    ligand_dir = output / "ligands"
    receptor_dir.mkdir(parents=True, exist_ok=True)
    ligand_dir.mkdir(parents=True, exist_ok=True)

    env = lmdb.open(
        args.lmdb, readonly=True, lock=False, readahead=False, meminit=False,
        subdir=True, max_readers=256,
    )
    exported = []
    missing = []
    try:
        with env.begin(write=False) as txn:
            for pdb_id in PIM1_IDS:
                key = (pdb_id + "_protein").encode("ascii")
                raw = txn.get(key)
                if raw is None:
                    missing.append(pdb_id)
                    continue
                record = pickle.loads(raw)
                receptor_path = receptor_dir / (pdb_id + "_protein.pdb")
                ligand_heavy_path = ligand_dir / (pdb_id + "_ligand_native_heavy.sdf")
                ligand_h_path = ligand_dir / (pdb_id + "_ligand_native_h.sdf")
                chains = export_protein(record, receptor_path)
                ligand = export_ligand(record, ligand_heavy_path, ligand_h_path)
                exported.append({
                    "pdb_id": pdb_id,
                    "lmdb_key": pdb_id + "_protein",
                    "receptor_pdb": str(receptor_path),
                    "ligand_native_heavy_sdf": str(ligand_heavy_path),
                    "ligand_native_explicit_h_sdf": str(ligand_h_path),
                    "protein_chains": chains,
                    "ligand": ligand,
                    "source_record_sha256": hashlib.sha256(raw).hexdigest(),
                })
    finally:
        env.close()

    provenance = {
        "source_lmdb": str(Path(args.lmdb).resolve()),
        "source_note": "Reconstructed from model input cache; only protein standard amino-acid atoms are retained.",
        "exported_count": len(exported),
        "missing_ids": missing,
        "structures": exported,
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(output),
        "exported_count": len(exported),
        "missing_ids": missing,
    }, indent=2))


if __name__ == "__main__":
    main()
