#!/usr/bin/env python3
"""Prepare PIM1 PQR receptors with only chemically plausible protein links."""

import argparse
import sys
from pathlib import Path

import numpy as np

import meeko.polymer as meeko_polymer
from meeko.cli.mk_prepare_receptor import main as meeko_main


PIM1_IDS = {
    "1xws", "3c4e", "4dtk", "4k1b", "4rpv", "4ty1", "4wrs", "4wsy", "4wt6",
    "4xh6", "5dgz", "5dhj", "5dia", "5eol", "5ipj", "5kzi", "6bsk", "6mt0", "6no9",
}


def protein_find_inter_mols_bonds(original, pdb_id):
    def wrapped(mols_dict, *args, **kwargs):
        bonds = original(mols_dict, *args, **kwargs)
        residue_order = {residue_key: index for index, residue_key in enumerate(mols_dict)}
        removed = []
        for key in list(bonds):
            left_mol, right_mol = mols_dict[key[0]][0], mols_dict[key[1]][0]
            kept = []
            for left_idx, right_idx in bonds[key]:
                left_atom = left_mol.GetAtomWithIdx(left_idx)
                right_atom = right_mol.GetAtomWithIdx(right_idx)
                left_info = left_atom.GetPDBResidueInfo()
                right_info = right_atom.GetPDBResidueInfo()
                if left_info is None or right_info is None:
                    raise ValueError("%s: inferred inter-residue edge lacks atom-name metadata" % pdb_id)
                left_name, right_name = left_info.GetName().strip(), right_info.GetName().strip()
                left_resname = mols_dict[key[0]][1].upper()
                right_resname = mols_dict[key[1]][1].upper()
                xyz_left = left_mol.GetConformer().GetPositions()[left_idx]
                xyz_right = right_mol.GetConformer().GetPositions()[right_idx]
                distance = float(np.linalg.norm(xyz_left - xyz_right))
                residue_neighbors = abs(residue_order[key[0]] - residue_order[key[1]]) == 1
                peptide_bond = (
                    residue_neighbors
                    and {left_name, right_name} == {"C", "N"}
                    and {left_atom.GetSymbol(), right_atom.GetSymbol()} == {"C", "N"}
                    and distance <= 1.60
                )
                disulfide_bond = (
                    left_resname == right_resname == "CYS"
                    and left_name == right_name == "SG"
                    and left_atom.GetSymbol() == right_atom.GetSymbol() == "S"
                    and distance <= 2.30
                )
                if peptide_bond or disulfide_bond:
                    kept.append((left_idx, right_idx))
                    continue
                removed.append((
                    key,
                    left_name, right_name,
                    left_atom.GetSymbol(), right_atom.GetSymbol(), distance,
                ))
            if kept:
                bonds[key] = kept
            else:
                del bonds[key]
        if removed:
            for key, left_name, right_name, left_element, right_element, distance in removed:
                print(
                    "%s: excluded non-peptide inter-residue proximity %s:%s(%s)--%s:%s(%s) %.6f A; "
                    "PQR atoms, coordinates, protonation, and charges retained."
                    % (pdb_id.upper(), key[0], left_name, left_element,
                       key[1], right_name, right_element, distance),
                    flush=True,
                )
        return bonds

    return wrapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb-id", required=True, choices=sorted(PIM1_IDS))
    parser.add_argument("--pqr", required=True)
    parser.add_argument("--pdbqt", required=True)
    args = parser.parse_args()
    pqr = Path(args.pqr).resolve()
    pdbqt = Path(args.pdbqt).resolve()
    if not pqr.is_file():
        raise FileNotFoundError("PQR file does not exist: %s" % pqr)

    meeko_polymer.find_inter_mols_bonds = protein_find_inter_mols_bonds(
        meeko_polymer.find_inter_mols_bonds, args.pdb_id
    )

    sys.argv = [
        "mk_prepare_receptor.py", "--read_pqr", str(pqr), "--charge_model", "read",
        "--write_pdbqt", str(pdbqt),
    ]
    return meeko_main()


if __name__ == "__main__":
    main()
