# Task B preflight: PIM1 pose calibration

Task A is complete. This file records the next protocol step and the assets needed to implement it.

## Fixed protocol from the supplied specification

- Target: PIM1, group `1630`, representative structure 1XWS.
- Test complexes (19): `1xws, 3c4e, 4dtk, 4k1b, 4rpv, 4ty1, 4wrs, 4wsy, 4wt6, 4xh6, 5dgz, 5dhj, 5dia, 5eol, 5ipj, 5kzi, 6bsk, 6mt0, 6no9`.
- Vina box: center `(-18.46, -37.06, 0.14)`, size `(20, 20, 20.1)` Å.
- Vina: exhaustiveness 32, 9 modes, seed 20261001, use top-1 pose.
- Make a redock pose for each ligand with its own crystal receptor and a crossdock pose for each ligand in the 1XWS receptor frame.
- Report symmetry-corrected RMSD and the fraction below 2 Å.
- Before interpreting docking poses, reprocess all 19 crystal poses and compare each main-model prediction with the archived fixed-checkpoint result; every absolute difference must be `<=1e-4`.
- Only if redock Spearman decreases by less than 0.10 versus crystal does the protocol allow Task C.

## Workspace preflight on 2026-12-05

The original standalone PDB/SDF filenames are absent from the workspace, but the training source LMDB (`data/PDBbind_chain_lmdb_esm_gernabind_v2`) retains the structure-derived input used by the model. For 18 of the 19 listed PIM1 complexes it contains protein heavy-atom coordinates and residue/sequence annotations, plus the ligand RDKit molecule and its crystal coordinates. `export_pim1_native_structures_from_lmdb.py` exports these cached records to `.codex_runtime/pim1_docking/cache_export/` for a first reconstruction pass.

The cache does not preserve original PDB residue numbering/insertion codes or non-protein atoms. Its protein atom records contain standard amino-acid atoms with C/N/O/S elements, so any structural metal or other required heteroatom must be checked against the original structure source before docking. The cache export will use sequential residue numbering. `4dtk` is absent from the source LMDB/index and the final test manifest; it has no archived model test prediction. It must be sourced and featurized separately if the fixed 19-complex protocol is to include it, and must be identified as a newly reconstructed input.

An isolated docking environment is installed at `/tmp/pim1_docking_env`; it contains AutoDock Vina 1.2.7, Meeko 0.8.0, RDKit 2026.03.1, and spyrmsd 0.9.0. The `gernabind` environment was not changed. The separate `cold_targets_and_docking_boxes.csv` is absent, but the required PIM1 box values are specified above.

No docking or model rescoring has been run. Before interpreting docking results, the reconstructed crystal inputs must reproduce the archived main-model predictions within `1e-4`. Task C remains gated by the redock result.
