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

The project has the 19 test IDs and the fixed prediction archives, but no local filenames for the 1XWS/PIM1 source structures were found under `data/` or `Model/`. The `gernabind` environment does not provide the `vina`, `meeko`, or `spyrmsd` Python modules, and `vina`/`obabel` executables are not on PATH. The separate `cold_targets_and_docking_boxes.csv` mentioned by the specification is also absent; the PIM1 box values above are copied from the specification.

To implement and run Task B, the workspace needs the PDBBind refined-set receptor and ligand SDF files for the 19 IDs, the 1XWS receptor in its crystal frame, Vina/Meeko/spyrmsd, and a pose-to-feature path that can reproduce the archived crystal predictions within the fixed `1e-4` tolerance. The archived Model predictions for these IDs are available in the original test prediction archive; the seven-model common set contains only 17 of the 19 PIM1 entries.

No docking or model scoring has been run. Task C remains gated by the redock result.
