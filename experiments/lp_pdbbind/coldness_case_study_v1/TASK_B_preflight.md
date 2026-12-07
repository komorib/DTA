# Task B: PIM1 pose calibration

Task A is complete. This note records the fixed docking protocol, prepared inputs, and the commands to run Task B.

## Fixed protocol

- Target: PIM1, group `1630`, representative structure 1XWS.
- Complex IDs: `1xws, 3c4e, 4dtk, 4k1b, 4rpv, 4ty1, 4wrs, 4wsy, 4wt6, 4xh6, 5dgz, 5dhj, 5dia, 5eol, 5ipj, 5kzi, 6bsk, 6mt0, 6no9`.
- Vina box: center `(-18.46, -37.06, 0.14)` Å, size `(20, 20, 20.1)` Å.
- Vina settings: exhaustiveness 32, 9 modes, seed `20261001`; analyze the top-ranked pose.
- Generate a redock pose in each complex's own receptor and a crossdock pose in the 1XWS receptor frame for each ligand.
- Report symmetry-corrected RMSD and the fraction below 2 Å.
- Before interpreting model scores, rebuild all available native model inputs and require predictions to match the archived fixed-checkpoint predictions within `1e-4` affinity units.
- Task C is allowed only if redock Spearman decreases by less than 0.10 versus the crystal-pose result.

## Prepared inputs

RCSB mmCIF structures were downloaded for all 19 IDs and reconciled against the fixed-model source cache where available. The ready-to-use manifest is:

```text
.codex_runtime/pim1_docking/rcsb_prepared_v6/manifest.csv
```

The manifest contains exactly 19 unique IDs, chain A, receptor PDBs, bound-ligand SDFs, explicit source reconciliation, and a metal review. No structural metals were present in these selected receptor chains. Receptors contain the selected PIM1 chain with waters and other non-protein heteroatoms removed.

For the 18 complexes with a fixed-model cache record, each ligand SDF uses the PDBBind source-cache molecule, atom order, and coordinates retained from the native input. The RCSB protein coordinate frame matches the fixed-model protein cache (identity transform for all 18), so the native ligand remains aligned to its receptor. The 6BSK PDBBind ligand differs from the corresponding RCSB ligand instance by 0.590132 Å RMSD; the protocol uses the PDBBind source-cache coordinates and records the RCSB comparison in `provenance.json`. `4dtk` has an RCSB receptor and ligand but no fixed-model cache record or archived prediction. Its 273-residue chain A exactly matches 1XWS chain A, so it is scored after the official 18-row regression in a separate label-free fixed-checkpoint inference that replaces the 1XWS row in its original six-sample test batch. Final case-study metrics therefore cover all 19 structures, while the archived official-test regression remains an 18-structure check.

The docking tools are packaged in the shared project environment `.codex_runtime/pim1_docking_env_gpu10` (Vina 1.2.7, Meeko 0.8.0, PDB2PQR 3.6.1, RDKit, and spyrmsd). It was built from the already-installed isolated environment and does not require GPU10 to download packages. The project `gernabind` environment was not modified. Receptor preparation applies PropKa protonation at pH 7.4 with PDB2PQR and then writes receptor PDBQT with Meeko. The runner explicitly disables PDB2PQR debumping and hydrogen optimization. PDB2PQR can still add missing heavy atoms when building residue templates; its logs and prepared outputs are retained for review.

Meeko infers inter-residue bonds from short atom distances. In 4K1B this classified the ARG A:57 HE--ASP A:60 OD2 hydrogen bond (0.981141 Å) as covalent; in 5DHJ, short noncovalent contacts between SER98 and ARG105 produced the same failure. `prepare_pqr_receptor_meeko.py` now retains only standard sequential peptide C--N bonds and disulfide SG--SG bonds in Meeko's topology graph. It keeps all PQR atoms, coordinates, pH 7.4 protonation, and partial charges. Every filtered proximity edge is recorded in the receptor preparation log.

For this workspace, the RCSB CIF download and ligand/protein reconciliation are already complete, so continue directly with the CPU docking command below. To recreate the prepared manifest on a clean copy, first ensure `data/PDBbind_chain_lmdb_esm_gernabind_v2` is present, then run:

```bash
.codex_runtime/pim1_docking_env_gpu10/bin/python \
  experiments/lp_pdbbind/coldness_case_study_v1/download_pim1_rcsb_cifs.py \
  --output .codex_runtime/pim1_docking/rcsb_cif

.codex_runtime/pim1_docking_env_gpu10/bin/python \
  experiments/lp_pdbbind/coldness_case_study_v1/prepare_pim1_docking_inputs_from_rcsb.py \
  --cif-dir .codex_runtime/pim1_docking/rcsb_cif \
  --output .codex_runtime/pim1_docking/rcsb_prepared_v6 \
  --ligand-cache .codex_runtime/pim1_docking/rcsb_ligand_instances
```

## Run CPU docking

From the repository root on GPU10, run the wrapper. It uses the shared `.codex_runtime/pim1_docking_env_gpu10` environment, prepares the receptors and ligands, and runs all 38 redock/crossdock jobs:

```bash
bash experiments/lp_pdbbind/coldness_case_study_v1/run_task_b_cpu_gpu10.sh
```

Vina uses all available CPU threads. The runner writes `pose_calibration.csv`, pose files, tool/input hashes, alignment details, and `pose_manifest_for_model_scoring.csv` beneath the output directory. It does not train or run the affinity model.

## Run fixed-model scoring on GPU 7

After CPU docking finishes successfully, run:

```bash
GPU_ID=7 CUDA_VISIBLE_DEVICES=7 \
  /home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python \
  experiments/lp_pdbbind/coldness_case_study_v1/score_pose_variants_gpu7.py \
  --pose-manifest .codex_runtime/pim1_docking/task_b_vina_v3/pose_manifest_for_model_scoring.csv \
  --output .codex_runtime/pim1_docking/pose_scores_v1
```

The scorer first reconstructs the 18 native test inputs and enforces the `1e-4` archived-prediction regression gate. It then scores each redock and crossdock pose with the fixed checkpoint. The output includes `regression_preflight.json`, `pose_predictions.csv`, and `summary.json`; the original scorer deliberately leaves 4dtk blank because it is outside the official test manifest. After that scorer completes, run:

```bash
bash experiments/lp_pdbbind/coldness_case_study_v1/run_4dtk_extension_gpu7.sh
```

The extension uses the verified official MoLFormer snapshot, builds 4dtk geometry from the prepared receptor and ligand, reuses the exact 1XWS full-chain ESM/MSA context, inserts 4dtk into the original six-sample batch, checks the five unchanged peers against archived predictions, and writes the complete 19-structure transfer package.

The output paths above must not already exist. If a run has created a partial output, use a new versioned output directory after reviewing that partial run.

## Current status

All 19 receptor PDB2PQR/Meeko preparations and all 38 redock/crossdock ligand PDBQT preparations pass. The completed `task_b_vina_v3` run contains all 38 redock and 38 crossdock poses, a 19-row calibration table, and the 38-row model-scoring manifest. Its final `provenance.json` write initially failed because alignment rotation/translation arrays were not converted for JSON; the runner now serializes NumPy values correctly. The first GPU scoring attempt found stale non-stereogenic chiral tags in cached source molecules; the scorer now cleans invalid tags before requiring a stereochemical graph match. The original 18-row regression and all 36 cached redock/crossdock scores pass. The 4dtk extension then completed all three 4dtk predictions in the fixed six-sample batch, and the final v4 transfer package reports the complete 19-structure cohort. CPU docking does not need to be repeated.
