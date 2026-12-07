# LP-PDBBind coldness case study v1

This is a separate analysis from `case_study_v1`, which reports target ranking and the 1AQ7 pair-pooling readout. It implements Task 0 and Task A in `case_study_implementation_spec (1).md` from the fixed official-test prediction archives. It does not retrain or rerun any model and needs no GPU.

## Run

From the repository root, after activating the project environment:

```bash
bash experiments/lp_pdbbind/coldness_case_study_v1/run_analysis.sh
```

Optional paths can be passed as `--coldness`, `--index`, and `--output`.

## Validation and fixed analysis choices

- The supplied coldness table is checked against all 4,860 official test rows and exact raw `seq` strings in `data/LP_PDBBind.csv`. Group IDs and exact sequences must map one-to-one; labels, group sizes, and affinity spans must agree.
- Existing prediction archives are joined by lower-case four-character PDB ID. The seven-way common set must contain 4,291 samples and match the previously sealed common-key hash.
- Prediction archives already store original -log10 affinity values. They are not denormalized a second time. The archived full model output for 1AQ7 is 7.3964; 0.6171875 is the internal normalized forward output.
- Target eligibility (`n >= 10`, full official-test affinity span `>= 2`) and identity groups (`<40%`, `[40%,90%)`, `>=90%`) are fixed from the supplied all-test metadata before model predictions are analyzed. Metrics use only the seven-model common samples within each eligible target. Counts for both the full test data and common prediction data are written to provenance.
- The main model is the fixed final early-KV full model. TANKBind is the fixed comparator based on the prior pooled test comparison; target-level subgroups do not choose their own baseline.
- The model training manifest has 11,037 entries; the official LP-PDBBind train split has 11,513. The supplied identity values describe overlap with the official train split. The project training manifest is not the `CL1 & non-covalent` subset.
- The two qualifying intermediate targets are plotted as individual points and are excluded from the cold-versus-warm Mann–Whitney comparison.

## Outputs

Outputs are written under `results/`:

- `predictions.csv`: seven-model common-set prediction table.
- `provenance.json`: input hashes, run/checkpoint identities, validation counts, pooled metrics, subgroup statistics, and outputs.
- `table2_per_target.csv`: all eligible target groups with identity, ligand Tanimoto summary, common-set counts, per-model Spearman/C-index, and the main model's bootstrap interval.
- `fig4a.png`: cold/intermediate/warm target-level ranking summary.
- `fig4b.png`: PIM1 (1XWS) experimental-versus-predicted affinity for the fixed main model and TANKBind.
- `fig4_underlying_data.csv`: per-complex data used to make the figures.

## Current result

The analysis returned 44 prespecified targets (8 cold, 2 intermediate, 34 warm) and 4,291 common test complexes. Mean target-level Spearman was 0.620 for the main model versus 0.519 for TANKBind in the cold group, and 0.287 versus 0.229 in the warm group. The cold-versus-warm difference in model-minus-TANKBind rho was not significant (two-sided Mann–Whitney p=0.352; rank-biserial effect 0.221), so the result does not show that the model's relative advantage is specific to cold targets.

For PIM1, the official group has 19 test complexes and the seven-model common set has 17. The main model has rho=0.794 (95% bootstrap interval 0.396–0.953; C-index 0.816), versus TANKBind rho=0.723 and C-index 0.787. Two GraphDTA predictions exceed 14 (6HZX: 18.04; 6Q9T: 25.27); the source values remain unchanged in the analysis and are listed in `provenance.json`.

Task B (pose calibration for PIM1) is complete for all 19 PIM1 structures. Task C (virtual screening) remains a separate protocol step and is conditional on Task B's redocking result.

See [`TASK_B_preflight.md`](TASK_B_preflight.md) for the fixed PIM1 docking plan, prepared inputs, and exact commands.

## Task B: PIM1 docking pose calibration

The fixed protocol generated 38 Vina poses (19 redock and 19 crossdock) and scored crystal, redock, and crossdock inputs with the final early-KV checkpoint. The original 18 official-test predictions passed the `1e-4` regression check unchanged. The missing `4dtk` test-cache record was scored by a separate label-free fixed-checkpoint inference in the original six-sample test batch, using its exact 273-residue sequence match to 1XWS for the full-chain ESM/MSA context. No labels entered the model and no optimizer steps were taken.

The complete 19-structure metrics are in [`results/task_b_v4_complete/summary.json`](results/task_b_v4_complete/summary.json) and [`results/task_b_v4_complete/pose_calibration.csv`](results/task_b_v4_complete/pose_calibration.csv). Crystal, redock, and crossdock Spearman values are 0.8175, 0.8193, and 0.8070, respectively. The redock change relative to crystal is -0.0018 (crystal minus redock), so the `<0.10` Task B gate passes. Redock RMSD is below 2 Å for 13/19 complexes; crossdock RMSD is below 2 Å for 0/19.

The complete transfer package is [`results/task_b_v4_complete/PIM1_pose_calibration_transfer_20261207_v4.zip`](results/task_b_v4_complete/PIM1_pose_calibration_transfer_20261207_v4.zip). The historical 18-structure-only scoring output is retained inside that package under `model_scoring/pose_scores_v1_historical_incomplete/`; the final result is under `model_scoring/pose_scores_v2_complete/`.

The scripts used for the fixed-test scorer and the 4dtk extension are [`score_pose_variants_gpu7.py`](score_pose_variants_gpu7.py), [`score_4dtk_extension_gpu7.py`](score_4dtk_extension_gpu7.py), and [`run_4dtk_extension_gpu7.sh`](run_4dtk_extension_gpu7.sh). The original docking command and full preflight details remain in [`TASK_B_preflight.md`](TASK_B_preflight.md).
