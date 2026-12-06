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

Task B (pose calibration for PIM1) and Task C (virtual screening) are not part of this offline analysis. Per the supplied protocol, Task C is conditional on Task B's redocking result.

See [`TASK_B_preflight.md`](TASK_B_preflight.md) for the fixed PIM1 docking plan, prepared inputs, and exact commands.

## Task B: PIM1 docking pose calibration

The CPU runner creates all 38 redock/crossdock poses from the prepared receptor structures and writes the scoring manifest automatically. Run `bash experiments/lp_pdbbind/coldness_case_study_v1/run_task_b_cpu_gpu10.sh` from the repository root on GPU10; it uses the shared `.codex_runtime/pim1_docking_env_gpu10` environment and writes to a fresh `task_b_vina_v3` directory. Its Meeko receptor topology step retains standard peptide and disulfide bonds and excludes other distance-inferred inter-residue proximities, while keeping PQR atoms, coordinates, protonation, and charges. Cached PDBBind native ligand coordinates are used where fixed-model inputs exist; the GPU scorer verifies all 18 native predictions against archived outputs within `1e-4` before scoring poses. `4dtk` is docked and included in structural pose analysis; it has no fixed-model cache or archived prediction and is omitted from model-score metrics.

Follow [`TASK_B_preflight.md`](TASK_B_preflight.md) to run the CPU docking command first and the GPU 7 scoring command after it finishes.
