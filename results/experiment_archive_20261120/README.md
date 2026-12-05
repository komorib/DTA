# DTA Experiment Results Archive

This archive preserves previously completed DTA experiment results and provides
a branch for future result reports. The model and training code remain on the
`DTA` branch; this branch adds result records only.

## Contents

- `reports/LP_PDBBind_experiment_record.md`: consolidated LP-PDBBind experiment
  ledger through the recorded 2026-11-08 update.
- `reports/LP_PDBBind_recent_experiments_20261108.md`: recent experiment status
  and result summary.
- `reports/LP_PDBBind_test_ablation_comparison_20261117.md`: official-split
  validation and test comparison for the final early-fusion model and ablation
  arms, including the sequence linear and embedding controls.
- `reports/LP_PDBBind_coldstart_complete_group_first_report.md`: random
  cold-start test results grouped by test cohort.
- `reports/LP_PDBBind_modality_ablation_official_v1_report.md`: original five
  official-split ablation protocol and validation results.
- `reports/LP_PDBBind_external_model_comparison_20261120.md`: external model
  comparison, including native historical scores and common-key validation/test
  recomputation.
- `reports/LP_PDBBind_case_study_draft_20261204.md`: within-sequence ranking
  analysis on the common LP-PDBBind test predictions, with the manuscript draft
  and the completed fixed-checkpoint structure readout.
- `reports/LP_PDBBind_coldness_case_study_20261205.md`: test-target sequence-coldness
  analysis, including the protein/ligand overlap measurements, cold/warm target
  comparison, and PIM1 case.
- `reports/LP_PDBBind_external_fair_test_plan.md`: sealed external-model
  protocol and provenance boundary.
- `reports/pdbbind_protein_ligand_experiment_record.md`: earlier PDBbind
  protein-ligand setup and experiment record.
- `snapshots/`: aggregate JSON/CSV evidence and historical source summaries.
- `snapshots/case_study_v1/`: case-study table, per-group values, summary hashes,
  and Figs. 4a and 4b from the fixed prediction archives and the completed
  fixed-checkpoint pair-pooling readout.
- `snapshots/coldness_case_study_v1/`: fixed seven-model common predictions,
  44-target table, underlying data, figures, and provenance for the coldness
  analysis. The user-supplied coldness CSV, model checkpoints, feature caches,
  and raw structures remain outside the archive.
- Supporting analysis and fixed-checkpoint readout scripts are in
  `experiments/lp_pdbbind/case_study_v1/` and
  `experiments/lp_pdbbind/coldness_case_study_v1/` at the repository root. The
  input datasets, feature stores, raw structures, and checkpoints remain outside
  this archive.

The external-model aggregate seal is stored at
`snapshots/external_models/sealed_seven_test_20261017.json`.

The snapshots contain result-level predictions, aggregate metrics, and protocol
metadata. Model checkpoints, feature caches, raw datasets, and logs are excluded.
Some reports refer to original `.codex_runtime` locations as provenance; the
result files needed to inspect the reported metrics are included here.

## Future results

Add new dated reports or aggregate metric files under this directory and update
`MANIFEST.sha256`. Keep model implementation changes on the `DTA` branch.
