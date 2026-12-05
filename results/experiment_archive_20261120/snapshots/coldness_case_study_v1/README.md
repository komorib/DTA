# LP-PDBBind sequence-coldness case study

This snapshot contains Task A from the prespecified coldness case-study protocol. It uses the fixed final early-KV model and six existing external prediction archives; it performs no training or model inference.

## Main results

- The coldness input covers 4,860 official test complexes and 2,644 exact sequence groups. Complex-weighted median maximum train identity is 0.984; 58.1% of complexes are at least 90% identical to an official training sequence. Median maximum ligand ECFP4 Tanimoto is 0.362.
- The prespecified full-test eligibility thresholds retain 44 target groups: 8 cold, 2 intermediate, and 34 warm. Metrics use the fixed 4,291-key seven-model common set.
- Mean target Spearman for the main model versus TANKBind is 0.620 versus 0.519 in cold targets and 0.287 versus 0.229 in warm targets. The model-minus-baseline delta comparison is not significant (two-sided Mann–Whitney p=0.352; rank-biserial effect 0.221).
- PIM1 has 19 official test complexes and 17 common-set complexes. On the common set, the main model has rho=0.794 (95% bootstrap interval 0.396–0.953; C-index 0.816); TANKBind has rho=0.723 and C-index 0.787.

The result does not show that the model's relative ranking advantage is concentrated on cold targets. The supplied identity values are relative to all 11,513 official training rows; the fixed model training manifest contains 11,037. The project did not use the CL1/non-covalent training subset. Two GraphDTA predictions outside the nominal 0–14 range were retained unchanged and are identified in `provenance.json`.

## Files

- `predictions.csv`: the 4,291 samples with all seven predictions and labels.
- `table2_per_target.csv`: all 44 eligible exact-sequence groups and target-level metrics.
- `fig4_underlying_data.csv`: metadata and predictions for figure generation.
- `fig4a.png`, `fig4b.png`: target coldness comparison and PIM1 example.
- `provenance.json`: checksums, checkpoint identities, join validation, scale checks, and summary statistics.

The reproducible script and case-study draft are under `experiments/lp_pdbbind/coldness_case_study_v1/`. The user-supplied coldness CSV, raw structures, checkpoints, and feature caches are not part of this snapshot. Task B (PIM1 docking pose calibration) has not been run; Task C remains gated by the redocking result.
