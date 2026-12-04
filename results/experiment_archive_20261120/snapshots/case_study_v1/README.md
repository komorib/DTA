# LP-PDBBind case study v1 snapshot

This snapshot summarizes a retrospective analysis of the already evaluated LP-PDBBind
official test set. It uses the common 4,291 complexes predicted by the fixed full early-fusion
model and six external models. No model was trained or selected from this analysis.

Groups use exact normalized full-chain sequences because the local LP-PDBBind index does not
provide UniProt accessions. Twenty groups pass the prespecified thresholds of at least 15
complexes and a pAffinity span of at least 2.0.

The full model's macro mean within-group Spearman is 0.4205, versus 0.3851 for GraphDTA, the
external model with the highest macro mean. The full model has the highest Spearman in 5/20
groups. For the largest group, represented by 1AQ7 (n=171), full-model Spearman is 0.766
(complex-level bootstrap 95% interval 0.689–0.824); GraphDTA is 0.677 and TankBind is 0.772.

`figure_4a.png`, `table_2.md`, `target_ranking.csv`, and `summary.json` contain the generated
outputs and provenance. Fig. 4b and its pair and residue weight tables are in
`structure_readout_1aq7/`. The fixed checkpoint selected 96 distance-based residue–ligand pairs;
their pair-pooling weights sum to 1.00000002. After aggregation by residue, positions 174 and
193 had the highest weights (0.2414 and 0.1694); the top five residues accounted for 0.5973.
The inference used no test labels, took no optimizer steps, and left the model state unchanged.
The weights describe the model's pooling readout and do not establish a causal or chemical
interaction mechanism.

The code is under `experiments/lp_pdbbind/case_study_v1/`; its local inference runner requires
the fixed checkpoint, test manifest, feature stores, and MoLFormer cache in the original project
workspace. These large/private runtime inputs are not included in this archive.
