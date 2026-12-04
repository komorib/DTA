# Section 3.4 Case Study: Ligand Ranking within Sequence-Defined Test Groups

## Scope and status

This case study describes previously generated LP-PDBBind official test predictions. It adds
no training, checkpoint selection, or parameter tuning. All seven models are evaluated on the
same 4,291-complex intersection of the fixed full early-fusion model and six external model
prediction archives. The analysis is retrospective and descriptive; it is not a new blind test.

The local LP-PDBBind index does not contain UniProt accessions. Complexes are therefore grouped
by exact normalized full-chain sequence, preserving chain boundaries. Each group is identified
by a SHA-256 sequence prefix and a representative PDB entry. This is an operational sequence
grouping and is not an accession-level protein-family assignment.

Before comparing model rankings, we retained groups with at least 15 common test complexes and
an experimental affinity span of at least 2.0 log units. Twenty groups meet both criteria.
Within each group, we calculate Spearman's rank correlation between experimental pAffinity and
predicted affinity. The macro mean is the unweighted average across the 20 groups. The win count
reports how often each model has the highest Spearman correlation. The 95% intervals in Table 2
are percentile bootstrap intervals based on 1,000 resamples of complexes within each group;
they are reported for the full early-fusion model only.

## Manuscript text

### 3.4 Case study: ligand ranking within individual sequence-defined groups

To characterize ligand ranking within individual protein sequences, we grouped the 4,291
complexes shared by the fixed full early-fusion model and six external prediction archives by
exact normalized full-chain sequence. Twenty groups contained at least 15 common test complexes
and spanned at least 2.0 pAffinity units. Across these groups, the macro-averaged within-group
Spearman correlation was 0.420 for the full early-fusion model and 0.385 for GraphDTA, the
external model with the highest macro-averaged correlation. The full model achieved the highest
correlation in 5 of the 20 groups. Performance varied across groups, as shown in Table 2. These
results summarize model behavior on the previously evaluated official test predictions.

The largest qualifying group, identified by representative PDB entry 1AQ7, contained 171
complexes with pAffinity values from 1.31 to 10.00. Its measurements comprised 99 Ki, 47 Kd, and
25 IC50 labels. The full early-fusion model achieved a Spearman correlation of 0.766 (95% CI:
0.689–0.824) and a C-index of 0.781. GraphDTA achieved a Spearman correlation of 0.677 (95% CI:
0.600–0.740) and a C-index of 0.728; TankBind's Spearman correlation was 0.772. The overlap
between the ten most potent measured ligands and the ten highest-ranked predictions was 1/10
for both the full model and GraphDTA. Figure 4a presents the full model and the macro-best
external baseline for this group; Table 2 reports all seven models.

## Figure captions

**Fig. 4.** Retrospective ranking analysis for the largest qualifying sequence-defined group
in the LP-PDBbind official test set, represented by PDB entry 1AQ7. (a) Predicted versus
experimental pAffinity for 171 complexes from this group, comparing the full early-fusion
model with GraphDTA, the external model with the highest macro-averaged Spearman correlation
across the 20 qualifying groups. Annotations report within-group Spearman correlation, its
complex-level bootstrap 95% interval, C-index, and top-10 overlap. The dashed diagonal denotes
perfect agreement. (b) Fixed-checkpoint pair-pooling readout for the 1AQ7 complex. Pocket
residues are colored by the sum of learned pair-pooling weights over ligand atoms for the 96
distance-selected residue–ligand pairs; ligand atoms and bonds are shown for spatial reference.
The five highest-weight residues are labeled by chain ordinal and sequence position. This panel
is a qualitative readout of the model's pooling weights.

**Table 2.** Within-group ligand ranking on the LP-PDBbind official test set. Groups are defined
by exact normalized full-chain sequence and retained when they contain at least 15 common test
complexes with an experimental affinity span of at least 2.0 log units. The table reports the
representative PDB entry, group size, affinity span, assay-label composition, Spearman
correlation for each model, and the full model's complex-level bootstrap 95% interval. The
macro-mean and win-count rows summarize the 20 groups.

## Structure-readout experiment for Fig. 4b

The model first selects up to 96 valid residue–ligand pairs by the existing geometric
distance-based top-k rule. Its pair-token Transformer processes those selected pairs; a
separate scalar score layer then produces logits whose masked softmax gives pair-pooling
weights. The experiment records these weights from the fixed full early-fusion checkpoint and
sums them over ligand atoms to obtain one weight per pocket residue. It does not interpret
Transformer self-attention weights, compute hydrogen-bond or hydrophobic-contact labels, or
alter the model.

One inference was run on the 1AQ7 test complex with affinity labels removed from the model
batch. The fixed checkpoint selected 96 valid residue–ligand pairs. Their masked-softmax
pooling weights sum to 1.00000002; after aggregation by residue, positions 174 and 193 had the
largest weights (0.2414 and 0.1694), and the five highest-weight residues together accounted
for 0.5973. The run made no optimizer updates and left the model state unchanged. The output
includes pair-level and residue-level CSV files, a 3D Matplotlib figure, and a summary with
checkpoint identity and weight checks. The available complex cache stores pocket coordinates
and sequence positions rather than depositor residue numbering, so the plot labels chain
ordinal and sequence position. These weights summarize the model's pooling readout and do not
establish a causal or chemical interaction mechanism.

To reproduce the readout on GPU 7 from the project root:

```bash
bash experiments/lp_pdbbind/case_study_v1/run_capture_gpu7.sh
```

Expected outputs:

- `experiments/lp_pdbbind/case_study_v1/results/structure_readout_1aq7/figure_4b.png`
- `experiments/lp_pdbbind/case_study_v1/results/structure_readout_1aq7/residue_weights.csv`
- `experiments/lp_pdbbind/case_study_v1/results/structure_readout_1aq7/selected_pair_weights.csv`
- `experiments/lp_pdbbind/case_study_v1/results/structure_readout_1aq7/summary.json`

## Generated quantitative artifacts

- Table 2: `experiments/lp_pdbbind/case_study_v1/results/table_2.md`
- Machine-readable values and input hashes: `experiments/lp_pdbbind/case_study_v1/results/summary.json`
- Full per-group data: `experiments/lp_pdbbind/case_study_v1/results/target_ranking.csv`
- Fig. 4a: `experiments/lp_pdbbind/case_study_v1/results/figure_4a.png`
