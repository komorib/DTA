# LP-PDBBind case study v1

This case study evaluates within-sequence ligand ranking from the existing LP-PDBBind
official test predictions. It performs no training or checkpoint selection.

## Completed analysis

- Seven-model common test set: 4,291 complexes.
- Groups: exact normalized full-chain sequence; 20 groups pass `n >= 15` and pAffinity span
  `>= 2.0`.
- Macro mean within-group Spearman: full early fusion 0.4205; GraphDTA 0.3851.
- Full early fusion has the highest within-group Spearman in 5/20 groups.
- Largest group: representative PDB 1AQ7, 171 complexes, pAffinity span 1.31–10.00.
- 1AQ7 group Spearman: full model 0.766 (complex bootstrap 95% CI 0.689–0.824), GraphDTA
  0.677, and TankBind 0.772.

The local index has no UniProt accession, so group identifiers are SHA-256 prefixes of exact
normalized full-chain sequences. The analysis is a retrospective description of an already
evaluated test set.

## Files

- `analyze_target_ranking.py`: computes Table 2, Fig. 4a, target-level CSV, and input-hash summary
  from fixed prediction archives.
- `results/table_2.md`, `results/target_ranking.csv`, `results/summary.json`,
  `results/figure_4a.png`: generated quantitative outputs.
- `capture_pair_pool_gpu7.py`: one fixed-checkpoint inference that captures the model's learned
  pair-pooling readout for PDB 1AQ7. It checks the checkpoint, manifest, and molecule-cache
  identities against the completed fixed-model test summary and removes labels before forward.

## Fig. 4b readout

The fixed-checkpoint readout was captured on GPU 7 for the 1AQ7 test complex, with affinity
labels removed from the model batch. It records the original distance top-k selection of 96
residue–ligand pairs and the model's masked-softmax pair-pooling weights. The pair weights sum to
1.00000002; the five highest-weight residues account for 0.5973 after aggregation by residue.
The model state was unchanged and no optimizer steps were taken. The readout is qualitative and
does not by itself establish a causal or chemical interaction mechanism.

To reproduce it, activate the `gernabind` environment and execute from the repository root:

```bash
bash experiments/lp_pdbbind/case_study_v1/run_capture_gpu7.sh
```

The output is in `results/structure_readout_1aq7/`. This is a pair-pooling visualization; the
weights are not Transformer self-attention values.
