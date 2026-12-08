# Stage 1 preparation and execution status

CPU checks and fresh GPU inference have passed. All 4,291 requested interaction
annotations completed with no parsing failures. Stage 1 remains incomplete:
Case A has no eligible complexes under the specified criteria; Case B has 15
saved pairs (27 Tier-2 hits). See `FEEDBACK_FOR_WRITING.md` for the actual results.

Fresh common-set prediction metrics (exactly matching the archived predictions):

| Model | CI | RMSE | MAE | Pearson | Spearman |
| --- | --- | --- | --- | --- | --- |
| 1d | 0.676976 | 1.497488 | 1.176029 | 0.536513 | 0.505200 |
| 3d | 0.670857 | 1.483860 | 1.164672 | 0.533960 | 0.488467 |
| full | 0.689944 | 1.439753 | 1.137137 | 0.569519 | 0.541239 |

No GPU rerun is needed. Sealed predictions are unchanged. CPU selection/report
processing has been rerun after repairing ligand metadata from the original
model-input LMDB; fingerprint coverage is now 11,037 / 11,037 training ligands.
The CSV had 264 missing SMILES and 2 invalid SMILES (1g42, 3e6v); all 266 were
recovered, with graph agreement and per-record provenance recorded separately.

Full and 3D-only both contain four 8-head geometry attention layers. PLIP and PyMOL are absent; RDKit/cache geometry fallback and PyMOL script generation are used.

The best Full layer's mean pair AUROC is 0.459445, matched 3D-only is 0.493284,
and distance is 0.924350. Of the 39 Case-A prediction-qualified Tier-2 complexes,
the maximum AUROC is 0.651724, below 0.75. Selection thresholds are unchanged.
The overall mechanism figure and Case-B preview are available; there is no
eligible Case-A preview. Stage 2 final figures require human-selected PDB IDs.

## Geometry hook correction (2026-12-08)

The initial GPU attempt failed before first-batch output: Full uses `msa_pair_expert_v11.GeometryAttentionBlock` with nested `attention`, while 3D-only uses `msa_pocket_expert_v9.GeometryAttentionBlock`. The old hook and small fixture assumed only the latter.

The corrected hook reads executed Softmax weights at the appropriate attention dropout input. Real six-sample Full and 3D-only CPU FP32 forwards preserve final predictions bitwise; all four attention tensors match. BF16 checks pass for all four actual geometry blocks using real layer inputs. Installed CPU MHA/encoder dtype handling prevents whole-model CPU BF16 evaluation; the original whole-model GPU BF16 equality checks remain enabled for the user rerun. Model definitions and weights were not modified. Verification is recorded in `cpu_hook_check_full.json` and `cpu_hook_check_3d.json`.
