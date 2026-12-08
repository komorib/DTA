# Stage 1B CPU preparation record

This is a preparation/check record. Formal Stage 1B results require the GPU pipeline; final completion is recorded in stage1b_status.json.

## Real-checkpoint intervention checks

Passed: scoped memory masks, exact retained/removed bias components across four blocks, both local residue-mask definitions, hook restoration, model state and sealed Stage 1 files.

## Original PDB author numbering

| PDB | Pocket mapped / total | Full-chain mapped / total |
| --- | --- | --- |
| 3zm6 | 84 / 84 | 454 / 454 |
| 4gkh | 58 / 58 | 248 / 248 |
| 4mq6 | 81 / 81 | 289 / 289 |
| 1o37 | 69 / 69 | 223 / 223 |
| 1ghz | 59 / 59 | 223 / 223 |
| 1k1j | 67 / 67 | 223 / 223 |
| 1pph | 65 / 65 | 223 / 223 |

## Actual cached Case A ligands

| PDB | Heavy atoms | Formula | Raw SDF graph matches | Canonical model-input SMILES |
| --- | --- | --- | --- | --- |
| 3zm6 | 43 | C27H25Cl2N8O4S2+ | True | N#Cc1c(NC(=O)c2cc(S(=O)(=O)N3CCOCC3)c(Cl)cc2Cl)sc2c1CC[NH+](Cc1ccc(-c3nn[nH]n3)cc1)C2 |
| 4gkh | 24 | C19H19N5 | True | CC(C)(C)n1nc(-c2cccc3ccccc23)c2c(N)ncnc21 |
| 4mq6 | 28 | C19H17N2O6S- | True | COc1ccc2c(c1)cc(C(=O)NS(=O)(=O)c1ccc(C)cc1)n2CC(=O)[O-] |

4gkh matches the specified 1-NA-PP1 graph. All 483 pocket residues have original author numbering. Both requested occlusions cover 966 residue interventions. The 30 fixed-width distal windows are saved.

## CPU statistics checks

Passed: delta signs, strict >0.25 shift, strict <0.40 OOD membership, singleton/empty subsets and all-zero-change Wilcoxon handling.

## Isolated report and package checks

Passed: all five report sections, 42 single-case prediction rows, 12 paired-gap rows, 24 statistics rows, empty-subset/null-effect handling, and merged ZIP CRC/SHA/inventory checks. Test tables were generated only in an isolated `/tmp` directory; they are not experimental results. Evidence: `output_pipeline_check.json`.

## Actual-train OOD similarity preparation

Completed all 4,291 common-test samples against the actual 11,037 training samples. Output SHA256, full test membership, finite [0,1] ranges, and both witness IDs belonging to the actual training set were checked. Exact alignment and fingerprint conventions are recorded in `actual_train_similarity_provenance.json`.

| Subset | N |
| --- | --- |
| all_common_test | 4291 |
| protein_lt040 | 1234 |
| ligand_lt040 | 2590 |
| both_lt040 | 723 |

## GPU command

```bash
cd /home/user/wangzhiwen/GerNA-Bind
bash scripts/case_study/run_stage1b_gpu7.sh
```

The script chains six-condition inference, both occlusion definitions, actual-train OOD stratification, the five-section V2 report and one full Stage 1 + Stage 1B archive.
