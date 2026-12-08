# Stage 1 preparation status

CPU preparation and checks have passed. GPU inference has not been run.

Archived common-set prediction metrics (not fresh inference):

| Model | CI | RMSE | MAE | Pearson | Spearman |
| --- | --- | --- | --- | --- | --- |
| 1d | 0.676976 | 1.497488 | 1.176029 | 0.536513 | 0.505200 |
| 3d | 0.670857 | 1.483860 | 1.164672 | 0.533960 | 0.488467 |
| full | 0.689944 | 1.439753 | 1.137137 | 0.569519 | 0.541239 |

Run from the project root:

```bash
bash scripts/case_study/run_extract_gpu7.sh
```

This runs GPU extraction, verifies fresh predictions, then executes CPU statistics, case selection, previews and the six-section feedback report. A failed gate stops execution.

Full and 3D-only both contain four 8-head geometry attention layers. PLIP and PyMOL are absent; RDKit/cache geometry fallback and PyMOL script generation are used.

No formal mechanism results or selected case IDs are available yet. Stage 2 final case-specific figures require human-selected PDB IDs.
