# Section 3.4 case study

The experiment specification is `CASE_STUDY_PLAN.md` at the repository root.
All outputs use `results/case_study/`. The final model and weights are fixed.

## Current execution

CPU audit and real six-sample loader/checkpoint checks have passed for Full,
1D-only and 3D-only. Archived Full predictions reproduce all five manuscript
metrics on the sealed 4,291-ID intersection. Fresh GPU inference has now passed:
Full/1D/3D predictions exactly match their archives (maximum difference 0).
All 4,291 interaction annotations completed. The current Case A list is empty
because no prediction-qualified complex reaches the prespecified AUROC >=0.75;
this keeps Stage 1 incomplete even though inference and annotation succeeded.

From the original project workspace, run GPU 7 inference:

```bash
bash scripts/case_study/run_extract_gpu7.sh
```

The launcher runs Full, 1D-only and 3D-only in separate Python processes. Each
uses its original 4,751-sample test order, batch size 6, BF16 autocast, exact
training-label normalization constants, strict checkpoint loading and frozen
EMA-selected state. Attention is collected for the common 4,291 IDs.

The Full and 3D-only forwards are executed both without and with read-only
hooks, with bitwise equality required for final predictions. Hooks reconstruct
cross-modal attention from the module inputs and weights; the original forward
and its optimized attention path remain untouched. Cross-modal softmax scores
use float intermediates for low precision Q/K. Geometry attention is read
directly from the executed Softmax tensor passed to attention dropout, supporting
both Full's nested AttentionUpdate and 3D-only's direct block implementation.
Per-sample padding is removed explicitly; the
molecule token is at the *batch-padded* full-chain length.

Each model must reproduce its archived predictions within 1e-5, and Full must
reproduce the five manuscript common-set metrics within 1e-4. A mismatch stops
execution. Successful model runs are resumable; partial model runs are rerun.

The GPU launcher automatically continues with CPU analysis after all prediction
gates pass. To rerun CPU analysis separately after successful extraction:

```bash
bash scripts/case_study/run_analysis_cpu.sh
```

This runs gated mechanism statistics, tiered selection, preview plotting and
`FEEDBACK_FOR_WRITING.md` generation. It never invokes GPU or model inference.
No formal report is generated from archived predictions alone.

When only ligand metadata or selection/report code changes, reuse the validated
inference and completed Phase-2 statistics by running `03_select_cases.py`,
`04_plot_fig4.py`, then `05_build_feedback_report.py` with the same Python.

## Outputs and interpretation

- `environment_audit.json`: checkpoints, source paths, dependencies, input
  hashes, exact normalization constants and archived cohort metrics.
- `all_test_predictions.parquet`: fresh Full/1D/3D predictions, fixed external
  predictions, labels and explicitly named official-reference metadata.
- `cross_modal_summary.parquet`: raw/value-weighted distributions and
  length-adjusted densities for each sample and G/P/L query type.
- `mechanistic_stats.json`: pair/residue AUROC, AUPRC, EF, paired Wilcoxon
  comparisons, head-scale statistics, annotation coverage and failures.
- `case_a_candidates.csv`, `case_b_candidates.csv`: exploratory candidate
  lists, selected layer and actual tier recorded in `case_selection.json`.
- `candidate_train_similarities.json`: exact candidate sequence identity and
  Morgan similarity against the actual 11,037-entry model-training manifest.
- `resolved_ligand_metadata.parquet`, `ligand_metadata_coverage.json`: separate
  analysis metadata, original CSV validity, LMDB recovery sources/record hashes,
  recovered/unresolved counts and complete training fingerprint coverage.
  Missing/placeholder values are never parsed as the literal SMILES `nan`.
  Recovery uses the original cached ligand graph/SMILES, without changing model
  inputs or rewriting the hashed inference table. An unresolved training ligand
  stops selection instead of silently reducing the similarity reference.
- `detailed_npz/`: attention curves, interface attention, exact heavy-atom
  distances, geometric labels and cache chain/sequence/atom mappings.
- `previews/`: top-ranked preview panels and PyMOL rendering script. PyMOL
  rendering is not claimed performed when PyMOL is unavailable.
- `FEEDBACK_FOR_WRITING.md`: all six requested sections; `stage1_status.json`
  states whether work is complete and lists unmet selection/processing items.
  Empty Case A CSVs retain their column headers. Case-A prediction-filter
  attrition, evaluated AUROCs and the maximum AUROC are recorded; empty results
  never trigger an unapproved threshold change or an ineligible preview.

RDKit/cache-based geometric detection is used when PLIP is absent. Thresholds,
cached atom/residue provenance, missing metal-ion scope and annotation failures
are recorded. Geometric candidate contacts are not mislabeled as PLIP output.
Top-k enrichment gives fractional credit to ties. Protein-query density ratios
are undefined for a pocket containing the entire sequence, and are omitted
from that statistic while all attention masses remain included.

The Phase-2 annotation workload is determined by a warmed 20-structure timing
pilot. If mean time is below 0.1 seconds, all common structures are analyzed;
otherwise 500 are sampled from ten equal-size affinity quantiles with seed
20261001. Candidate details outside that analysis cohort are evaluated
separately and do not enter the Phase-2 test-set significance estimates.

Per-complex files under `inference/full/` and `inference/3d/` are temporary
capture intermediates needed until candidate selection. They are not final
publication artifacts; retained analysis/candidate arrays are under
`detailed_npz/`. Do not remove intermediates before Phase 3 succeeds.

The supplied coldness table compares against all official training rows. Its
columns are suffixed `_official`; they are not silently relabeled as similarity
to the actual model-training subset. Case B's cold-ligand fallback must use
matching frozen model architecture and split provenance. If the fallback is
triggered before those inputs are verified, the report remains incomplete.

## Final figures after human case selection

```bash
/home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python \
  scripts/case_study/04_plot_fig4.py --case_a PDBID --case_b PDBA,PDBB
```

Do not execute final case-specific figure selection before the user confirms
the PDB IDs. PDFs are vector graphics with 350-DPI raster components. The PML
uses exported cache chain sequence positions, not original author numbering.

## CPU verification

```bash
PYTHON=/home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python
$PYTHON scripts/case_study/00_env_audit.py
$PYTHON scripts/case_study/check_cpu.py --model full
$PYTHON scripts/case_study/check_cpu.py --model 1d
$PYTHON scripts/case_study/check_cpu.py --model 3d
$PYTHON scripts/case_study/check_postprocessing.py
$PYTHON scripts/case_study/check_ligand_metadata.py
```

Postprocessing checks use clearly isolated synthetic fixtures in `/tmp`, never
formal experiment outputs. Runtime dependencies are numpy, pandas, scipy,
scikit-learn, torch, rdkit, biopython, lmdb, matplotlib, Pillow and pyarrow.
All GPU commands remain user-operated.

`check_cpu.py` checks actual six-sample Full/3D-only model forwards in FP32,
plus all four actual geometry blocks in BF16 using real layer inputs. The
installed PyTorch's CPU MHA/encoder dtype handling does not support whole-model
BF16 evaluation; whole-model BF16 prediction equality is checked on GPU by the
unchanged production extraction checks. CPU checks require bitwise-equal final
FP32 predictions and BF16 block outputs with/without hooks, exact agreement
with executed attention tensors, correct padding and output slicing, and
unchanged model state. The small Full fixture uses the actual
instantiated block class. The resulting `cpu_hook_check_full.json` and
`cpu_hook_check_3d.json` record the concrete implementation and hook-code hash.
