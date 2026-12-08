# Section 3.4 experiment feedback

Stage 1 status: incomplete; outstanding items are listed in Section F.

Fresh inference passed. Interaction annotations: 4291 / 4291 requested. Case A: 0 saved; Case B: 15 saved. An empty Case A is a selection result, not an inference crash. Thresholds have not been changed.

## Section A: 环境与校验摘要

| model | checkpoint | sha256 | four_geometry_layers |
| --- | --- | --- | --- |
| 1d | /home/user/wangzhiwen/GerNA-Bind/.codex_runtime/modality-ablation-lp-v1-gpu7/1d_only/best.pt | 35038eaa3516d69b7a27713fb9472fac89926d2dbb9b8b1b7203c4082635baab | False |
| 3d | /home/user/wangzhiwen/GerNA-Bind/.codex_runtime/modality-ablation-lp-v1-gpu7/3d_only/best.pt | 2286e5b9139132a913d4c6dda82d3af999e375dc1e1b7b1d49382b59a3d757f3 | True |
| full | /home/user/wangzhiwen/GerNA-Bind/.codex_runtime/molformer-early-kv-gpu7-20261112_222241-63318/aligned_msa/best.pt | f5ecc499732ad62503b73b64d1488b1aa19032c052208d33ee6db4c2dee437ad | True |


Fresh inference reproduces the manuscript Full metrics within 1e-4. The checkpoint normalization constants are used at full precision.

| model | CI | MAE | Pearson | RMSE | Spearman |
| --- | --- | --- | --- | --- | --- |
| 1d | 0.676976 | 1.17603 | 0.536513 | 1.49749 | 0.5052 |
| 3d | 0.670857 | 1.16467 | 0.53396 | 1.48386 | 0.488467 |
| full | 0.689944 | 1.13714 | 0.569519 | 1.43975 | 0.541239 |


Manuscript reference: CI=0.6899, RMSE=1.4398, MAE=1.1371, Pearson=0.5695, Spearman=0.5412.

Annotations: RDKit geometric rules on model-input heavy atoms. N_evaluated=4291 / N_requested=4291.

| type | rule |
| --- | --- |
| distance | minimum protein residue heavy-atom to ligand atom distance; atom order unchanged |
| halogen_bond | ligand C-X to protein acceptor; X...acceptor <=3.5 A and C-X...acceptor >=150 degrees |
| hbond | cached donor/acceptor flags on N/O/F; donor-acceptor <=3.5 A; H angle >=120 degrees when explicit donor H coordinates are present |
| hydrophobic | cached nonpolar protein carbon vs ligand hydrophobic carbon/halogen; <=4.0 A |
| interpretation | rule-based geometric interaction candidates, not experimentally validated bonds |
| metal_coordination | not annotated: standard-protein cache omits external metal ions |
| numbering | chain IDs and zero-based sequence positions from cache; original PDB author numbering is unavailable |
| pi_stacking | aromatic ring centroids <=5.5 A; acute normal angle <=30 or >=60 degrees |
| salt_bridge | Arg/Lys/His positive sidechain N vs negative ligand; Asp/Glu sidechain O vs positive ligand; <=4.0 A |
| tool | RDKit/BioPython-compatible heavy-atom geometry on original model-input coordinates |


## Section B: 测试集级跨模态全局检索结果（Full, N=4,291）

### raw

| Query | in_pocket | distal_non_pocket | t_mol | mean_pocket_length_ratio | density_ratio_mean | density_ratio_median | protein_side_distal_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G | 0.251871 ± 0.106380 (median 0.242140) | 0.545118 ± 0.114736 (median 0.559310) | 0.203012 ± 0.087816 (median 0.174437) | 0.247981 | 1.49939 | 1.41684 | 0.684767 |
| P | 0.264941 ± 0.121775 (median 0.260874) | 0.542897 ± 0.135058 (median 0.555585) | 0.192162 ± 0.085754 (median 0.179007) | 0.247981 | 1.64574 | 1.55616 | 0.671296 |
| L | 0.308149 ± 0.154212 (median 0.307894) | 0.383150 ± 0.138663 (median 0.367293) | 0.308701 ± 0.129408 (median 0.274778) | 0.247981 | 3.1789 | 2.32535 | 0.562157 |


### value_weighted

| Query | in_pocket | distal_non_pocket | t_mol | mean_pocket_length_ratio | density_ratio_mean | density_ratio_median | protein_side_distal_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G | 0.249773 ± 0.106853 (median 0.239017) | 0.542742 ± 0.115174 (median 0.557206) | 0.207485 ± 0.091456 (median 0.179693) | 0.247981 | 1.49454 | 1.40597 | 0.685874 |
| P | 0.264502 ± 0.122136 (median 0.260391) | 0.539459 ± 0.135958 (median 0.552459) | 0.196039 ± 0.088348 (median 0.182363) | 0.247981 | 1.6602 | 1.56526 | 0.670228 |
| L | 0.308580 ± 0.154945 (median 0.308903) | 0.382481 ± 0.138801 (median 0.367178) | 0.308939 ± 0.130853 (median 0.274301) | 0.247981 | 3.19086 | 2.33915 | 0.561677 |


## Section C: 界面注意力识别非共价相互作用的富集结果

Labels describe geometric interaction candidates. Pair-level uses minimum residue-heavy-atom distance ≤6 Å. Degenerate binary-label complexes are excluded separately at each granularity. EF uses fractional credit for ties at the top-k boundary.

### pair

| scorer | N | Mean AUROC | Mean AUPRC | Mean EF@10 |
| --- | --- | --- | --- | --- |
| 3d_layer1 | 4291 | 0.438386 | 0.133922 | 0.642914 |
| 3d_layer2 | 4291 | 0.466578 | 0.13978 | 0.623017 |
| 3d_layer3 | 4291 | 0.493284 | 0.14988 | 0.72383 |
| 3d_layer4 | 4291 | 0.482502 | 0.146019 | 0.682842 |
| 3d_mean | 4291 | 0.456521 | 0.137235 | 0.614382 |
| distance | 4291 | 0.92435 | 0.640531 | 5.18846 |
| full_layer1 | 4291 | 0.422119 | 0.131434 | 0.641455 |
| full_layer2 | 4291 | 0.421596 | 0.132676 | 0.691495 |
| full_layer3 | 4291 | 0.459445 | 0.141861 | 0.698277 |
| full_layer4 | 4291 | 0.431097 | 0.136696 | 0.759668 |
| full_mean | 4291 | 0.427047 | 0.133476 | 0.643702 |


### residue

| scorer | N | Mean AUROC | Mean AUPRC | Mean EF@5 |
| --- | --- | --- | --- | --- |
| 3d_layer1 | 4291 | 0.496984 | 0.216403 | 1.1309 |
| 3d_layer2 | 4291 | 0.466917 | 0.206745 | 1.07712 |
| 3d_layer3 | 4291 | 0.505107 | 0.216412 | 1.13104 |
| 3d_layer4 | 4291 | 0.495032 | 0.216119 | 1.11249 |
| 3d_mean | 4291 | 0.490709 | 0.213689 | 1.10878 |
| distance | 4291 | 0.97978 | 0.879149 | 5.66631 |
| full_layer1 | 4291 | 0.442786 | 0.190246 | 0.935072 |
| full_layer2 | 4291 | 0.436844 | 0.187137 | 0.964375 |
| full_layer3 | 4291 | 0.460787 | 0.197816 | 1.00351 |
| full_layer4 | 4291 | 0.448533 | 0.195176 | 0.955611 |
| full_mean | 4291 | 0.444324 | 0.190564 | 0.946987 |


Pair-level mean AUROC: full_layer3=0.459445; 3d_layer3=0.493284; distance=0.924350.

Under these geometric interaction labels, the current results do not support more accurate interaction identification by Full attention than the matched 3D-only layer or distance baseline. The geometric labels themselves include distance thresholds.

| baseline | full | granularity | mean_difference | metric | n | p_two_sided |
| --- | --- | --- | --- | --- | --- | --- |
| distance | full_layer1 | pair | -0.502232 | AUROC | 4291 | 0 |
| distance | full_layer1 | pair | -0.509098 | AUPRC | 4291 | 0 |
| distance | full_layer1 | pair | -4.54701 | EF | 4291 | 0 |
| 3d_layer1 | full_layer1 | pair | -0.0162671 | AUROC | 4291 | 2.81906e-29 |
| 3d_layer1 | full_layer1 | pair | -0.00248775 | AUPRC | 4291 | 0.00334957 |
| 3d_layer1 | full_layer1 | pair | -0.00145871 | EF | 4291 | 0.434012 |
| distance | full_layer2 | pair | -0.502754 | AUROC | 4291 | 0 |
| distance | full_layer2 | pair | -0.507856 | AUPRC | 4291 | 0 |
| distance | full_layer2 | pair | -4.49697 | EF | 4291 | 0 |
| 3d_layer2 | full_layer2 | pair | -0.0449816 | AUROC | 4291 | 2.65086e-153 |
| 3d_layer2 | full_layer2 | pair | -0.0071044 | AUPRC | 4291 | 1.02982e-43 |
| 3d_layer2 | full_layer2 | pair | 0.0684786 | EF | 4291 | 3.12839e-05 |
| distance | full_layer3 | pair | -0.464905 | AUROC | 4291 | 0 |
| distance | full_layer3 | pair | -0.498671 | AUPRC | 4291 | 0 |
| distance | full_layer3 | pair | -4.49018 | EF | 4291 | 0 |
| 3d_layer3 | full_layer3 | pair | -0.0338385 | AUROC | 4291 | 2.07443e-70 |
| 3d_layer3 | full_layer3 | pair | -0.00801952 | AUPRC | 4291 | 4.13554e-33 |
| 3d_layer3 | full_layer3 | pair | -0.0255535 | EF | 4291 | 0.205382 |
| distance | full_layer4 | pair | -0.493253 | AUROC | 4291 | 0 |
| distance | full_layer4 | pair | -0.503835 | AUPRC | 4291 | 0 |
| distance | full_layer4 | pair | -4.42879 | EF | 4291 | 0 |
| 3d_layer4 | full_layer4 | pair | -0.0514051 | AUROC | 4291 | 8.9447e-145 |
| 3d_layer4 | full_layer4 | pair | -0.00932222 | AUPRC | 4291 | 2.39255e-40 |
| 3d_layer4 | full_layer4 | pair | 0.076826 | EF | 4291 | 7.97756e-07 |
| distance | full_mean | pair | -0.497303 | AUROC | 4291 | 0 |
| distance | full_mean | pair | -0.507056 | AUPRC | 4291 | 0 |
| distance | full_mean | pair | -4.54476 | EF | 4291 | 0 |
| 3d_mean | full_mean | pair | -0.0294741 | AUROC | 4291 | 1.22132e-74 |
| 3d_mean | full_mean | pair | -0.00375959 | AUPRC | 4291 | 1.06242e-15 |
| 3d_mean | full_mean | pair | 0.0293198 | EF | 4291 | 0.091076 |
| distance | full_layer1 | residue | -0.536994 | AUROC | 4291 | 0 |
| distance | full_layer1 | residue | -0.688903 | AUPRC | 4291 | 0 |
| distance | full_layer1 | residue | -4.73124 | EF | 4291 | 0 |
| 3d_layer1 | full_layer1 | residue | -0.0541974 | AUROC | 4291 | 2.07309e-116 |
| 3d_layer1 | full_layer1 | residue | -0.0261565 | AUPRC | 4291 | 6.6376e-69 |
| 3d_layer1 | full_layer1 | residue | -0.195831 | EF | 4291 | 2.05825e-16 |
| distance | full_layer2 | residue | -0.542936 | AUROC | 4291 | 0 |
| distance | full_layer2 | residue | -0.692012 | AUPRC | 4291 | 0 |
| distance | full_layer2 | residue | -4.70194 | EF | 4291 | 0 |
| 3d_layer2 | full_layer2 | residue | -0.0300735 | AUROC | 4291 | 1.99974e-46 |
| 3d_layer2 | full_layer2 | residue | -0.0196086 | AUPRC | 4291 | 5.32098e-38 |
| 3d_layer2 | full_layer2 | residue | -0.112745 | EF | 4291 | 9.70141e-06 |
| distance | full_layer3 | residue | -0.518993 | AUROC | 4291 | 0 |
| distance | full_layer3 | residue | -0.681333 | AUPRC | 4291 | 0 |
| distance | full_layer3 | residue | -4.6628 | EF | 4291 | 0 |
| 3d_layer3 | full_layer3 | residue | -0.0443207 | AUROC | 4291 | 3.89079e-87 |
| 3d_layer3 | full_layer3 | residue | -0.0185959 | AUPRC | 4291 | 9.18336e-40 |
| 3d_layer3 | full_layer3 | residue | -0.127532 | EF | 4291 | 2.74753e-06 |
| distance | full_layer4 | residue | -0.531247 | AUROC | 4291 | 0 |
| distance | full_layer4 | residue | -0.683973 | AUPRC | 4291 | 0 |
| distance | full_layer4 | residue | -4.7107 | EF | 4291 | 0 |
| 3d_layer4 | full_layer4 | residue | -0.0464995 | AUROC | 4291 | 1.31229e-69 |
| 3d_layer4 | full_layer4 | residue | -0.0209432 | AUPRC | 4291 | 1.06335e-44 |
| 3d_layer4 | full_layer4 | residue | -0.156879 | EF | 4291 | 2.75197e-10 |
| distance | full_mean | residue | -0.535457 | AUROC | 4291 | 0 |
| distance | full_mean | residue | -0.688585 | AUPRC | 4291 | 0 |
| distance | full_mean | residue | -4.71933 | EF | 4291 | 0 |
| 3d_mean | full_mean | residue | -0.0463853 | AUROC | 4291 | 3.38047e-86 |
| 3d_mean | full_mean | residue | -0.0231257 | AUPRC | 4291 | 4.73255e-51 |
| 3d_mean | full_mean | residue | -0.16179 | EF | 4291 | 1.31285e-09 |


P values are two-sided paired Wilcoxon tests, unadjusted across the prespecified layer/metric comparisons.

Layer used for exploratory case selection: full_layer3.

| all_heads_nonzero | heads | layer | max | mean | min | sd |
| --- | --- | --- | --- | --- | --- | --- |
| True | [1.0017842054367065, 1.0011377334594727, 1.0013614892959595, 1.0044337511062622, 1.0012149810791016, 1.0015028715133667, 0.9986677765846252, 1.0016916990280151] | 1 | 1.00443 | 1.00147 | 0.998668 | 0.00145655 |
| True | [1.002648115158081, 1.0018901824951172, 1.0020402669906616, 1.0014500617980957, 1.002744436264038, 0.9991400241851807, 0.9983198046684265, 0.9993925094604492] | 2 | 1.00274 | 1.00095 | 0.99832 | 0.00162196 |
| True | [1.0023820400238037, 1.0016876459121704, 1.0022729635238647, 1.0029220581054688, 1.0035755634307861, 0.9985993504524231, 0.9995026588439941, 1.0015088319778442] | 3 | 1.00358 | 1.00156 | 0.998599 | 0.00158582 |
| True | [1.0042308568954468, 1.001611590385437, 1.0013240575790405, 0.9992647171020508, 1.0020731687545776, 1.0012966394424438, 0.9996841549873352, 1.001634120941162] | 4 | 1.00423 | 1.00139 | 0.999265 | 0.001418 |


## Section D: Case A 候选清单（Top-10）

Tier 2. Hit counts: {"A_tier1": 0, "A_tier2": 0, "B_tier1": 2, "B_tier2": 27}.

Training similarities in train_max_seq_id / train_max_tanimoto use the actual 11,037 model-training samples; columns ending in _official use the supplied larger official training reference.

No eligible rows.


| tier | criterion | cumulative_remaining |
| --- | --- | --- |
| tier1 | abs_err_full <= 0.35 | 849 |
| tier1 | abs_err_1d >= 1.0 | 76 |
| tier1 | abs_err_3d >= 1.0 | 38 |
| tier1 | abs_err_TANKBind >= 1.0 | 15 |
| tier1 | abs_err_CASTER >= 1.0 | 6 |
| tier1 | Full pair AUROC >=0.75 | 0 |
| tier2 | abs_err_full <= 0.5 | 1210 |
| tier2 | abs_err_1d >= 0.8 | 219 |
| tier2 | abs_err_3d >= 0.8 | 125 |
| tier2 | abs_err_TANKBind >= 0.8 | 65 |
| tier2 | abs_err_CASTER >= 0.8 | 39 |
| tier2 | Full pair AUROC >=0.75 | 0 |


Case A: no eligible complexes. Tier 2 prediction filters retain 39; 39 have valid AUROC; maximum Full pair AUROC=0.651724, required >=0.75. Case A profile/PyMOL preview cannot be produced under the specified criteria.

## Section E: Case B 候选清单（Top-10 配对）

Tier 2. Source: LP-PDBBind official common test.

| source_split | target_name | sequence_hash | pdb_A | pdb_B | tanimoto_AB | smiles_A | smiles_B | delta_true | delta_full | delta_1d | y_true_A | y_true_B | y_full_A | y_full_B | y_1d_A | y_1d_B | y_3d_A | y_3d_B | y_TANKBind_A | y_TANKBind_B | y_CASTER_A | y_CASTER_B | y_3DProtDTA_A | y_3DProtDTA_B | y_GraphDTA_A | y_GraphDTA_B | y_DeepDTAGen_A | y_DeepDTAGen_B | y_AttentionMGT_A | y_AttentionMGT_B | delta_3d | delta_TANKBind | delta_CASTER | delta_3DProtDTA | delta_GraphDTA | delta_DeepDTAGen | delta_AttentionMGT | tier1 | tier2 | diff_interactions_A_only | top_diff_attended_residues_A_minus_B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LP-PDBBind official common test | hydrolase | fef138107d090c59d7bf540d8a8904e1fb5e48559210de675230fd6703101b8d | 1o3d | 1gi1 | 0.717391 | NC(=[NH2+])c1ccc2[nH]c(-c3cccc(-c4ccccc4)c3O)nc2c1 | NC(=[NH2+])c1ccc2[nH]c(-c3ccccc3O)nc2c1 | 1.66 | 1.22885 | 0.724202 | 7.13 | 5.47 | 6.3298 | 5.10095 | 6.52552 | 5.80132 | 7.38173 | 6.14967 | 5.61949 | 4.68588 | 6.22226 | 5.77993 | 6.97385 | 6.93041 | 6.43176 | 6.10756 | 5.67191 | 5.78401 | 7.63759 | 7.74064 | 1.23206 | 0.933606 | 0.442334 | 0.0434437 | 0.324208 | -0.112092 | -0.103048 | False | True | [[40, "hydrophobic"], [40, "pi_stacking"], [171, "hydrophobic"], [192, "hydrophobic"]] | [{"fullchain_position": 129, "difference": 0.4205120801925659}, {"fullchain_position": 78, "difference": 0.33153629302978516}, {"fullchain_position": 20, "difference": 0.24363493919372559}, {"fullchain_position": 22, "difference": 0.21097266674041748}, {"fullchain_position": 140, "difference": 0.2082970142364502}] |
| LP-PDBBind official common test | hydrolase | fef138107d090c59d7bf540d8a8904e1fb5e48559210de675230fd6703101b8d | 1o3c | 1gi1 | 0.717391 | NC(=[NH2+])c1ccc2[nH]c(-c3cccc(-c4ccccc4)c3O)nc2c1 | NC(=[NH2+])c1ccc2[nH]c(-c3ccccc3O)nc2c1 | 1.66 | 1.22106 | 0.724202 | 7.13 | 5.47 | 6.32201 | 5.10095 | 6.52552 | 5.80132 | 7.35972 | 6.14967 | 5.61177 | 4.68588 | 6.26173 | 5.77993 | 6.95855 | 6.93041 | 6.43176 | 6.10756 | 5.67191 | 5.78401 | 7.613 | 7.74064 | 1.21006 | 0.92589 | 0.481798 | 0.0281391 | 0.324208 | -0.112092 | -0.127641 | False | True | [[40, "hydrophobic"], [40, "pi_stacking"]] | [{"fullchain_position": 129, "difference": 0.4110393524169922}, {"fullchain_position": 78, "difference": 0.32969164848327637}, {"fullchain_position": 20, "difference": 0.24698567390441895}, {"fullchain_position": 22, "difference": 0.21469616889953613}, {"fullchain_position": 140, "difference": 0.21304702758789062}] |
| LP-PDBBind official common test | hydrolase | fef138107d090c59d7bf540d8a8904e1fb5e48559210de675230fd6703101b8d | 1o3e | 1gi6 | 0.704545 | NC(=[NH2+])c1ccc2[nH]c(-c3cccc(-c4ccccc4)c3O)cc2c1 | NC(=[NH2+])c1ccc2[nH]c(-c3ccccc3O)cc2c1 | 1.74 | 1.17156 | 0.664616 | 7.96 | 6.22 | 6.37518 | 5.20362 | 6.47143 | 5.80682 | 7.20572 | 6.37334 | 5.36275 | 4.72519 | 6.14404 | 5.82383 | 6.19191 | 5.54333 | 6.33262 | 5.97555 | 5.60062 | 5.74642 | 7.76355 | 7.71562 | 0.832374 | 0.637568 | 0.32021 | 0.648586 | 0.357075 | -0.145804 | 0.0479326 | False | True | [[40, "hydrophobic"], [40, "pi_stacking"]] | [{"fullchain_position": 78, "difference": 0.33889150619506836}, {"fullchain_position": 20, "difference": 0.24932861328125}, {"fullchain_position": 120, "difference": 0.18429267406463623}, {"fullchain_position": 18, "difference": 0.17486238479614258}, {"fullchain_position": 86, "difference": 0.16545283794403076}] |
| LP-PDBBind official common test | hydrolase | fef138107d090c59d7bf540d8a8904e1fb5e48559210de675230fd6703101b8d | 1o3f | 1gi6 | 0.704545 | NC(=[NH2+])c1ccc2[nH]c(-c3cccc(-c4ccccc4)c3O)cc2c1 | NC(=[NH2+])c1ccc2[nH]c(-c3ccccc3O)cc2c1 | 1.74 | 1.17064 | 0.664616 | 7.96 | 6.22 | 6.37426 | 5.20362 | 6.47143 | 5.80682 | 7.22772 | 6.37334 | 5.42244 | 4.72519 | 6.15687 | 5.82383 | 6.1785 | 5.54333 | 6.33262 | 5.97555 | 5.60062 | 5.74642 | 7.76362 | 7.71562 | 0.854375 | 0.697252 | 0.333036 | 0.635174 | 0.357074 | -0.145804 | 0.0480022 | False | True | [[40, "hydrophobic"], [40, "pi_stacking"]] | [{"fullchain_position": 78, "difference": 0.33949708938598633}, {"fullchain_position": 20, "difference": 0.253159761428833}, {"fullchain_position": 18, "difference": 0.177490234375}, {"fullchain_position": 86, "difference": 0.1668412685394287}, {"fullchain_position": 46, "difference": 0.16491377353668213}] |
| LP-PDBBind official common test | hydrolase | fef138107d090c59d7bf540d8a8904e1fb5e48559210de675230fd6703101b8d | 1o3g | 1gi6 | 0.704545 | NC(=[NH2+])c1ccc2[nH]c(-c3cccc(-c4ccccc4)c3O)cc2c1 | NC(=[NH2+])c1ccc2[nH]c(-c3ccccc3O)cc2c1 | 1.74 | 1.17064 | 0.664616 | 7.96 | 6.22 | 6.37426 | 5.20362 | 6.47143 | 5.80682 | 7.22772 | 6.37334 | 5.43783 | 4.72519 | 6.15686 | 5.82383 | 6.1785 | 5.54333 | 6.33262 | 5.97555 | 5.60062 | 5.74642 | 7.76362 | 7.71562 | 0.854375 | 0.712639 | 0.333035 | 0.635174 | 0.357075 | -0.145804 | 0.0480022 | False | True | [[40, "hydrophobic"], [40, "pi_stacking"]] | [{"fullchain_position": 78, "difference": 0.33949708938598633}, {"fullchain_position": 20, "difference": 0.253159761428833}, {"fullchain_position": 18, "difference": 0.177490234375}, {"fullchain_position": 86, "difference": 0.16685986518859863}, {"fullchain_position": 46, "difference": 0.16491377353668213}] |
| LP-PDBBind official common test | hydrolase | fef138107d090c59d7bf540d8a8904e1fb5e48559210de675230fd6703101b8d | 1k1j | 1pph | 0.616438 | COC(=O)C1CCN(C(=O)[C@H](Cc2cccc(C(N)=[NH2+])c2)NS(=O)(=O)c2ccc3ccccc3c2)CC1 | Cc1ccc(S(=O)(=O)N[C@@H](Cc2cccc(C(N)=[NH2+])c2)C(=O)N2CCCCC2)cc1 | 1.63 | 1.22014 | 0.781038 | 7.55 | 5.92 | 7.40373 | 6.18358 | 7.88775 | 7.10671 | 7.95375 | 7.4624 | 7.81246 | 6.77774 | 7.58481 | 7.55895 | 7.10414 | 6.48438 | 6.87104 | 7.09572 | 6.46079 | 6.14451 | 7.61581 | 7.70484 | 0.491357 | 1.03472 | 0.025857 | 0.619763 | -0.224683 | 0.316277 | -0.089026 | False | True | [[174, "hydrophobic"]] | [{"fullchain_position": 168, "difference": 0.2782992124557495}, {"fullchain_position": 128, "difference": 0.26606619358062744}, {"fullchain_position": 26, "difference": 0.14255183935165405}, {"fullchain_position": 25, "difference": 0.12355858087539673}, {"fullchain_position": 199, "difference": 0.11543434858322144}] |
| LP-PDBBind official common test | hydrolase/hydrolase inhibitor | 1d730966b065a7f6cd155ca8bcf0fc1c82e67084e1408658a8573e20e1350e31 | 3o57 | 3d3p | 0.542169 | CCn1ncc2c(NC3CCOCC3)c(-c3nc(CC(=O)N4CCCC4)c(Cc4ccccc4)o3)cnc21 | CCn1ncc2c(NC3CCOCC3)c(C(=O)NCc3ccccc3)cnc21 | 1.6 | 1.17339 | 0.748036 | 10.1 | 8.5 | 8.2031 | 7.02971 | 8.12976 | 7.38173 | 7.81441 | 7.19838 | 7.89522 | 7.22989 | 8.15153 | 7.84773 | 8.19999 | 6.32845 | 7.84089 | 7.55529 | 6.99551 | 6.55638 | 7.55229 | 7.25283 | 0.61603 | 0.66533 | 0.303799 | 1.87154 | 0.285604 | 0.439129 | 0.299466 | False | True | [[131, "hydrophobic"], [245, "hydrophobic"], [252, "hydrophobic"], [263, "pi_stacking"]] | [{"fullchain_position": 133, "difference": 0.29338574409484863}, {"fullchain_position": 134, "difference": 0.25116264820098877}, {"fullchain_position": 302, "difference": 0.2420802116394043}, {"fullchain_position": 270, "difference": 0.2195570468902588}, {"fullchain_position": 135, "difference": 0.21868407726287842}] |
| LP-PDBBind official common test | hydrolase | fef138107d090c59d7bf540d8a8904e1fb5e48559210de675230fd6703101b8d | 1o37 | 1ghz | 0.491803 | NC(=[NH2+])c1ccc2[nH]c(-c3cc(CC[NH3+])cc(-c4ccccc4)c3O)nc2c1 | NC(=[NH2+])c1ccc2[nH]c(-c3ccc[nH]c3=O)nc2c1 | 2.02 | 1.64091 | 0.579361 | 6.82 | 4.8 | 6.58785 | 4.94694 | 6.89403 | 6.31467 | 7.36706 | 6.14967 | 7.48641 | 4.99669 | 5.70854 | 5.76455 | 7.05869 | 6.65741 | 6.70614 | 6.27349 | 5.95645 | 5.77457 | 7.61403 | 7.63979 | 1.21739 | 2.48972 | -0.0560088 | 0.401275 | 0.432651 | 0.181881 | -0.0257607 | True | True | [[40, "hydrophobic"], [40, "pi_stacking"], [174, "hydrophobic"], [192, "hydrophobic"]] | [{"fullchain_position": 129, "difference": 0.4100685119628906}, {"fullchain_position": 78, "difference": 0.3271656036376953}, {"fullchain_position": 23, "difference": 0.30116307735443115}, {"fullchain_position": 37, "difference": 0.2865719795227051}, {"fullchain_position": 20, "difference": 0.2454894781112671}] |
| LP-PDBBind official common test | hydrolase | fef138107d090c59d7bf540d8a8904e1fb5e48559210de675230fd6703101b8d | 1o38 | 1ghz | 0.491803 | NC(=[NH2+])c1ccc2[nH]c(-c3cc(CC[NH3+])cc(-c4ccccc4)c3O)nc2c1 | NC(=[NH2+])c1ccc2[nH]c(-c3ccc[nH]c3=O)nc2c1 | 2.02 | 1.63175 | 0.579361 | 6.82 | 4.8 | 6.57869 | 4.94694 | 6.89403 | 6.31467 | 7.47706 | 6.14967 | 7.24247 | 4.99669 | 5.72951 | 5.76455 | 7.18964 | 6.65741 | 6.70614 | 6.27349 | 5.95645 | 5.77457 | 7.632 | 7.63979 | 1.3274 | 2.24578 | -0.0350399 | 0.532223 | 0.43265 | 0.181881 | -0.00779152 | True | True | [[40, "hydrophobic"], [40, "pi_stacking"], [174, "hydrophobic"], [192, "hydrophobic"]] | [{"fullchain_position": 129, "difference": 0.40986883640289307}, {"fullchain_position": 78, "difference": 0.32721447944641113}, {"fullchain_position": 23, "difference": 0.3012353181838989}, {"fullchain_position": 37, "difference": 0.28656792640686035}, {"fullchain_position": 20, "difference": 0.2455519437789917}] |
| LP-PDBBind official common test | lyase | 79bf34944dab41970269ca97ff35e83c37ec0319e95e2aefa8d6c19c9853f68e | 5e2k | 4yxi | 0.419355 | Nc1cccc(-c2ccc(S(N)(=O)=O)cc2)c1 | Cc1ccc(S(N)(=O)=O)cc1 | 1.53 | 1.08905 | 0.799372 | 8.03 | 6.5 | 5.92599 | 4.83693 | 4.77827 | 3.97889 | 5.34296 | 4.61692 | 5.24501 | 4.90561 | 5.50894 | 5.33377 | 2.72824 | 2.43795 | 6.20862 | 6.12699 | 5.41594 | 4.90306 | 7.07705 | 7.32669 | 0.726035 | 0.339399 | 0.175172 | 0.290289 | 0.0816236 | 0.512877 | -0.249637 | False | True | [[127, "hydrophobic"], [198, "hydrophobic"]] | [{"fullchain_position": 129, "difference": 0.16284668445587158}, {"fullchain_position": 57, "difference": 0.12998878955841064}, {"fullchain_position": 204, "difference": 0.12938636541366577}, {"fullchain_position": 195, "difference": 0.12423199415206909}, {"fullchain_position": 196, "difference": 0.12258058786392212}] |


### 1O3D / 1GI1

SMILES A: `NC(=[NH2+])c1ccc2[nH]c(-c3cccc(-c4ccccc4)c3O)nc2c1`

SMILES B: `NC(=[NH2+])c1ccc2[nH]c(-c3ccccc3O)nc2c1`

A-only interaction types/residue positions: [[40, "hydrophobic"], [40, "pi_stacking"], [171, "hydrophobic"], [192, "hydrophobic"]]

Five greatest residue-attention increases: [{"fullchain_position": 129, "difference": 0.4205120801925659}, {"fullchain_position": 78, "difference": 0.33153629302978516}, {"fullchain_position": 20, "difference": 0.24363493919372559}, {"fullchain_position": 22, "difference": 0.21097266674041748}, {"fullchain_position": 140, "difference": 0.2082970142364502}]

### 1O3C / 1GI1

SMILES A: `NC(=[NH2+])c1ccc2[nH]c(-c3cccc(-c4ccccc4)c3O)nc2c1`

SMILES B: `NC(=[NH2+])c1ccc2[nH]c(-c3ccccc3O)nc2c1`

A-only interaction types/residue positions: [[40, "hydrophobic"], [40, "pi_stacking"]]

Five greatest residue-attention increases: [{"fullchain_position": 129, "difference": 0.4110393524169922}, {"fullchain_position": 78, "difference": 0.32969164848327637}, {"fullchain_position": 20, "difference": 0.24698567390441895}, {"fullchain_position": 22, "difference": 0.21469616889953613}, {"fullchain_position": 140, "difference": 0.21304702758789062}]

### 1O3E / 1GI6

SMILES A: `NC(=[NH2+])c1ccc2[nH]c(-c3cccc(-c4ccccc4)c3O)cc2c1`

SMILES B: `NC(=[NH2+])c1ccc2[nH]c(-c3ccccc3O)cc2c1`

A-only interaction types/residue positions: [[40, "hydrophobic"], [40, "pi_stacking"]]

Five greatest residue-attention increases: [{"fullchain_position": 78, "difference": 0.33889150619506836}, {"fullchain_position": 20, "difference": 0.24932861328125}, {"fullchain_position": 120, "difference": 0.18429267406463623}, {"fullchain_position": 18, "difference": 0.17486238479614258}, {"fullchain_position": 86, "difference": 0.16545283794403076}]

## Section F: 异常与风险自查

Stage 1 completion blockers: ["Case A: no eligible complexes. Tier 2 prediction filters retain 39; 39 have valid AUROC; maximum Full pair AUROC=0.651724, required >=0.75. Case A profile/PyMOL preview cannot be produced under the specified criteria."]

### Ligand metadata and similarity-reference coverage

| split | fingerprint_count | input_invalid_smiles | input_missing_or_placeholder | input_valid | recovered | requested | sources | unresolved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | 4291 | 0 | 0 | 4291 | 0 | 4291 | {"source_csv": 4291} | 0 |
| train | 11037 | 2 | 264 | 10771 | 266 | 11037 | {"model_lmdb_smiles": 266, "source_csv": 10771} | 0 |


Missing/placeholder CSV values are rejected before RDKit parsing and recovered from the original model-input LMDB molecule/SMILES. Recovered molecule atomic numbers are checked against cached atom features. The resolved table is separate from the sealed predictions. Sources, recovered/unresolved counts and source-record hashes are saved in resolved_ligand_metadata.parquet / ligand_metadata_coverage.json. Training maximum Tanimoto uses every fingerprint in the actual model-training manifest.

| negative_comparisons |
| --- |
| pair full_layer1 vs distance, AUROC: mean difference -0.502232, p=0 |
| pair full_layer1 vs distance, AUPRC: mean difference -0.509098, p=0 |
| pair full_layer1 vs distance, EF: mean difference -4.54701, p=0 |
| pair full_layer1 vs 3d_layer1, AUROC: mean difference -0.0162671, p=2.81906e-29 |
| pair full_layer1 vs 3d_layer1, AUPRC: mean difference -0.00248775, p=0.00334957 |
| pair full_layer1 vs 3d_layer1, EF: mean difference -0.00145871, p=0.434012 |
| pair full_layer2 vs distance, AUROC: mean difference -0.502754, p=0 |
| pair full_layer2 vs distance, AUPRC: mean difference -0.507856, p=0 |
| pair full_layer2 vs distance, EF: mean difference -4.49697, p=0 |
| pair full_layer2 vs 3d_layer2, AUROC: mean difference -0.0449816, p=2.65086e-153 |
| pair full_layer2 vs 3d_layer2, AUPRC: mean difference -0.0071044, p=1.02982e-43 |
| pair full_layer3 vs distance, AUROC: mean difference -0.464905, p=0 |
| pair full_layer3 vs distance, AUPRC: mean difference -0.498671, p=0 |
| pair full_layer3 vs distance, EF: mean difference -4.49018, p=0 |
| pair full_layer3 vs 3d_layer3, AUROC: mean difference -0.0338385, p=2.07443e-70 |
| pair full_layer3 vs 3d_layer3, AUPRC: mean difference -0.00801952, p=4.13554e-33 |
| pair full_layer3 vs 3d_layer3, EF: mean difference -0.0255535, p=0.205382 |
| pair full_layer4 vs distance, AUROC: mean difference -0.493253, p=0 |
| pair full_layer4 vs distance, AUPRC: mean difference -0.503835, p=0 |
| pair full_layer4 vs distance, EF: mean difference -4.42879, p=0 |
| pair full_layer4 vs 3d_layer4, AUROC: mean difference -0.0514051, p=8.9447e-145 |
| pair full_layer4 vs 3d_layer4, AUPRC: mean difference -0.00932222, p=2.39255e-40 |
| pair full_mean vs distance, AUROC: mean difference -0.497303, p=0 |
| pair full_mean vs distance, AUPRC: mean difference -0.507056, p=0 |
| pair full_mean vs distance, EF: mean difference -4.54476, p=0 |
| pair full_mean vs 3d_mean, AUROC: mean difference -0.0294741, p=1.22132e-74 |
| pair full_mean vs 3d_mean, AUPRC: mean difference -0.00375959, p=1.06242e-15 |
| residue full_layer1 vs distance, AUROC: mean difference -0.536994, p=0 |
| residue full_layer1 vs distance, AUPRC: mean difference -0.688903, p=0 |
| residue full_layer1 vs distance, EF: mean difference -4.73124, p=0 |
| residue full_layer1 vs 3d_layer1, AUROC: mean difference -0.0541974, p=2.07309e-116 |
| residue full_layer1 vs 3d_layer1, AUPRC: mean difference -0.0261565, p=6.6376e-69 |
| residue full_layer1 vs 3d_layer1, EF: mean difference -0.195831, p=2.05825e-16 |
| residue full_layer2 vs distance, AUROC: mean difference -0.542936, p=0 |
| residue full_layer2 vs distance, AUPRC: mean difference -0.692012, p=0 |
| residue full_layer2 vs distance, EF: mean difference -4.70194, p=0 |
| residue full_layer2 vs 3d_layer2, AUROC: mean difference -0.0300735, p=1.99974e-46 |
| residue full_layer2 vs 3d_layer2, AUPRC: mean difference -0.0196086, p=5.32098e-38 |
| residue full_layer2 vs 3d_layer2, EF: mean difference -0.112745, p=9.70141e-06 |
| residue full_layer3 vs distance, AUROC: mean difference -0.518993, p=0 |
| residue full_layer3 vs distance, AUPRC: mean difference -0.681333, p=0 |
| residue full_layer3 vs distance, EF: mean difference -4.6628, p=0 |
| residue full_layer3 vs 3d_layer3, AUROC: mean difference -0.0443207, p=3.89079e-87 |
| residue full_layer3 vs 3d_layer3, AUPRC: mean difference -0.0185959, p=9.18336e-40 |
| residue full_layer3 vs 3d_layer3, EF: mean difference -0.127532, p=2.74753e-06 |
| residue full_layer4 vs distance, AUROC: mean difference -0.531247, p=0 |
| residue full_layer4 vs distance, AUPRC: mean difference -0.683973, p=0 |
| residue full_layer4 vs distance, EF: mean difference -4.7107, p=0 |
| residue full_layer4 vs 3d_layer4, AUROC: mean difference -0.0464995, p=1.31229e-69 |
| residue full_layer4 vs 3d_layer4, AUPRC: mean difference -0.0209432, p=1.06335e-44 |
| residue full_layer4 vs 3d_layer4, EF: mean difference -0.156879, p=2.75197e-10 |
| residue full_mean vs distance, AUROC: mean difference -0.535457, p=0 |
| residue full_mean vs distance, AUPRC: mean difference -0.688585, p=0 |
| residue full_mean vs distance, EF: mean difference -4.71933, p=0 |
| residue full_mean vs 3d_mean, AUROC: mean difference -0.0463853, p=3.38047e-86 |
| residue full_mean vs 3d_mean, AUPRC: mean difference -0.0231257, p=4.73255e-51 |
| residue full_mean vs 3d_mean, EF: mean difference -0.16179, p=1.31285e-09 |


Annotation failures: []

Candidate-processing failures: []

Cold-ligand fallback: not triggered.

PLIP and PyMOL are unavailable in the audited environment. Figures are generated with Matplotlib/RDKit; PyMOL scripts are prepared but their rendering is not claimed complete.

Cache-based protein chain sequence positions are not original PDB author residue numbers. Metal-ion coordination and water-mediated contacts cannot be established from the standard-protein cache.

Attention weights are descriptive; raw/value-weighted differences and length-adjusted densities are reported without interpreting them alone as causal evidence.

Stage 2 remains pending human confirmation of final Case A / Case B PDB IDs.
