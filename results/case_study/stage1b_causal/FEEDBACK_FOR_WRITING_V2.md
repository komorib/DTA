# Stage 1B: causal pathway perturbation and case deep dive


All predictions below are the frozen model final output on the original affinity scale. Normalization: mean=6.237669656609587, std=1.8774245539665635. Checkpoint SHA256: `f5ecc499732ad62503b73b64d1488b1aa19032c052208d33ee6db4c2dee437ad`.


## Section 1: 全测试集（N=4,291）因果通路反事实干预总表


变化量均为干预减完整模型；MAE/RMSE 增大表示退化。偏移比例阈值严格为 >0.25。

| subset | condition | N | CI | RMSE | MAE | Pearson | Spearman | delta_CI | delta_RMSE | delta_MAE | delta_Pearson | delta_Spearman | mean_abs_prediction_shift | fraction_shift_gt025 | mean_abs_error_change | p_wilcoxon_two_sided | statistics_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_common_test | baseline_intact | 4291 | 0.689944 | 1.439753 | 1.137137 | 0.5695187 | 0.5412392 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | computed |
| all_common_test | mask_distal_protein_memory | 4291 | 0.6861031 | 1.480326 | 1.171301 | 0.5572584 | 0.5312105 | -0.003840887 | 0.04057357 | 0.03416422 | -0.01226025 | -0.01002875 | 0.1466994 | 0.1740853 | 0.03416422 | 3.899911e-38 | computed |
| all_common_test | mask_in_pocket_protein_memory | 4291 | 0.6876163 | 1.460469 | 1.155584 | 0.5615719 | 0.5353352 | -0.002327718 | 0.02071627 | 0.01844662 | -0.007946826 | -0.005903965 | 0.08027157 | 0.05010487 | 0.01844662 | 1.28224e-29 | computed |
| all_common_test | mask_tmol_memory | 4291 | 0.665553 | 1.494906 | 1.183069 | 0.4997398 | 0.4789657 | -0.02439097 | 0.05515358 | 0.0459318 | -0.06977891 | -0.06227348 | 0.5350292 | 0.7287346 | 0.0459318 | 6.721306e-06 | computed |
| all_common_test | zero_B_cross | 4291 | 0.6898916 | 1.439506 | 1.136996 | 0.5695086 | 0.541123 | -5.235295e-05 | -0.0002464548 | -0.0001408333 | -1.011189e-05 | -0.0001161837 | 0.003154146 | 0 | -0.0001408333 | 0.1285655 | computed |
| all_common_test | zero_all_3d_bias | 4291 | 0.6898796 | 1.439814 | 1.137265 | 0.5694837 | 0.5411046 | -6.43925e-05 | 6.098298e-05 | 0.0001278974 | -3.502688e-05 | -0.0001345597 | 0.003171156 | 0 | 0.0001278974 | 0.07280923 | computed |



### 实际 11,037 个训练样本的相似度分层

| subset | condition | N | CI | RMSE | MAE | Pearson | Spearman | delta_CI | delta_RMSE | delta_MAE | delta_Pearson | delta_Spearman | mean_abs_prediction_shift | fraction_shift_gt025 | mean_abs_error_change | p_wilcoxon_two_sided | statistics_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| protein_lt040 | baseline_intact | 1234 | 0.6946689 | 1.443982 | 1.133054 | 0.5609878 | 0.5521289 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | computed |
| protein_lt040 | mask_distal_protein_memory | 1234 | 0.6915399 | 1.477365 | 1.164585 | 0.5534605 | 0.5442261 | -0.003129062 | 0.0333833 | 0.03153075 | -0.007527252 | -0.007902812 | 0.1770087 | 0.2641815 | 0.03153075 | 3.464817e-07 | computed |
| protein_lt040 | mask_in_pocket_protein_memory | 1234 | 0.69223 | 1.45369 | 1.142664 | 0.5543866 | 0.5456679 | -0.002438915 | 0.009707701 | 0.00960985 | -0.006601203 | -0.00646095 | 0.04274435 | 0.0089141 | 0.00960985 | 6.986033e-08 | computed |
| protein_lt040 | mask_tmol_memory | 1234 | 0.6785695 | 1.501799 | 1.167423 | 0.5015048 | 0.5124624 | -0.01609948 | 0.05781648 | 0.03436842 | -0.05948301 | -0.03966648 | 0.4919888 | 0.6904376 | 0.03436842 | 0.06088311 | computed |
| protein_lt040 | zero_B_cross | 1234 | 0.694661 | 1.443565 | 1.132826 | 0.5611719 | 0.5521407 | -7.909995e-06 | -0.00041702 | -0.0002285996 | 0.0001841571 | 1.180196e-05 | 0.003288813 | 0 | -0.0002285996 | 0.2127872 | computed |
| protein_lt040 | zero_all_3d_bias | 1234 | 0.694661 | 1.443686 | 1.132876 | 0.561201 | 0.5521577 | -7.909995e-06 | -0.0002963286 | -0.0001786621 | 0.0002132053 | 2.879686e-05 | 0.00355727 | 0 | -0.0001786621 | 0.2998314 | computed |
| ligand_lt040 | baseline_intact | 2590 | 0.6549301 | 1.417161 | 1.115419 | 0.4975405 | 0.4446919 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | computed |
| ligand_lt040 | mask_distal_protein_memory | 2590 | 0.651163 | 1.46477 | 1.155855 | 0.4869793 | 0.4347002 | -0.003767081 | 0.04760925 | 0.04043632 | -0.01056115 | -0.009991691 | 0.1567823 | 0.2019305 | 0.04043632 | 4.910897e-30 | computed |
| ligand_lt040 | mask_in_pocket_protein_memory | 2590 | 0.6533916 | 1.44089 | 1.135351 | 0.4909418 | 0.440605 | -0.001538528 | 0.02372867 | 0.01993229 | -0.006598609 | -0.004086873 | 0.0841475 | 0.05212355 | 0.01993229 | 1.041138e-21 | computed |
| ligand_lt040 | mask_tmol_memory | 2590 | 0.6329561 | 1.437351 | 1.142041 | 0.4288837 | 0.3871223 | -0.02197397 | 0.02018962 | 0.02662231 | -0.06865673 | -0.0575696 | 0.501827 | 0.6992278 | 0.02662231 | 0.02214069 | computed |
| ligand_lt040 | zero_B_cross | 2590 | 0.6548418 | 1.416881 | 1.115317 | 0.4974784 | 0.4444402 | -8.829213e-05 | -0.0002803631 | -0.000101847 | -6.209046e-05 | -0.0002516056 | 0.003293789 | 0 | -0.000101847 | 0.3999875 | computed |
| ligand_lt040 | zero_all_3d_bias | 2590 | 0.6548361 | 1.41726 | 1.115652 | 0.4974896 | 0.444445 | -9.397875e-05 | 9.930316e-05 | 0.0002327513 | -5.086288e-05 | -0.0002468227 | 0.003475495 | 0 | 0.0002327513 | 0.01758799 | computed |
| both_lt040 | baseline_intact | 723 | 0.6423907 | 1.400457 | 1.087819 | 0.4200033 | 0.4098057 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | computed |
| both_lt040 | mask_distal_protein_memory | 723 | 0.640933 | 1.452876 | 1.134302 | 0.419523 | 0.4046424 | -0.001457675 | 0.05241882 | 0.04648306 | -0.0004802884 | -0.005163349 | 0.2032376 | 0.3443983 | 0.04648306 | 1.361129e-07 | computed |
| both_lt040 | mask_in_pocket_protein_memory | 723 | 0.6404041 | 1.41292 | 1.100356 | 0.413249 | 0.4034104 | -0.001986516 | 0.01246275 | 0.01253666 | -0.006754362 | -0.006395323 | 0.04826935 | 0.01244813 | 0.01253666 | 9.330531e-08 | computed |
| both_lt040 | mask_tmol_memory | 723 | 0.6377619 | 1.358382 | 1.055831 | 0.3961553 | 0.39748 | -0.004628793 | -0.04207501 | -0.03198862 | -0.02384807 | -0.01232579 | 0.4523025 | 0.6500692 | -0.03198862 | 0.07828206 | computed |
| both_lt040 | zero_B_cross | 723 | 0.6424291 | 1.399636 | 1.087352 | 0.4204117 | 0.409913 | 3.846109e-05 | -0.0008207395 | -0.0004670726 | 0.0004083732 | 0.0001072812 | 0.003625796 | 0 | -0.0004670726 | 0.05220511 | computed |
| both_lt040 | zero_all_3d_bias | 723 | 0.6425022 | 1.39984 | 1.087479 | 0.4205937 | 0.4100931 | 0.0001115372 | -0.0006167469 | -0.0003399629 | 0.0005903634 | 0.0002873996 | 0.00427022 | 0 | -0.0003399629 | 0.2325647 | computed |



序列方法：parasail SW stats striped, BLOSUM62, open=11, extend=1; exact character matches in selected optimal local alignment / query length; 16-bit saturation falls back to 32-bit。配体方法：Morgan radius 2, 2048-bit Tanimoto; all 11037 repaired training molecules.


序列采用 LP_PDBBind.csv 中实际训练 ID 对应的完整序列记录及共同测试集对应记录；缓存中有坐标的全链残基数另见 Section 4。


未将旧表中的 official 参考范围冒充实际训练参考；SIMD 最优比对的同分选择规则与 Stage 1 候选专用 BioPython first-optimal 记录分开保存。


Wilcoxon 为逐样本绝对误差变化的双侧配对检验，未做多重比较校正；全零变化 p=1，数值 p=0 表示浮点下溢。


### 实际干预张量位置

| condition | tensor_scope |
| --- | --- |
| baseline_intact | Original forward, original batches, GPU BF16 autocast. |
| mask_distal_protein_memory | fullchain_attention.key_padding_mask: remove valid non-pocket protein keys only. |
| mask_in_pocket_protein_memory | fullchain_attention.key_padding_mask: remove valid in-pocket protein keys only. |
| mask_tmol_memory | fullchain_attention.key_padding_mask: remove the final molecule key at the padded protein length. |
| zero_B_cross | Zero outputs of evolutionary_summary_bias and interface_pair_bias; remove their symmetric P-L additions in all four geometry blocks. Preserve distance_bias, pair_type_bias, bond_bias, sequence_bias and evolutionary_pair_bias. |
| zero_all_3d_bias | As zero_B_cross, also zero distance_bias output over the full complex token-pair matrix. Preserve all other bias modules and upstream MPN geometry features. |



## Section 2: 三个 Case A 候选深度对比


残基 delta_y = 完整模型最终预测减屏蔽后最终预测，正值表示该残基推动更高亲和力预测。残基距离单位统一为 Å，缓存全链位置为零基；原始作者链、编号和插入码另列。


### 3zm6


Actual-train sequence identity=0.1718062; ligand Tanimoto=0.2989691.

| pdb_id | condition | y_true | y_pred | absolute_error | absolute_error_change | prediction_change_vs_intact |
| --- | --- | --- | --- | --- | --- | --- |
| 3zm6 | baseline_intact | 6.52 | 6.299089 | 0.2209107 | 0 | 0 |
| 3zm6 | mask_distal_protein_memory | 6.52 | 6.311923 | 0.2080767 | -0.01283396 | 0.01283396 |
| 3zm6 | mask_in_pocket_protein_memory | 6.52 | 6.392594 | 0.1274061 | -0.09350454 | 0.09350454 |
| 3zm6 | mask_tmol_memory | 6.52 | 5.324625 | 1.195375 | 0.974464 | -0.974464 |
| 3zm6 | zero_B_cross | 6.52 | 6.303673 | 0.2163271 | -0.004583556 | 0.004583556 |
| 3zm6 | zero_all_3d_bias | 6.52 | 6.299548 | 0.2204523 | -0.0004583556 | 0.0004583556 |



跨模态 value-weighted 检索占比：

| pdb_id | query | in_pocket | distal_non_pocket | t_mol |
| --- | --- | --- | --- | --- |
| 3zm6 | G | 0.2155198 | 0.6585629 | 0.1259172 |
| 3zm6 | P | 0.2891674 | 0.5870951 | 0.1237376 |
| 3zm6 | L | 0.2335981 | 0.641151 | 0.1252509 |



P/L 远端 Top-5 连续窗口；固定宽度 8、完整落在口袋外、同链、按质量和排序并排除重叠：

| pdb_id | query | rank | width | start_fullchain_position | end_fullchain_position | chain_id | sequence | value_weighted_mass | mean_value_weighted_score | pdb_author_positions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3zm6 | P | 1 | 8 | 310 | 317 | A | WKKAANGA | 0.09030341 | 0.01128793 | ["A:311", "A:312", "A:313", "A:314", "A:315", "A:316", "A:317", "A:318"] |
| 3zm6 | P | 2 | 8 | 347 | 354 | A | GKKIAVLA | 0.05024329 | 0.006280411 | ["A:348", "A:349", "A:350", "A:351", "A:352", "A:353", "A:354", "A:355"] |
| 3zm6 | P | 3 | 8 | 61 | 68 | A | GAAVTLSE | 0.03085386 | 0.003856733 | ["A:62", "A:63", "A:64", "A:65", "A:66", "A:67", "A:68", "A:69"] |
| 3zm6 | P | 4 | 8 | 223 | 230 | A | EDYLPIDK | 0.02717934 | 0.003397418 | ["A:224", "A:225", "A:226", "A:227", "A:228", "A:229", "A:230", "A:231"] |
| 3zm6 | P | 5 | 8 | 438 | 445 | A | GSNSMNLA | 0.02615295 | 0.003269118 | ["A:439", "A:440", "A:441", "A:442", "A:443", "A:444", "A:445", "A:446"] |
| 3zm6 | L | 1 | 8 | 103 | 110 | A | AVTGSNGK | 0.1834534 | 0.02293167 | ["A:104", "A:105", "A:106", "A:107", "A:108", "A:109", "A:110", "A:111"] |
| 3zm6 | L | 2 | 8 | 186 | 193 | A | AHLAFFKD | 0.1252493 | 0.01565616 | ["A:187", "A:188", "A:189", "A:190", "A:191", "A:192", "A:193", "A:194"] |
| 3zm6 | L | 3 | 8 | 382 | 389 | A | VIFYGEDI | 0.04260492 | 0.005325615 | ["A:383", "A:384", "A:385", "A:386", "A:387", "A:388", "A:389", "A:390"] |
| 3zm6 | L | 4 | 8 | 313 | 320 | A | AANGADIL | 0.0313657 | 0.003920712 | ["A:314", "A:315", "A:316", "A:317", "A:318", "A:319", "A:320", "A:321"] |
| 3zm6 | L | 5 | 8 | 348 | 355 | A | KKIAVLAD | 0.03105555 | 0.003881944 | ["A:349", "A:350", "A:351", "A:352", "A:353", "A:354", "A:355", "A:356"] |



两种残基屏蔽口径的因果–接触一致性：

| pdb_id | method | pocket_residues | interaction_residues | random_expected_fraction | AUROC | top5_n | top5_hits | top5_hit_fraction | top5_boundary_abs_delta_tied | top10_n | top10_hits | top10_hit_fraction | top10_boundary_abs_delta_tied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3zm6 | transformer_token_occlusion | 84 | 15 | 0.1785714 | 0.489372 | 5 | 1 | 0.2 | True | 10 | 3 | 0.3 | False |
| 3zm6 | mpn_plus_transformer_occlusion | 84 | 15 | 0.1785714 | 0.7657005 | 5 | 4 | 0.8 | False | 10 | 6 | 0.6 | False |



展开口径：`mpn_plus_transformer_occlusion`。预定展示规则为较高 AUROC，依次以 Top-10、Top-5 命中率破同分，最终优先 transformer_token_occlusion；两种口径的完整逐残基值均已保存。

| residue_name | chain_id | fullchain_position | pdb_author_chain | pdb_author_resseq | pdb_author_icode | delta_y | abs_delta_y | min_ligand_distance_A | interaction_types | interaction_details |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PHE | A | 30 | A | 31 |  | 0.2172606 | 0.2172606 | 3.409447 | hydrophobic | [{"ligand_atom_index": 1, "ligand_atomic_number": 17, "min_residue_heavy_atom_distance_A": 3.6939587593078613, "types": ["hydrophobic"]}, {"ligand_atom_index": 30, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.775624990463257, "types": ["hydrophobic"]}, {"ligand_atom_index": 32, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.678750991821289, "types": ["hydrophobic"]}, {"ligand_atom_index": 36, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.7135910987854004, "types": ["hydrophobic"]}, {"ligand_atom_index": 41, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.409447193145752, "types": ["hydrophobic"]}] |
| ASP | A | 31 | A | 32 |  | 0.1952595 | 0.1952595 | 3.234063 | hydrophobic | [{"ligand_atom_index": 22, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.234062671661377, "types": ["hydrophobic"]}] |
| ARG | A | 33 | A | 34 |  | 0.0939629 | 0.0939629 | 3.253394 | hydrophobic | [{"ligand_atom_index": 22, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.2533938884735107, "types": ["hydrophobic"]}, {"ligand_atom_index": 23, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.3780436515808105, "types": ["hydrophobic"]}] |
| LEU | A | 44 | A | 45 |  | 0.04491885 | 0.04491885 | 4.166441 |  | [] |
| THR | A | 329 | A | 330 |  | 0.04423132 | 0.04423132 | 2.734283 | hbond;hydrophobic | [{"ligand_atom_index": 13, "ligand_atomic_number": 7, "min_residue_heavy_atom_distance_A": 2.734283208847046, "types": ["hbond"]}, {"ligand_atom_index": 29, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.4312872886657715, "types": ["hydrophobic"]}, {"ligand_atom_index": 30, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.62579345703125, "types": ["hydrophobic"]}, {"ligand_atom_index": 31, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.496509313583374, "types": ["hydrophobic"]}, {"ligand_atom_index": 32, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.5228819847106934, "types": ["hydrophobic"]}, {"ligand_atom_index": 35, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.7827296257019043, "types": ["hydrophobic"]}, {"ligand_atom_index": 36, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.572143793106079, "types": ["hydrophobic"]}, {"ligand_atom_index": 41, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.48396372795105, "types": ["hydrophobic"]}] |
| ASN | A | 133 | A | 134 |  | -0.04400214 | 0.04400214 | 3.904919 |  | [] |
| ASN | A | 327 | A | 328 |  | 0.041252 | 0.041252 | 3.121052 | hbond;hydrophobic | [{"ligand_atom_index": 4, "ligand_atomic_number": 8, "min_residue_heavy_atom_distance_A": 3.1210522651672363, "types": ["hbond"]}, {"ligand_atom_index": 30, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.275876760482788, "types": ["hydrophobic"]}, {"ligand_atom_index": 36, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.5294272899627686, "types": ["hydrophobic"]}] |
| LEU | A | 359 | A | 360 |  | 0.03873105 | 0.03873105 | 3.392895 | hydrophobic | [{"ligand_atom_index": 26, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.392895460128784, "types": ["hydrophobic"]}] |
| ASP | A | 49 | A | 50 |  | 0.03621009 | 0.03621009 | 5.39607 |  | [] |
| PRO | A | 328 | A | 329 |  | 0.03208489 | 0.03208489 | 4.130964 |  | [] |



### 4gkh


Actual-train sequence identity=0.1732283; ligand Tanimoto=0.3230769.

| pdb_id | condition | y_true | y_pred | absolute_error | absolute_error_change | prediction_change_vs_intact |
| --- | --- | --- | --- | --- | --- | --- |
| 4gkh | baseline_intact | 4.67 | 4.86627 | 0.1962697 | 0 | 0 |
| 4gkh | mask_distal_protein_memory | 4.67 | 4.756264 | 0.08626434 | -0.1100053 | -0.1100053 |
| 4gkh | mask_in_pocket_protein_memory | 4.67 | 4.858936 | 0.188936 | -0.00733369 | -0.00733369 |
| 4gkh | mask_tmol_memory | 4.67 | 5.306291 | 0.6362911 | 0.4400214 | 0.4400214 |
| 4gkh | zero_B_cross | 4.67 | 4.873603 | 0.2036034 | 0.00733369 | 0.00733369 |
| 4gkh | zero_all_3d_bias | 4.67 | 4.86627 | 0.1962697 | 0 | 0 |



跨模态 value-weighted 检索占比：

| pdb_id | query | in_pocket | distal_non_pocket | t_mol |
| --- | --- | --- | --- | --- |
| 4gkh | G | 0.2088194 | 0.4744595 | 0.3167212 |
| 4gkh | P | 0.1286245 | 0.5682636 | 0.3031119 |
| 4gkh | L | 0.281541 | 0.3224303 | 0.3960286 |



P/L 远端 Top-5 连续窗口；固定宽度 8、完整落在口袋外、同链、按质量和排序并排除重叠：

| pdb_id | query | rank | width | start_fullchain_position | end_fullchain_position | chain_id | sequence | value_weighted_mass | mean_value_weighted_score | pdb_author_positions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4gkh | P | 1 | 8 | 207 | 214 | A | LAILWNCL | 0.1221224 | 0.01526529 | ["A:229", "A:230", "A:231", "A:232", "A:233", "A:234", "A:235", "A:236"] |
| 4gkh | P | 2 | 8 | 197 | 204 | A | RVGIADRY | 0.08291732 | 0.01036466 | ["A:219", "A:220", "A:221", "A:222", "A:223", "A:224", "A:225", "A:226"] |
| 4gkh | P | 3 | 8 | 68 | 75 | A | IRTPDDAW | 0.07917496 | 0.00989687 | ["A:88", "A:89", "A:90", "A:91", "A:92", "A:93", "A:94", "A:95"] |
| 4gkh | P | 4 | 8 | 3 | 10 | A | ADLYGYRW | 0.04174083 | 0.005217604 | ["A:21", "A:22", "A:23", "A:24", "A:25", "A:26", "A:27", "A:28"] |
| 4gkh | P | 5 | 8 | 112 | 119 | A | HSIPVCNC | 0.03551197 | 0.004438996 | ["A:132", "A:133", "A:134", "A:135", "A:136", "A:137", "A:138", "A:139"] |
| 4gkh | L | 1 | 8 | 198 | 205 | A | VGIADRYQ | 0.1460051 | 0.01825064 | ["A:220", "A:221", "A:222", "A:223", "A:224", "A:225", "A:226", "A:227"] |
| 4gkh | L | 2 | 8 | 224 | 231 | A | RLFQKYGI | 0.04918478 | 0.006148097 | ["A:246", "A:247", "A:248", "A:249", "A:250", "A:251", "A:252", "A:253"] |
| 4gkh | L | 3 | 8 | 92 | 99 | A | EYPDSGEN | 0.03988479 | 0.004985599 | ["A:112", "A:113", "A:114", "A:115", "A:116", "A:117", "A:118", "A:119"] |
| 4gkh | L | 4 | 8 | 110 | 117 | A | RLHSIPVC | 0.01790706 | 0.002238383 | ["A:130", "A:131", "A:132", "A:133", "A:134", "A:135", "A:136", "A:137"] |
| 4gkh | L | 5 | 8 | 3 | 10 | A | ADLYGYRW | 0.01287749 | 0.001609686 | ["A:21", "A:22", "A:23", "A:24", "A:25", "A:26", "A:27", "A:28"] |



两种残基屏蔽口径的因果–接触一致性：

| pdb_id | method | pocket_residues | interaction_residues | random_expected_fraction | AUROC | top5_n | top5_hits | top5_hit_fraction | top5_boundary_abs_delta_tied | top10_n | top10_hits | top10_hit_fraction | top10_boundary_abs_delta_tied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4gkh | transformer_token_occlusion | 58 | 9 | 0.1551724 | 0.4058957 | 5 | 0 | 0 | True | 10 | 0 | 0 | True |
| 4gkh | mpn_plus_transformer_occlusion | 58 | 9 | 0.1551724 | 0.9580499 | 5 | 4 | 0.8 | True | 10 | 7 | 0.7 | True |



展开口径：`mpn_plus_transformer_occlusion`。预定展示规则为较高 AUROC，依次以 Top-10、Top-5 命中率破同分，最终优先 transformer_token_occlusion；两种口径的完整逐残基值均已保存。

| residue_name | chain_id | fullchain_position | pdb_author_chain | pdb_author_resseq | pdb_author_icode | delta_y | abs_delta_y | min_ligand_distance_A | interaction_types | interaction_details |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PHE | A | 35 | A | 53 |  | 0.3226823 | 0.3226823 | 3.406792 | hydrophobic;pi_stacking | [{"ligand_atom_index": 1, "ligand_atomic_number": 7, "min_residue_heavy_atom_distance_A": 4.137988567352295, "types": ["pi_stacking"]}, {"ligand_atom_index": 2, "ligand_atomic_number": 7, "min_residue_heavy_atom_distance_A": 3.732255697250366, "types": ["pi_stacking"]}, {"ligand_atom_index": 3, "ligand_atomic_number": 7, "min_residue_heavy_atom_distance_A": 3.580521821975708, "types": ["pi_stacking"]}, {"ligand_atom_index": 4, "ligand_atomic_number": 7, "min_residue_heavy_atom_distance_A": 4.271212100982666, "types": ["pi_stacking"]}, {"ligand_atom_index": 5, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.6369121074676514, "types": ["hydrophobic"]}, {"ligand_atom_index": 8, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.688048839569092, "types": ["hydrophobic", "pi_stacking"]}, {"ligand_atom_index": 14, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.7788026332855225, "types": ["hydrophobic"]}, {"ligand_atom_index": 16, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.417231798171997, "types": ["hydrophobic", "pi_stacking"]}, {"ligand_atom_index": 17, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.6737771034240723, "types": ["hydrophobic", "pi_stacking"]}, {"ligand_atom_index": 18, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.935769557952881, "types": ["hydrophobic", "pi_stacking"]}, {"ligand_atom_index": 22, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.406792402267456, "types": ["hydrophobic", "pi_stacking"]}] |
| ILE | A | 193 | A | 215 |  | 0.2273444 | 0.2273444 | 3.672418 | hydrophobic | [{"ligand_atom_index": 7, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.951425552368164, "types": ["hydrophobic"]}, {"ligand_atom_index": 8, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.7878782749176025, "types": ["hydrophobic"]}, {"ligand_atom_index": 17, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.921895980834961, "types": ["hydrophobic"]}, {"ligand_atom_index": 18, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.6724178791046143, "types": ["hydrophobic"]}, {"ligand_atom_index": 22, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.9286909103393555, "types": ["hydrophobic"]}] |
| VAL | A | 15 | A | 33 |  | 0.09533797 | 0.09533797 | 3.829204 | hydrophobic | [{"ligand_atom_index": 6, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.8292036056518555, "types": ["hydrophobic"]}, {"ligand_atom_index": 10, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.892237901687622, "types": ["hydrophobic"]}] |
| LYS | A | 37 | A | 55 |  | 0.06600321 | 0.06600321 | 4.1547 |  | [] |
| ILE | A | 81 | A | 101 |  | 0.06600321 | 0.06600321 | 2.899547 | hbond | [{"ligand_atom_index": 0, "ligand_atomic_number": 7, "min_residue_heavy_atom_distance_A": 2.8995466232299805, "types": ["hbond"]}, {"ligand_atom_index": 2, "ligand_atomic_number": 7, "min_residue_heavy_atom_distance_A": 2.9633846282958984, "types": ["hbond"]}] |
| ILE | A | 183 | A | 205 |  | 0.06600321 | 0.06600321 | 3.803622 | hydrophobic | [{"ligand_atom_index": 15, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.803621530532837, "types": ["hydrophobic"]}] |
| ASP | A | 13 | A | 31 |  | 0.05133583 | 0.05133583 | 3.522297 | hydrophobic | [{"ligand_atom_index": 10, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.5222971439361572, "types": ["hydrophobic"]}] |
| ASP | A | 194 | A | 216 |  | 0.05133583 | 0.05133583 | 3.721597 |  | [] |
| ILE | A | 22 | A | 40 |  | 0.02933476 | 0.02933476 | 3.545508 | hydrophobic | [{"ligand_atom_index": 6, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.5455081462860107, "types": ["hydrophobic"]}] |
| THR | A | 79 | A | 99 |  | -0.02933476 | 0.02933476 | 3.674322 |  | [] |



### 4mq6


Actual-train sequence identity=0.2735346; ligand Tanimoto=0.359375.

| pdb_id | condition | y_true | y_pred | absolute_error | absolute_error_change | prediction_change_vs_intact |
| --- | --- | --- | --- | --- | --- | --- |
| 4mq6 | baseline_intact | 6.47 | 6.050661 | 0.4193394 | 0 | 0 |
| 4mq6 | mask_distal_protein_memory | 6.47 | 5.966323 | 0.5036769 | 0.08433743 | -0.08433743 |
| 4mq6 | mask_in_pocket_protein_memory | 6.47 | 6.061661 | 0.4083389 | -0.01100053 | 0.01100053 |
| 4mq6 | mask_tmol_memory | 6.47 | 6.10933 | 0.3606699 | -0.05866952 | 0.05866952 |
| 4mq6 | zero_B_cross | 6.47 | 6.050661 | 0.4193394 | 0 | 0 |
| 4mq6 | zero_all_3d_bias | 6.47 | 6.050661 | 0.4193394 | 0 | 0 |



跨模态 value-weighted 检索占比：

| pdb_id | query | in_pocket | distal_non_pocket | t_mol |
| --- | --- | --- | --- | --- |
| 4mq6 | G | 0.2852823 | 0.446018 | 0.2686997 |
| 4mq6 | P | 0.272236 | 0.4812336 | 0.2465304 |
| 4mq6 | L | 0.3801436 | 0.2941005 | 0.3257559 |



P/L 远端 Top-5 连续窗口；固定宽度 8、完整落在口袋外、同链、按质量和排序并排除重叠：

| pdb_id | query | rank | width | start_fullchain_position | end_fullchain_position | chain_id | sequence | value_weighted_mass | mean_value_weighted_score | pdb_author_positions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4mq6 | P | 1 | 8 | 207 | 214 | A | AVALSAAL | 0.03903595 | 0.004879493 | ["A:210", "A:211", "A:212", "A:213", "A:214", "A:215", "A:216", "A:217"] |
| 4mq6 | P | 2 | 8 | 2 | 9 | A | AFHPGELN | 0.03425327 | 0.004281659 | ["A:5", "A:6", "A:7", "A:8", "A:9", "A:10", "A:11", "A:12"] |
| 4mq6 | P | 3 | 8 | 90 | 97 | A | LRAEGVEI | 0.02875373 | 0.003594216 | ["A:93", "A:94", "A:95", "A:96", "A:97", "A:98", "A:99", "A:100"] |
| 4mq6 | P | 4 | 8 | 71 | 78 | A | GAGGDLDA | 0.02587512 | 0.00323439 | ["A:74", "A:75", "A:76", "A:77", "A:78", "A:79", "A:80", "A:81"] |
| 4mq6 | P | 5 | 8 | 25 | 32 | A | RLTGRRVM | 0.02447366 | 0.003059208 | ["A:28", "A:29", "A:30", "A:31", "A:32", "A:33", "A:34", "A:35"] |
| 4mq6 | L | 1 | 8 | 281 | 288 | A | AIEIGTFA | 0.07294318 | 0.009117898 | ["A:284", "A:285", "A:286", "A:287", "A:288", "A:289", "A:290", "A:291"] |
| 4mq6 | L | 2 | 8 | 200 | 207 | A | DPAQRAAA | 0.06417188 | 0.008021485 | ["A:203", "A:204", "A:205", "A:206", "A:207", "A:208", "A:209", "A:210"] |
| 4mq6 | L | 3 | 8 | 10 | 17 | A | VYSAPGDV | 0.02747346 | 0.003434183 | ["A:13", "A:14", "A:15", "A:16", "A:17", "A:18", "A:19", "A:20"] |
| 4mq6 | L | 4 | 8 | 230 | 237 | A | DAARAVLD | 0.01264562 | 0.001580702 | ["A:233", "A:234", "A:235", "A:236", "A:237", "A:238", "A:239", "A:240"] |
| 4mq6 | L | 5 | 8 | 93 | 100 | A | EGVEIAFT | 0.01246906 | 0.001558632 | ["A:96", "A:97", "A:98", "A:99", "A:100", "A:101", "A:102", "A:103"] |



两种残基屏蔽口径的因果–接触一致性：

| pdb_id | method | pocket_residues | interaction_residues | random_expected_fraction | AUROC | top5_n | top5_hits | top5_hit_fraction | top5_boundary_abs_delta_tied | top10_n | top10_hits | top10_hit_fraction | top10_boundary_abs_delta_tied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4mq6 | transformer_token_occlusion | 81 | 17 | 0.2098765 | 0.4940257 | 5 | 1 | 0.2 | True | 10 | 3 | 0.3 | True |
| 4mq6 | mpn_plus_transformer_occlusion | 81 | 17 | 0.2098765 | 0.75 | 5 | 3 | 0.6 | False | 10 | 7 | 0.7 | False |



展开口径：`mpn_plus_transformer_occlusion`。预定展示规则为较高 AUROC，依次以 Top-10、Top-5 命中率破同分，最终优先 transformer_token_occlusion；两种口径的完整逐残基值均已保存。

| residue_name | chain_id | fullchain_position | pdb_author_chain | pdb_author_resseq | pdb_author_icode | delta_y | abs_delta_y | min_ligand_distance_A | interaction_types | interaction_details |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ASP | A | 158 | A | 161 |  | 0.1741751 | 0.1741751 | 3.638294 |  | [] |
| HIS | A | 41 | A | 44 |  | 0.1228393 | 0.1228393 | 2.723327 | hbond;hydrophobic;pi_stacking | [{"ligand_atom_index": 3, "ligand_atomic_number": 8, "min_residue_heavy_atom_distance_A": 2.7233269214630127, "types": ["hbond"]}, {"ligand_atom_index": 8, "ligand_atomic_number": 7, "min_residue_heavy_atom_distance_A": 3.6667792797088623, "types": ["pi_stacking"]}, {"ligand_atom_index": 14, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 4.080890655517578, "types": ["pi_stacking"]}, {"ligand_atom_index": 15, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.6423325538635254, "types": ["hydrophobic", "pi_stacking"]}, {"ligand_atom_index": 18, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 4.117578506469727, "types": ["pi_stacking"]}, {"ligand_atom_index": 19, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 4.12238883972168, "types": ["pi_stacking"]}, {"ligand_atom_index": 23, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 4.334374904632568, "types": ["pi_stacking"]}, {"ligand_atom_index": 24, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 4.117626190185547, "types": ["pi_stacking"]}, {"ligand_atom_index": 25, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.40964674949646, "types": ["hydrophobic", "pi_stacking"]}, {"ligand_atom_index": 27, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.6894917488098145, "types": ["hydrophobic", "pi_stacking"]}] |
| MET | A | 37 | A | 40 |  | 0.09900481 | 0.09900481 | 2.690249 | hbond | [{"ligand_atom_index": 1, "ligand_atomic_number": 8, "min_residue_heavy_atom_distance_A": 2.690249443054199, "types": ["hbond"]}] |
| HIS | A | 44 | A | 47 |  | 0.09533797 | 0.09533797 | 2.707432 | hbond;hydrophobic | [{"ligand_atom_index": 1, "ligand_atomic_number": 8, "min_residue_heavy_atom_distance_A": 3.226818799972534, "types": ["hbond"]}, {"ligand_atom_index": 7, "ligand_atomic_number": 7, "min_residue_heavy_atom_distance_A": 2.7074320316314697, "types": ["hbond"]}, {"ligand_atom_index": 19, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.621835470199585, "types": ["hydrophobic"]}] |
| MET | A | 192 | A | 195 |  | 0.09350454 | 0.09350454 | 3.325007 |  | [] |
| VAL | A | 184 | A | 187 |  | 0.07517032 | 0.07517032 | 2.990668 | hbond;hydrophobic | [{"ligand_atom_index": 6, "ligand_atomic_number": 8, "min_residue_heavy_atom_distance_A": 2.9906678199768066, "types": ["hbond"]}, {"ligand_atom_index": 9, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.7098469734191895, "types": ["hydrophobic"]}] |
| GLY | A | 43 | A | 46 |  | 0.06233636 | 0.06233636 | 3.412211 | hydrophobic | [{"ligand_atom_index": 18, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.500840187072754, "types": ["hydrophobic"]}, {"ligand_atom_index": 23, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.48569655418396, "types": ["hydrophobic"]}] |
| THR | A | 138 | A | 141 |  | 0.06233636 | 0.06233636 | 9.101345 |  | [] |
| GLN | A | 161 | A | 164 |  | 0.04216872 | 0.04216872 | 3.076762 | hydrophobic | [{"ligand_atom_index": 10, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.0767617225646973, "types": ["hydrophobic"]}, {"ligand_atom_index": 17, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.327063798904419, "types": ["hydrophobic"]}, {"ligand_atom_index": 26, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.228168487548828, "types": ["hydrophobic"]}] |
| LYS | A | 157 | A | 160 |  | -0.04033529 | 0.04033529 | 2.878752 | salt_bridge;hydrophobic | [{"ligand_atom_index": 4, "ligand_atomic_number": 8, "min_residue_heavy_atom_distance_A": 2.8787522315979004, "types": ["salt_bridge"]}, {"ligand_atom_index": 15, "ligand_atomic_number": 6, "min_residue_heavy_atom_distance_A": 3.912205696105957, "types": ["hydrophobic"]}] |



## Section 3: 两组 Case B 候选深度对比


残基差值按相同或全局比对后同一氨基酸的位置对齐，仅对 A、B 都实际完成屏蔽的位置计算。未在另一口袋中的残基不填零；覆盖情况单列。A-only 类型表示同一对齐残基上 A 有、B 无的几何类型，不直接比较两配体原子编号。


### 1o37 vs 1ghz

| pdb_A | pdb_B | condition | y_true_A | y_true_B | gap_true | y_pred_A | y_pred_B | gap_pred | gap_change_vs_intact | absolute_gap_error | absolute_gap_error_change | correct_order |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1o37 | 1ghz | baseline_intact | 6.82 | 4.8 | 2.02 | 6.587853 | 4.94694 | 1.640913 | 0 | 0.3790869 | 0 | True |
| 1o37 | 1ghz | mask_distal_protein_memory | 6.82 | 4.8 | 2.02 | 6.626355 | 4.961608 | 1.664748 | 0.02383449 | 0.3552524 | -0.02383449 | True |
| 1o37 | 1ghz | mask_in_pocket_protein_memory | 6.82 | 4.8 | 2.02 | 6.44118 | 4.858936 | 1.582244 | -0.05866952 | 0.4377565 | 0.05866952 | True |
| 1o37 | 1ghz | mask_tmol_memory | 6.82 | 4.8 | 2.02 | 6.483348 | 5.746312 | 0.7370358 | -0.9038773 | 1.282964 | 0.9038773 | True |
| 1o37 | 1ghz | zero_B_cross | 6.82 | 4.8 | 2.02 | 6.59702 | 4.954274 | 1.642746 | 0.001833422 | 0.3772535 | -0.001833422 | True |
| 1o37 | 1ghz | zero_all_3d_bias | 6.82 | 4.8 | 2.02 | 6.593354 | 4.94694 | 1.646413 | 0.005500267 | 0.3735867 | -0.005500267 | True |



残基对齐与有效差值覆盖：

| pdb_A | pdb_B | method | alignment_method | pocket_residues_A | pocket_residues_B | jointly_occluded_aligned_residues | A_unmatched | B_unmatched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1o37 | 1ghz | transformer_token_occlusion | identical full-chain sequence; direct zero-based positions | 69 | 59 | 59 | 10 | 0 |
| 1o37 | 1ghz | mpn_plus_transformer_occlusion | identical full-chain sequence; direct zero-based positions | 69 | 59 | 59 | 10 | 0 |



两种屏蔽口径分别展开按绝对贡献差排序的 Top-10：

| method | residue_name | chain_A | fullchain_position_A | fullchain_position_B | pdb_author_chain_A | pdb_author_resseq_A | pdb_author_icode_A | pdb_author_chain_B | pdb_author_resseq_B | pdb_author_icode_B | delta_y_A | delta_y_B | difference | min_ligand_distance_A | min_ligand_distance_B | A_only_interaction_types |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| transformer_token_occlusion | HIS | A | 39 | 39 | A | 57 |  | A | 57 |  | 0.01283396 | 0 | 0.01283396 | 2.788806 | 3.266175 | hydrophobic;pi_stacking |
| transformer_token_occlusion | TYR | A | 41 | 41 | A | 59 |  | A | 59 |  | 0.01283396 | 0 | 0.01283396 | 6.102144 | 9.603707 |  |
| transformer_token_occlusion | SER | A | 194 | 194 | A | 217 |  | A | 217 |  | 0.01100053 | 0 | 0.01100053 | 4.549067 | 4.291677 |  |
| transformer_token_occlusion | THR | A | 206 | 206 | A | 229 |  | A | 229 |  | 0.01100053 | 0 | 0.01100053 | 9.520931 | 9.670626 |  |
| transformer_token_occlusion | SER | A | 125 | 125 | A | 146 |  | A | 146 |  | 0.009167112 | 0 | 0.009167112 | 8.543318 | 8.798858 |  |
| transformer_token_occlusion | ALA | A | 197 | 197 | A | 221 |  | A | 221 | A | -0.005500267 | -0.01466738 | 0.009167112 | 4.645596 | 4.891578 |  |
| transformer_token_occlusion | SER | A | 191 | 191 | A | 214 |  | A | 214 |  | 0.001833422 | -0.00733369 | 0.009167112 | 3.573816 | 4.015265 | hydrophobic |
| transformer_token_occlusion | SER | A | 118 | 118 | A | 139 |  | A | 139 |  | 0.00733369 | 0 | 0.00733369 | 9.657623 | 9.854601 |  |
| transformer_token_occlusion | LYS | A | 124 | 124 | A | 145 |  | A | 145 |  | 0.00733369 | 0 | 0.00733369 | 8.92767 | 9.035151 |  |
| transformer_token_occlusion | TYR | A | 130 | 130 | A | 151 |  | A | 151 |  | 0.00733369 | 0 | 0.00733369 | 7.245019 | 7.717806 |  |


| method | residue_name | chain_A | fullchain_position_A | fullchain_position_B | pdb_author_chain_A | pdb_author_resseq_A | pdb_author_icode_A | pdb_author_chain_B | pdb_author_resseq_B | pdb_author_icode_B | delta_y_A | delta_y_B | difference | min_ligand_distance_A | min_ligand_distance_B | A_only_interaction_types |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mpn_plus_transformer_occlusion | GLN | A | 173 | 173 | A | 192 |  | A | 192 |  | 0.05316925 | 0.2493454 | -0.1961762 | 2.752434 | 3.739627 | hydrophobic |
| mpn_plus_transformer_occlusion | CYS | A | 172 | 172 | A | 191 |  | A | 191 |  | 0.01283396 | 0.1613412 | -0.1485072 | 3.840429 | 3.81543 |  |
| mpn_plus_transformer_occlusion | TRP | A | 192 | 192 | A | 215 |  | A | 215 |  | 0.1063385 | 0.2200107 | -0.1136722 | 3.71033 | 3.679108 |  |
| mpn_plus_transformer_occlusion | HIS | A | 39 | 39 | A | 57 |  | A | 57 |  | 0.2291778 | 0.117339 | 0.1118388 | 2.788806 | 3.266175 | hydrophobic;pi_stacking |
| mpn_plus_transformer_occlusion | GLY | A | 193 | 193 | A | 216 |  | A | 216 |  | 0.04033529 | 0.1246727 | -0.08433743 | 3.697952 | 3.753689 |  |
| mpn_plus_transformer_occlusion | SER | A | 171 | 171 | A | 190 |  | A | 190 |  | 0.02016765 | 0.1026717 | -0.08250401 | 2.843656 | 2.878123 |  |
| mpn_plus_transformer_occlusion | CYS | A | 196 | 196 | A | 220 |  | A | 220 |  | 0.02750134 | 0.08800428 | -0.06050294 | 3.748651 | 3.877744 |  |
| mpn_plus_transformer_occlusion | SER | A | 176 | 176 | A | 195 |  | A | 195 |  | 0.06600321 | 0.117339 | -0.05133583 | 2.683216 | 2.990611 |  |
| mpn_plus_transformer_occlusion | GLY | A | 195 | 195 | A | 219 |  | A | 219 |  | 0.02566791 | 0.0733369 | -0.04766898 | 2.759362 | 2.700848 |  |
| mpn_plus_transformer_occlusion | VAL | A | 204 | 204 | A | 227 |  | A | 227 |  | -0.003666845 | 0.02933476 | -0.0330016 | 4.667018 | 4.62504 |  |



### 1k1j vs 1pph

| pdb_A | pdb_B | condition | y_true_A | y_true_B | gap_true | y_pred_A | y_pred_B | gap_pred | gap_change_vs_intact | absolute_gap_error | absolute_gap_error_change | correct_order |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1k1j | 1pph | baseline_intact | 7.55 | 5.92 | 1.63 | 7.403726 | 6.183584 | 1.220143 | 0 | 0.4098574 | 0 | True |
| 1k1j | 1pph | mask_distal_protein_memory | 7.55 | 5.92 | 1.63 | 7.5504 | 6.221169 | 1.329231 | 0.1090886 | 0.3007687 | -0.1090886 | True |
| 1k1j | 1pph | mask_in_pocket_protein_memory | 7.55 | 5.92 | 1.63 | 7.286387 | 6.013992 | 1.272395 | 0.05225254 | 0.3576048 | -0.05225254 | True |
| 1k1j | 1pph | mask_tmol_memory | 7.55 | 5.92 | 1.63 | 6.666691 | 6.553018 | 0.1136722 | -1.10647 | 1.516328 | 1.10647 | True |
| 1k1j | 1pph | zero_B_cross | 7.55 | 5.92 | 1.63 | 7.41106 | 6.192751 | 1.218309 | -0.001833422 | 0.4116908 | 0.001833422 | True |
| 1k1j | 1pph | zero_all_3d_bias | 7.55 | 5.92 | 1.63 | 7.41106 | 6.189084 | 1.221976 | 0.001833422 | 0.408024 | -0.001833422 | True |



残基对齐与有效差值覆盖：

| pdb_A | pdb_B | method | alignment_method | pocket_residues_A | pocket_residues_B | jointly_occluded_aligned_residues | A_unmatched | B_unmatched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1k1j | 1pph | transformer_token_occlusion | identical full-chain sequence; direct zero-based positions | 67 | 65 | 65 | 2 | 0 |
| 1k1j | 1pph | mpn_plus_transformer_occlusion | identical full-chain sequence; direct zero-based positions | 67 | 65 | 65 | 2 | 0 |



两种屏蔽口径分别展开按绝对贡献差排序的 Top-10：

| method | residue_name | chain_A | fullchain_position_A | fullchain_position_B | pdb_author_chain_A | pdb_author_resseq_A | pdb_author_icode_A | pdb_author_chain_B | pdb_author_resseq_B | pdb_author_icode_B | delta_y_A | delta_y_B | difference | min_ligand_distance_A | min_ligand_distance_B | A_only_interaction_types |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| transformer_token_occlusion | THR | A | 79 | 79 | A | 98 |  | E | 98 |  | 0.02200107 | 0.03941858 | -0.01741751 | 5.58798 | 6.195172 |  |
| transformer_token_occlusion | SER | A | 77 | 77 | A | 96 |  | E | 96 |  | 0.00733369 | 0.01925094 | -0.01191725 | 3.693463 | 5.500665 |  |
| transformer_token_occlusion | LYS | A | 124 | 124 | A | 145 |  | E | 145 |  | 0 | 0.01100053 | -0.01100053 | 8.938396 | 9.140865 |  |
| transformer_token_occlusion | TYR | A | 130 | 130 | A | 151 |  | E | 151 |  | 0 | 0.008250401 | -0.008250401 | 8.289226 | 8.538824 |  |
| transformer_token_occlusion | TYR | A | 41 | 41 | A | 59 |  | E | 59 |  | 0.00733369 | 0.01558409 | -0.008250401 | 8.178103 | 9.582479 |  |
| transformer_token_occlusion | TYR | A | 151 | 151 | A | 172 |  | E | 172 |  | 0.00733369 | 0.01558409 | -0.008250401 | 5.736731 | 5.716293 |  |
| transformer_token_occlusion | TYR | A | 164 | 164 | A | 184 | A | E | 184 |  | 0.00733369 | 0.01558409 | -0.008250401 | 9.209136 | 9.104937 |  |
| transformer_token_occlusion | SER | A | 118 | 118 | A | 139 |  | E | 139 |  | 0 | 0.00733369 | -0.00733369 | 9.760707 | 9.79121 |  |
| transformer_token_occlusion | LEU | A | 137 | 137 | A | 158 |  | E | 158 |  | 0 | 0.00733369 | -0.00733369 | 8.096292 | 8.043452 |  |
| transformer_token_occlusion | ALA | A | 139 | 139 | A | 160 |  | E | 160 |  | 0 | 0.00733369 | -0.00733369 | 9.797081 | 9.667706 |  |


| method | residue_name | chain_A | fullchain_position_A | fullchain_position_B | pdb_author_chain_A | pdb_author_resseq_A | pdb_author_icode_A | pdb_author_chain_B | pdb_author_resseq_B | pdb_author_icode_B | delta_y_A | delta_y_B | difference | min_ligand_distance_A | min_ligand_distance_B | A_only_interaction_types |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mpn_plus_transformer_occlusion | TRP | A | 192 | 192 | A | 215 |  | E | 215 |  | 0.03666845 | 0.2465953 | -0.2099269 | 3.110303 | 3.144584 |  |
| mpn_plus_transformer_occlusion | GLY | A | 193 | 193 | A | 216 |  | E | 216 |  | 0.1026717 | 0.2942643 | -0.1915926 | 2.802951 | 3.07886 |  |
| mpn_plus_transformer_occlusion | GLY | A | 195 | 195 | A | 219 |  | E | 219 |  | 0.04400214 | 0.1182557 | -0.07425361 | 2.636101 | 2.758435 |  |
| mpn_plus_transformer_occlusion | CYS | A | 172 | 172 | A | 191 |  | E | 191 |  | -0.02200107 | 0.04308543 | -0.0650865 | 3.741822 | 3.769089 |  |
| mpn_plus_transformer_occlusion | GLN | A | 173 | 173 | A | 192 |  | E | 192 |  | -0.05133583 | -0.008250401 | -0.04308543 | 3.5762 | 3.723106 | hydrophobic |
| mpn_plus_transformer_occlusion | ASP | A | 170 | 170 | A | 189 |  | E | 189 |  | 0.1466738 | 0.1879258 | -0.041252 | 2.781244 | 2.853645 |  |
| mpn_plus_transformer_occlusion | CYS | A | 196 | 196 | A | 220 |  | E | 220 |  | 0.03666845 | 0.07792045 | -0.041252 | 3.811376 | 3.812593 |  |
| mpn_plus_transformer_occlusion | SER | A | 171 | 171 | A | 190 |  | E | 190 |  | 0 | 0.03758516 | -0.03758516 | 2.867555 | 3.003028 |  |
| mpn_plus_transformer_occlusion | VAL | A | 190 | 190 | A | 213 |  | E | 213 |  | 0.08067059 | 0.1145889 | -0.03391831 | 3.911317 | 3.814152 |  |
| mpn_plus_transformer_occlusion | SER | A | 194 | 194 | A | 217 |  | E | 217 |  | 0 | 0.0330016 | -0.0330016 | 3.523799 | 3.518381 |  |



## Section 4: 原始 PDB 作者编号与配体一致性核查


缓存 fullchain_position 为拼接全链的零基位置；原始作者编号另列，插入码单独保存。


映射方法：Raw PDB heavy-atom coordinates within 0.025 A; same atom name and amino acid; unambiguous author residue with >=80% cached atoms matched. No sequence-only author-number inference.

| fullchain_mapped | fullchain_residues | pdb_id | pocket_mapped | pocket_residues | raw_protein_pdb | raw_protein_sha256 |
| --- | --- | --- | --- | --- | --- | --- |
| 454 | 454 | 3zm6 | 84 | 84 | /home/user/wangzhiwen/GerNA-Bind/PDBbind/P-L/2011-2019/3zm6/3zm6_protein.pdb | c6c4be87156ac4f96353abe93952198a6813327d248ac4d2f8e834ec03fbdebd |
| 248 | 248 | 4gkh | 58 | 58 | /home/user/wangzhiwen/GerNA-Bind/PDBbind/P-L/2011-2019/4gkh/4gkh_protein.pdb | 112c0ce77e9e95c7261597b574278caaeadfe322750853041ab355a0ff335e4c |
| 289 | 289 | 4mq6 | 81 | 81 | /home/user/wangzhiwen/GerNA-Bind/PDBbind/P-L/2011-2019/4mq6/4mq6_protein.pdb | 3b3d7f0d69e54987ac1aa89308b7c0c97fcaac93f51eaf8739f895fc7eec0efa |
| 223 | 223 | 1o37 | 69 | 69 | /home/user/wangzhiwen/GerNA-Bind/PDBbind/P-L/2001-2010/1o37/1o37_protein.pdb | 8b0adcb14f8d8740d6123a7f84453b1d9a9a7d4d01ae814240c0182aca835d7d |
| 223 | 223 | 1ghz | 59 | 59 | /home/user/wangzhiwen/GerNA-Bind/PDBbind/P-L/2001-2010/1ghz/1ghz_protein.pdb | 1659549b4a81f6035e78fda853cd68cda62b5e155c19ba64d95ba93bb9ad1c0d |
| 223 | 223 | 1k1j | 67 | 67 | /home/user/wangzhiwen/GerNA-Bind/PDBbind/P-L/2001-2010/1k1j/1k1j_protein.pdb | b2cd20b6102dda21c28a240a561e93e74673b44bf491178d633b5657016de47a |
| 223 | 223 | 1pph | 65 | 65 | /home/user/wangzhiwen/GerNA-Bind/PDBbind/P-L/1981-2000/1pph/1pph_protein.pdb | 11e21505d697f5f2493c04deed505c3229bb3e4c10c730d03714a23d1f042aec |



三个 Case A 实际输入模型的配体：

| heavy_atom_count | is_1_na_pp1 | model_input_smiles | molecular_formula | pdb_id | raw_sdf | raw_sdf_same_isomeric_graph | raw_sdf_sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 43 | unavailable | N#Cc1c(NC(=O)c2cc(S(=O)(=O)N3CCOCC3)c(Cl)cc2Cl)sc2c1CC[NH+](Cc1ccc(-c3nn[nH]n3)cc1)C2 | C27H25Cl2N8O4S2+ | 3zm6 | /home/user/wangzhiwen/GerNA-Bind/PDBbind/P-L/2011-2019/3zm6/3zm6_ligand.sdf | True | 7c81588064b39fef51866f06222e4a125f2f4686ee24a9ac48932e363a739c78 |
| 24 | True | CC(C)(C)n1nc(-c2cccc3ccccc23)c2c(N)ncnc21 | C19H19N5 | 4gkh | /home/user/wangzhiwen/GerNA-Bind/PDBbind/P-L/2011-2019/4gkh/4gkh_ligand.sdf | True | f3a61c934bdcb3aeeb58f3c80827c4b495aebfec8b829a94ed2bb72547d53d71 |
| 28 | unavailable | COc1ccc2c(c1)cc(C(=O)NS(=O)(=O)c1ccc(C)cc1)n2CC(=O)[O-] | C19H17N2O6S- | 4mq6 | /home/user/wangzhiwen/GerNA-Bind/PDBbind/P-L/2011-2019/4mq6/4mq6_ligand.sdf | True | ed57effb46d05bfad196813ab16036e69e9c95249de487b3738c35db0614a14b |



4gkh 的缓存分子图已与指定 1-NA-PP1 SMILES 比对，必须一致才允许继续；缓存分子图、原始 SDF 的比对结果及重原子数如上。


## Section 5: 异常与诚实风险汇报


误差反而下降的通路/分层：

| subset | condition | N | delta_MAE | delta_RMSE | delta_CI | p_wilcoxon_two_sided |
| --- | --- | --- | --- | --- | --- | --- |
| all_common_test | zero_B_cross | 4291 | -0.0001408333 | -0.0002464548 | -5.235295e-05 | 0.1285655 |
| protein_lt040 | zero_B_cross | 1234 | -0.0002285996 | -0.00041702 | -7.909995e-06 | 0.2127872 |
| protein_lt040 | zero_all_3d_bias | 1234 | -0.0001786621 | -0.0002963286 | -7.909995e-06 | 0.2998314 |
| ligand_lt040 | zero_B_cross | 2590 | -0.000101847 | -0.0002803631 | -8.829213e-05 | 0.3999875 |
| both_lt040 | mask_tmol_memory | 723 | -0.03198862 | -0.04207501 | -0.004628793 | 0.07828206 |
| both_lt040 | zero_B_cross | 723 | -0.0004670726 | -0.0008207395 | 3.846109e-05 | 0.05220511 |
| both_lt040 | zero_all_3d_bias | 723 | -0.0003399629 | -0.0006167469 | 0.0001115372 | 0.2325647 |



Case B 差值误差增加或强弱排序不正确的条件：

| pdb_A | pdb_B | condition | y_true_A | y_true_B | gap_true | y_pred_A | y_pred_B | gap_pred | gap_change_vs_intact | absolute_gap_error | absolute_gap_error_change | correct_order |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1o37 | 1ghz | mask_in_pocket_protein_memory | 6.82 | 4.8 | 2.02 | 6.44118 | 4.858936 | 1.582244 | -0.05866952 | 0.4377565 | 0.05866952 | True |
| 1o37 | 1ghz | mask_tmol_memory | 6.82 | 4.8 | 2.02 | 6.483348 | 5.746312 | 0.7370358 | -0.9038773 | 1.282964 | 0.9038773 | True |
| 1k1j | 1pph | mask_tmol_memory | 7.55 | 5.92 | 1.63 | 6.666691 | 6.553018 | 0.1136722 | -1.10647 | 1.516328 | 1.10647 | True |
| 1k1j | 1pph | zero_B_cross | 7.55 | 5.92 | 1.63 | 7.41106 | 6.192751 | 1.218309 | -0.001833422 | 0.4116908 | 0.001833422 | True |



两种屏蔽口径差异：

| pdb_id | mean_abs_difference_between_methods | max_abs_difference_between_methods | abs_contribution_rank_spearman |
| --- | --- | --- | --- |
| 3zm6 | 0.01668633 | 0.2172606 | 0.3286885 |
| 4gkh | 0.02187463 | 0.330016 | 0.2798114 |
| 4mq6 | 0.01555014 | 0.1705083 | 0.3136808 |
| 1o37 | 0.02827191 | 0.2163438 | 0.2576136 |
| 1ghz | 0.03728995 | 0.2640128 | 0.1647726 |
| 1k1j | 0.02605102 | 0.1613412 | 0.2473803 |
| 1pph | 0.03614663 | 0.3070983 | 0.2443978 |



全部单复合物因果–接触一致性（含随机基线和 Top-k 边界同分标记）：

| pdb_id | method | pocket_residues | interaction_residues | random_expected_fraction | AUROC | top5_n | top5_hits | top5_hit_fraction | top5_boundary_abs_delta_tied | top10_n | top10_hits | top10_hit_fraction | top10_boundary_abs_delta_tied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3zm6 | transformer_token_occlusion | 84 | 15 | 0.1785714 | 0.489372 | 5 | 1 | 0.2 | True | 10 | 3 | 0.3 | False |
| 3zm6 | mpn_plus_transformer_occlusion | 84 | 15 | 0.1785714 | 0.7657005 | 5 | 4 | 0.8 | False | 10 | 6 | 0.6 | False |
| 4gkh | transformer_token_occlusion | 58 | 9 | 0.1551724 | 0.4058957 | 5 | 0 | 0 | True | 10 | 0 | 0 | True |
| 4gkh | mpn_plus_transformer_occlusion | 58 | 9 | 0.1551724 | 0.9580499 | 5 | 4 | 0.8 | True | 10 | 7 | 0.7 | True |
| 4mq6 | transformer_token_occlusion | 81 | 17 | 0.2098765 | 0.4940257 | 5 | 1 | 0.2 | True | 10 | 3 | 0.3 | True |
| 4mq6 | mpn_plus_transformer_occlusion | 81 | 17 | 0.2098765 | 0.75 | 5 | 3 | 0.6 | False | 10 | 7 | 0.7 | False |
| 1o37 | transformer_token_occlusion | 69 | 11 | 0.1594203 | 0.6794671 | 5 | 0 | 0 | False | 10 | 3 | 0.3 | True |
| 1o37 | mpn_plus_transformer_occlusion | 69 | 11 | 0.1594203 | 0.765674 | 5 | 5 | 1 | False | 10 | 6 | 0.6 | False |
| 1ghz | transformer_token_occlusion | 59 | 9 | 0.1525424 | 0.6366667 | 5 | 0 | 0 | True | 10 | 3 | 0.3 | True |
| 1ghz | mpn_plus_transformer_occlusion | 59 | 9 | 0.1525424 | 0.9755556 | 5 | 4 | 0.8 | False | 10 | 8 | 0.8 | False |
| 1k1j | transformer_token_occlusion | 67 | 10 | 0.1492537 | 0.7087719 | 5 | 1 | 0.2 | True | 10 | 4 | 0.4 | True |
| 1k1j | mpn_plus_transformer_occlusion | 67 | 10 | 0.1492537 | 0.845614 | 5 | 5 | 1 | False | 10 | 7 | 0.7 | True |
| 1pph | transformer_token_occlusion | 65 | 9 | 0.1384615 | 0.5972222 | 5 | 0 | 0 | True | 10 | 0 | 0 | True |
| 1pph | mpn_plus_transformer_occlusion | 65 | 9 | 0.1384615 | 0.9791667 | 5 | 5 | 1 | False | 10 | 7 | 0.7 | False |



两种口径的确切作用位置：

| method | tensor_scope |
| --- | --- |
| transformer_token_occlusion | Set mask[b,1+i]=False at entry to each of model.blocks[0:4]. Original batch pocket_mask, MPN, cross-modal retrieval, final pooling masks and full-chain memory remain intact. The original final_norm can introduce a constant at a zeroed token before original pooling. |
| mpn_plus_transformer_occlusion | Set batch[pocket_mask][b,i]=False before forward. The MPN same-chain/pair/interface masks, complex validity mask and local pooling masks all inherit it; fullchain_mask and fullchain_nonpocket_mask remain intact. |



几何类型来自 Stage 1 已封存的重原子规则标注；它们是几何候选。逐原子距离字段为残基全部重原子的最小距离，不是指定供体/受体原子的专用距离。金属配位仍不在现有标注中。


所有推理使用原始 native-test 批次及 BF16 精度，逐残基 Top-k 采用绝对最终预测变化降序、口袋索引升序破同分；同分边界已标记。变动为零或低 AUROC 时不视为正机制证据。


zero_all_3d_bias 只移除指定 Transformer 偏置；上游 MPN 的几何信息保留，因此不能将它解释为删除模型所有三维信息。局部屏蔽保留同一残基在全链 memory 中的可检索表示。


这是冻结模型内部的推理期通路/表示干预；不同通路和残基的效应不按加和解释。Stage 1 文件、checkpoint 和人工指定的候选集合均未改变。
