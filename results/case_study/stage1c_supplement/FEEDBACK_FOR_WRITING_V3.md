# Stage 1C: supplement and candidate visual previews

冻结 Full checkpoint SHA256: `f5ecc499732ad62503b73b64d1488b1aa19032c052208d33ee6db4c2dee437ad`。所有观测为原始亲和力尺度上的最终预测，使用原 native-test 批次和 CUDA BF16；Stage 1 / 1B 封存结果未改动。

## Section 1: 新增两组通路干预与实际张量范围

| subset | condition | N | CI | RMSE | MAE | Pearson | Spearman | delta_CI | delta_RMSE | delta_MAE | delta_Pearson | delta_Spearman | mean_abs_prediction_shift | fraction_shift_gt025 | mean_abs_error_change | p_wilcoxon_two_sided | statistics_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_common_test | zero_mpn_interface | 4291 | 0.6822654 | 1.498435 | 1.18155 | 0.5462635 | 0.5192211 | -0.007678615 | 0.05868198 | 0.04441268 | -0.02325518 | -0.02201806 | 0.1953292 | 0.3008623 | 0.04441268 | 1.344337e-39 | computed |
| all_common_test | mask_all_cross_modal_memory | 4291 | 0.669976 | 1.577869 | 1.282679 | 0.522547 | 0.4910183 | -0.01996794 | 0.1381159 | 0.1455421 | -0.04697171 | -0.05022093 | 0.6138288 | 0.7469121 | 0.1455421 | 2.096848e-44 | computed |
| protein_lt040 | zero_mpn_interface | 1234 | 0.6883811 | 1.486859 | 1.171166 | 0.5436642 | 0.5333153 | -0.006287787 | 0.04287685 | 0.03811169 | -0.01732356 | -0.01881358 | 0.2066806 | 0.2901135 | 0.03811169 | 1.918403e-09 | computed |
| protein_lt040 | mask_all_cross_modal_memory | 1234 | 0.6697716 | 1.56024 | 1.242494 | 0.4983492 | 0.4891045 | -0.02489737 | 0.1162581 | 0.1094402 | -0.06263856 | -0.0630244 | 0.5456151 | 0.7179903 | 0.1094402 | 1.071225e-09 | computed |
| ligand_lt040 | zero_mpn_interface | 2590 | 0.650529 | 1.484971 | 1.166392 | 0.477317 | 0.4320187 | -0.004401138 | 0.0678103 | 0.05097296 | -0.02022341 | -0.0126732 | 0.205583 | 0.3254826 | 0.05097296 | 8.796096e-30 | computed |
| ligand_lt040 | mask_all_cross_modal_memory | 2590 | 0.6352028 | 1.591754 | 1.300959 | 0.4557878 | 0.3928466 | -0.01972731 | 0.1745926 | 0.18554 | -0.04175266 | -0.05184522 | 0.6889208 | 0.7969112 | 0.18554 | 1.501403e-37 | computed |
| both_lt040 | zero_mpn_interface | 723 | 0.6400945 | 1.458474 | 1.137827 | 0.4115185 | 0.4028092 | -0.002296127 | 0.05801659 | 0.05000775 | -0.008484873 | -0.006996515 | 0.2161186 | 0.2946058 | 0.05000775 | 1.931916e-09 | computed |
| both_lt040 | mask_all_cross_modal_memory | 723 | 0.6180044 | 1.542855 | 1.222881 | 0.3658023 | 0.3429043 | -0.02438626 | 0.1423983 | 0.1350616 | -0.05420099 | -0.06690141 | 0.6476492 | 0.7994467 | 0.1350616 | 4.777001e-07 | computed |


变化量均为干预减 baseline_intact；负 ΔRMSE / ΔMAE 表示误差改善。完整 8 条件 × 4 子集共 32 行见 `pathway_ablation_v2.csv`；逐样本预测见 `pathway_predictions_v2.parquet`。

| condition | actual_tensor_scope |
| --- | --- |
| zero_mpn_interface | Forward hooks on every msa_pair_encoder.interface_layers block return its unchanged residue/ligand inputs and a zero interface_pair. Thus every MPN interface update, interface_pair, interface_summary and ligand_summary is zero. Base single/pair/pair_summary, full-chain memory and all input masks are retained. Downstream affine biases and direct distance/chemical features remain; this does not remove all 3D information. |
| mask_all_cross_modal_memory | fullchain_attention receives zero K/V with all original keys unavailable; one zero dummy key avoids an empty-softmax NaN. Its returned context (including output-projection bias) is forced to zero before the original residual addition/nonpocket_norm. Local MPN inputs and geometry are retained. |


MPN 干预后仍保留直接距离特征、几何排序、Transformer 偏置和下游仿射常数，因此不能解释为删除所有三维信息。全记忆干预采用安全零 key 并强制 attention context 为零，未对空 softmax 求值。

七个预定案例在两组新条件下的最终预测：

| pdb_id | condition | y_true | y_pred | absolute_error | absolute_error_change |
| --- | --- | --- | --- | --- | --- |
| 3zm6 | zero_mpn_interface | 6.52 | 6.412761 | 0.1072385 | -0.1136722 |
| 3zm6 | mask_all_cross_modal_memory | 6.52 | 5.680309 | 0.8396908 | 0.6187801 |
| 4gkh | zero_mpn_interface | 4.67 | 4.785599 | 0.1155991 | -0.08067059 |
| 4gkh | mask_all_cross_modal_memory | 4.67 | 5.181618 | 0.5116183 | 0.3153487 |
| 4mq6 | zero_mpn_interface | 6.47 | 5.839817 | 0.630183 | 0.2108436 |
| 4mq6 | mask_all_cross_modal_memory | 6.47 | 6.168 | 0.3020004 | -0.117339 |
| 1o37 | zero_mpn_interface | 6.82 | 6.429262 | 0.3907377 | 0.158591 |
| 1o37 | mask_all_cross_modal_memory | 6.82 | 6.155624 | 0.664376 | 0.4322293 |
| 1ghz | zero_mpn_interface | 4.8 | 4.851602 | 0.05160231 | -0.09533797 |
| 1ghz | mask_all_cross_modal_memory | 4.8 | 5.42363 | 0.6236301 | 0.4766898 |
| 1k1j | zero_mpn_interface | 7.55 | 7.205717 | 0.3442833 | 0.1980096 |
| 1k1j | mask_all_cross_modal_memory | 7.55 | 6.334841 | 1.215159 | 1.068885 |
| 1pph | zero_mpn_interface | 5.92 | 5.97549 | 0.05549025 | -0.2080934 |
| 1pph | mask_all_cross_modal_memory | 5.92 | 6.218419 | 0.2984187 | 0.03483503 |


## Section 2: N=100 分层群体口袋残基因果屏蔽

固定种子 20261001；先在共同测试集的 y_true 上确定十个分位层，再排除无交互/全交互残基的样本，每层无放回抽取 10 个。有效数 = 100；逐残基干预数 = 7036；总体退化样本排除数 = 0。

| metric | N | mean | SD | median | random_reference | paired_Wilcoxon_p |
| --- | --- | --- | --- | --- | --- | --- |
| AUROC | 100 | 0.8621574 | 0.09649027 | 0.8802463 | 0.5 | 3.89656e-18 |
| Top-5 hit fraction | 100 | 0.802 | 0.1874766 | 0.8 | per-complex interaction fraction | 3.895681e-18 |
| Top-10 hit fraction | 100 | 0.659 | 0.154459 | 0.7 | per-complex interaction fraction | 3.8959e-18 |
| Own random hit fraction | 100 | 0.1567271 | 0.03648493 | 0.1583124 | — | — |
| EF@5 | 100 | 5.318072 | 1.487269 | 5.32381 | 1 | — |


SD 为样本标准差（ddof=1），每个复合物等权。AUROC 对 0.50 的单样本符号秩检验等价于对 AUROC−0.50 的配对差检验；Top-k 对各复合物自身随机期望作双侧配对 Wilcoxon。EF@5 为逐复合物富集比的平均值，未以两组均值的比值代替。未做多重比较校正。

Top-k 按绝对最终预测效应降序、口袋索引升序破同分；边界同分列保留在 `cohort_occlusion_100.csv`。几何标签沿用已封存的重原子规则，是几何相互作用候选。

## Section 3: 全部五张候选预览图与 PyMOL 脚本

| figure | PNG | PDF | DPI | vector_PDF | render_status |
| --- | --- | --- | --- | --- | --- |
| preview_fig4a_mechanistic | results/case_study/stage1c_supplement/previews/preview_fig4a_mechanistic.png | results/case_study/stage1c_supplement/previews/preview_fig4a_mechanistic.pdf | 300 | True | passed |
| preview_caseA_4gkh | results/case_study/stage1c_supplement/previews/preview_caseA_4gkh.png | results/case_study/stage1c_supplement/previews/preview_caseA_4gkh.pdf | 300 | True | passed |
| preview_caseA_3zm6 | results/case_study/stage1c_supplement/previews/preview_caseA_3zm6.png | results/case_study/stage1c_supplement/previews/preview_caseA_3zm6.pdf | 300 | True | passed |
| preview_caseB_1o37_1ghz | results/case_study/stage1c_supplement/previews/preview_caseB_1o37_1ghz.png | results/case_study/stage1c_supplement/previews/preview_caseB_1o37_1ghz.pdf | 300 | True | passed |
| preview_caseB_1k1j_1pph | results/case_study/stage1c_supplement/previews/preview_caseB_1k1j_1pph.png | results/case_study/stage1c_supplement/previews/preview_caseB_1k1j_1pph.pdf | 300 | True | passed |


全部五张图的 PNG / PDF 已成功渲染并校验。PNG 均为 300 DPI；PDF 的曲线、文字、柱图和 RDKit 分子图均保留矢量内容。

PyMOL 脚本：`previews/pymol_4gkh.pml`、`previews/pymol_3zm6.pml`。脚本内嵌原始蛋白与配体结构，可直接在本地运行；Top-6 选择使用原始 PDB 作者链、编号和插入码。这里只生成脚本，未声称执行 PyMOL 渲染。

多模型亲和力差值按实际数值展示，未强制所有基线呈现压缩/反转；完整绘图数值：

| pdb_A | pdb_B | model | gap_pred | gap_true |
| --- | --- | --- | --- | --- |
| 1o37 | 1ghz | Ground Truth | 2.02 | 2.02 |
| 1o37 | 1ghz | Full (Ours) | 1.640913 | 2.02 |
| 1o37 | 1ghz | 1D-only | 0.5793615 | 2.02 |
| 1o37 | 1ghz | 3D-only | 1.217392 | 2.02 |
| 1o37 | 1ghz | TANKBind | 2.48972 | 2.02 |
| 1o37 | 1ghz | CASTER-DTA | -0.05600882 | 2.02 |
| 1o37 | 1ghz | 3DProtDTA | 0.4012747 | 2.02 |
| 1o37 | 1ghz | Full (mask_tmol) | 0.7370358 | 2.02 |
| 1k1j | 1pph | Ground Truth | 1.63 | 1.63 |
| 1k1j | 1pph | Full (Ours) | 1.220143 | 1.63 |
| 1k1j | 1pph | 1D-only | 0.7810379 | 1.63 |
| 1k1j | 1pph | 3D-only | 0.4913572 | 1.63 |
| 1k1j | 1pph | TANKBind | 1.034719 | 1.63 |
| 1k1j | 1pph | CASTER-DTA | 0.02585697 | 1.63 |
| 1k1j | 1pph | 3DProtDTA | 0.6197634 | 1.63 |
| 1k1j | 1pph | Full (mask_tmol) | 0.1136722 | 1.63 |
