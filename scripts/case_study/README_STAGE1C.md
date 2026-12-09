# Stage 1C 补充实验与候选预览图

任务文件：`stage_1c_supplement_preview_plots_plan.md`。

## 当前状态

Stage 1C 已完成。正式状态见 `results/case_study/stage1c_supplement/stage1c_status.json`，完整报告见同目录 `FEEDBACK_FOR_WRITING_V3.md`。

- 冻结 checkpoint SHA256：`f5ecc499732ad62503b73b64d1488b1aa19032c052208d33ee6db4c2dee437ad`。
- 真实 checkpoint 的 CPU 检查通过：MPN 界面输出清零、基础节点/蛋白 pair 特征与全链记忆保留；全记忆干预的 K/V/context 清零且预测有限；恢复 hooks 后预测一致，模型状态未改动。
- 固定种子 `20261001`，按真实亲和力十分位层各抽 10 例，共 100 例、7,036 个有效口袋残基。4,291 例均有非退化几何标签，排除数为 0。
- 两项新增干预覆盖 4,291 例，合并统计为 32 行；七案例新预测为 14 行；100 例的全部 7,036 次逐残基屏蔽已完成。
- Fig. 4a、两张 Case A、两张 Case B 均已使用真实结果渲染为 300 DPI PNG 和矢量 PDF；两个 PyMOL 脚本内嵌结构，使用作者残基编号。
- 群体 AUROC 为 `0.8622 ± 0.0965`；Top-5 命中率 `80.2%`，自身随机期望均值 `15.67%`，平均 EF@5 `5.32`；三项双侧 Wilcoxon 检验的 p 值均约 `3.9e-18`。
- 全测试集 `zero_mpn_interface` 的 ΔRMSE 为 `+0.058682`，全记忆屏蔽为 `+0.138116`；双重 OOD 对应为 `+0.058017` 与 `+0.142398`。
- Stage 1、1B、1C 的报告、完整结果表和预览图已合并为单个结果专用 ZIP，位置见下方文件清单。`cpu_preparation_status.json` 保留的是运行前的准备记录。

## 已执行的 GPU 流程

沿用用户执行 GPU 命令的分工：

```bash
cd /home/user/wangzhiwen/GerNA-Bind
bash scripts/case_study/run_stage1c_gpu7.sh
```

脚本按顺序运行两项新干预、100 例屏蔽、五图导出、V3 报告与结果打包。使用 GPU 7、原 native-test 批次和 CUDA BF16，仅 eval，不重训。逐批/逐例结果可在相同代码和输入下断点续跑。GPU 耗时以实际完成日志为准。

全部新产物位于 `results/case_study/stage1c_supplement/`，不覆盖 Stage 1 / 1B 封存结果。`zero_mpn_interface` 阻断每个 `msa_pair_encoder.interface_layers` 的残基/配体更新，并清零 `interface_pair`、`interface_summary`、`ligand_summary`；直接距离/化学特征、下游仿射常数和 Transformer 几何偏置仍保留，不能解释为删除全部三维信息。`mask_all_cross_modal_memory` 清零注意力 context 后保留原 residual 与 norm。

## 结果文件

- `pathway_ablation_v2.csv`：8 条件 × 4 子集，共 32 行；两项新条件覆盖 4,291 例。
- `case_new_pathway_predictions.csv`：7 案例 × 2 新条件，共 14 行。
- `cohort_occlusion_100.csv`、`cohort_residue_occlusion.parquet`、`cohort_occlusion_summary.json`：100 例逐残基结果及群体统计。
- `previews/`：全部五图的 PNG/PDF 与两个 `.pml`。
- `FEEDBACK_FOR_WRITING_V3.md`：三节正式汇总文档，仅在上述真实结果全部完成后生成。
- `transfer/LP_PDBBind_case_study_STAGE1C_RESULTS_ONLY_20261209.zip`：合并 Stage 1、1B、1C 的单个结果包，含报告、表格和图片；不纳入权重、输入数据、推理分片或中间张量。

CPU 诊断只证明干预范围与代码行为，不是正式 GPU 实验结果。PyMOL 脚本已生成并检查语法，未执行 PyMOL 渲染。
