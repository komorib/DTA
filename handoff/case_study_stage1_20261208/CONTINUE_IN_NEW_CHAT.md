# 可直接粘贴给新会话的交接文本

接续 GerNA-Bind 的 LP-PDBBind Section 3.4 case-study 任务。原工作目录为 `/home/user/wangzhiwen/GerNA-Bind`，任务文件是 `CASE_STUDY_PLAN.md`，结果分支为 `komorib/DTA` 的 `results/experiment-archive-20261120`，当前实验结果来源提交为 `7a33a8c`。

请先阅读交接包根目录的 `README_TRANSFER.md`、`CASE_STUDY_PLAN.md`、`AGENTS.md`，以及 `results/case_study/FEEDBACK_FOR_WRITING.md`、`stage1_status.json`、`case_selection.json`。主包包含全部报告、表格、脚本和 25 个已保存 Case B 复合物的详细数组；两个补充包保留全部 4,291 个样本的详细数组及 Full/3D-only 提取中间文件。

已完成的事实：

- Full、1D-only、3D-only 新推理通过校验，共同测试集 4,291 个样本，三个模型预测与归档最大差值均为 0。Full 指标 CI=0.689944、RMSE=1.439753、MAE=1.137137、Pearson=0.569519、Spearman=0.541239。
- 全量 4,291 个复合物的跨模态统计及几何相互作用分析已执行，包含逐层和均值、pair/residue 双粒度、AUROC/AUPRC/EF、配对 Wilcoxon、几何权重汇总。
- 结果未支持预期的注意力识别优势。Pair AUROC：Full 最佳层 0.459445，3D-only 对应层 0.493284，距离基线 0.924350。必须保留该负结果。
- Geometry hook 已修复并验证。训练 CSV 的 264 条缺失和 2 条无效 SMILES 已从模型 LMDB 恢复，训练指纹覆盖为 11,037/11,037，测试为 4,291/4,291；预测表哈希未变。
- Case A 两个 Tier 都为 0。Tier 2 有 39 个样本通过预测误差条件，但最高 AUROC=0.651724，低于规定的 0.75。
- Case B Tier 1 命中 2 对，Tier 2 命中 27 对，保存前 15 对，涉及 25 个复合物；不触发 cold-ligand 补充扫描。
- Fig. 4a 和 Case B Top-1 预览已生成。`1o3d / 1gi1` 只是自动排序后的预览配对，没有人工确认其为最终案例。

未完成项：Case A 候选及其真实预览/接触展开、Stage 2 定稿图。金属配位未标注，因为缓存不含外部金属；没有运行 PyMOL 渲染。Stage 1 当前仍明确标记为 incomplete。

请遵守原 MD 的严格限制，不重新训练，不改动权重和推理数值，不自行更改筛选条件、增加实验或扩充预算。GPU 命令由用户执行，CPU 代码和报告由 Codex 处理并提交到既定结果分支。只有用户确认最终 PDB ID 后才能执行 Stage 2；预览 ID 不代表确认。

仅转移现有结果无需重跑 GPU。接下来的具体处理以用户新指令为准。若要在另一台机器重新执行 Phase 0–3，需要另行接入原始 LMDB、checkpoint、运行时代码快照和环境；它们没有包含在本次结果交接包中。
