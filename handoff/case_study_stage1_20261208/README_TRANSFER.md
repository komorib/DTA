# LP-PDBBind Section 3.4 当前结果交接（2026-12-08）

原工作目录：`/home/user/wangzhiwen/GerNA-Bind`。
任务依据：根目录 `CASE_STUDY_PLAN.md`。
结果来源提交：`7a33a8c61d8e491843cb99e645e6d18b11dbfaa9`。
GitHub 分支：`results/experiment-archive-20261120`，仓库 `komorib/DTA`。

## 当前结论与完成状态

当前状态是 **Stage 1 incomplete**。推理、统计和两级筛选已执行，完整的双案例交付尚未完成。

- Full、1D-only、3D-only 的新推理均通过校验；共同测试集为 4,291 个样本。
- 三个模型的预测与归档预测最大差值均为 0；Full 的五项指标在规定容差内复现论文结果。
- 相互作用分析请求并成功处理 4,291 个复合物；处理失败为 0。
- Case A：Tier 1 和 Tier 2 均为 0 个合格样本。Tier 2 有 39 个样本通过预测误差条件，但最高 Full pair AUROC 只有 0.651724，低于规定的 0.75。
- Case B：Tier 1 命中 2 对，Tier 2 命中 27 对，已保存前 15 对，涉及 25 个复合物。cold-ligand 补充条件未触发。
- `fig4a_mechanistic_stats.pdf` 和 Case B Top-1 预览已生成。预览配对为 `1o3d / 1gi1`，尚未经人工确定为最终案例。
- 没有真实合格 Case A 的曲线图、Top-3 接触展开或 PyMOL 脚本；Stage 2 定稿图未执行。

## 核心数值

共同测试集最终预测指标：

| 模型 | CI | RMSE | MAE | Pearson | Spearman |
| --- | --- | --- | --- | --- | --- |
| Full | 0.689944 | 1.439753 | 1.137137 | 0.569519 | 0.541239 |
| 1D-only | 0.676976 | 1.497488 | 1.176029 | 0.536513 | 0.505200 |
| 3D-only | 0.670857 | 1.483860 | 1.164672 | 0.533960 | 0.488467 |

机制比较结果未支持预期的 Full 注意力识别优势：

| Pair-level 打分器 | 平均 AUROC | 平均 AUPRC | 平均 EF@10 |
| --- | --- | --- | --- |
| Full 最佳层（layer 3） | 0.459445 | 0.141861 | 0.698277 |
| 3D-only 对应层（layer 3） | 0.493284 | 0.149880 | 0.723830 |
| 距离倒数 | 0.924350 | 0.640531 | 5.188460 |

上述标注为模型输入重原子坐标上的 RDKit 几何相互作用候选，规则本身包含距离条件。全部层、残基级结果、60 项配对 Wilcoxon 检验及跨模态分布见正式反馈报告和 JSON。

## 已修复的问题与校验

1. Geometry hook 已兼容 Full 的嵌套注意力实现和 3D-only 的直接实现，读取实际执行的 Softmax 张量；没有修改模型推理路径。实际模型 CPU 检查和生产 GPU 校验均有记录。
2. 训练 CSV 中 264 条缺失、2 条无效 SMILES 已从原始模型 LMDB 恢复。恢复后的 SMILES 与缓存分子图一致，指纹覆盖为训练 11,037/11,037、共同测试 4,291/4,291，未解决记录为 0。
3. 恢复来源和源记录哈希保存在独立元数据文件中。封存预测表未重写，其 SHA-256 为 `0f43ef3aca9db382ac28c6f2054e857b53eefe435de77da8b39fcb4d1f34868a`。
4. 修复后，现有候选的训练相似度数值、Case B 配对和排序均未改变。回归检查及输出核对记录为 `results/case_study/cpu_ligand_metadata_check.json`。

## 尚未完成或未覆盖的要求

- Case A 没有满足原定条件的样本，不能提供其候选清单和真实案例预览。不得把空结果标记为完整交付，也不得自行放宽 AUROC 条件。
- Stage 2 必须在用户确认最终 PDB ID 后执行。当前没有最终案例确认。
- 标准蛋白缓存没有外部金属离子，金属配位未标注；缓存链序列位置不能当作原始 PDB 作者残基编号。
- PLIP 和 PyMOL 未安装，使用了任务允许的 RDKit 几何标注替代。不能声称已完成 PyMOL 渲染。

## 压缩包内容与解压

三个压缩包解压到同一目录，会合并到 `LP_PDBBind_case_study_20261208/`：

1. `LP_PDBBind_case_study_20261208.zip`：主包。包含本说明、新会话交接文本、原任务 MD、协作要求、全部 case-study 脚本、正式六板块报告、预测/统计/候选表、校验记录、两张现有 PDF、25 个已保存 Case B 复合物的详细数组，以及筛选所用 CSV 和 train/valid/test manifest。
2. `LP_PDBBind_case_study_20261208_details.zip`：全量 4,291 个 `detailed_npz`，含相互作用标注、距离、界面注意力、跨模态曲线和位置映射。
3. `LP_PDBBind_case_study_20261208_captures.zip`：Full 和 3D-only 各 4,291 个中间提取文件。预测文件与模型完成记录已在主包中。

主包中的 `PACKAGE_MANIFEST.json` 记录各组文件的字节数和 SHA-256。外部 `LP_PDBBind_case_study_20261208_SHA256SUMS.txt` 用于校验三个压缩包。`TRANSFER_CHECK.json` 保存实际逐文件读取校验结果。

## 转移后能直接做的工作

先阅读 `CONTINUE_IN_NEW_CHAT.md` 和 `results/case_study/FEEDBACK_FOR_WRITING.md`。只交接结果与写作时，主包已经包含所需表格、图表和候选数据。

在具备相应 Python 依赖的环境中，以下命令可使用现有产物重新生成报告和当前预览，不调用 GPU：

```bash
cd LP_PDBBind_case_study_20261208
python scripts/case_study/05_build_feedback_report.py
python scripts/case_study/04_plot_fig4.py
```

原环境版本见 `ENVIRONMENT_SNAPSHOT.json`。本包没有携带完整 Conda 环境。

重新执行 Phase 0–3 需要原服务器的模型特征 LMDB、口袋缓存、模型 checkpoint 和相应运行时代码快照；这些体积较大的原始输入没有打入交接包。其原始路径和 checkpoint 哈希保留在 `environment_audit.json` 与 `inference_complete.json`。不要在新环境中直接运行 GPU 提取启动脚本并期待仅凭交接包完成重新推理。

本次整理没有新增实验、重训、改动预测或更改筛选阈值。GPU 命令继续由用户执行；代码和报告继续按既定分支提交推送。
