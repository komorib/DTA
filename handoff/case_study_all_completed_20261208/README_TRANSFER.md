# LP-PDBBind case study 全部已完成成果

本次交付只有一个完整包：`LP_PDBBind_case_study_ALL_COMPLETED_20261208.zip`。解压一次即可获得全部已完成成果，所有文件已合并到同一套目录中。

## 直接阅读

包根目录提供三个核心原文件，内容与 `results/case_study/` 中的对应文件完全相同：

- `FEEDBACK_FOR_WRITING.md`：完整六板块报告，包含全测试集跨模态检索统计、pair/residue 全量统计、几何权重统计与 Case B 候选结果。
- `mechanistic_stats.json`：全量机制统计及配对检验。
- `case_b_candidates.csv`：保存的 15 对 Case B 候选。

根目录另有 `CASE_A_AUDIT.md`，说明 Case A 空结果的独立核查及真实模型 CPU 复算。

## 完整内容

| 路径 | 内容 |
| --- | --- |
| `results/case_study/` | 当前全部实验产物：正式报告、预测表、跨模态统计、pair/residue 表、几何权重、相似度、候选、图、推理及校验记录 |
| `results/case_study/detailed_npz/` | 全部 4,291 个复合物的结构标注、距离、界面注意力、跨模态曲线及索引 |
| `results/case_study/inference/` | Full/3D-only 共 8,582 个样本提取文件，以及三个模型的预测文件和完成记录 |
| `results/case_study/case_a_audit/` | 全部 Case A 复核报告、39 个预测合格样本明细、15 个机制合格样本的排除明细及 CPU 复算证据 |
| `scripts/case_study/` | 当前全部脚本与说明，包括推理、统计、筛选、绘图、报告、CPU 检查和打包代码 |
| `data/` 和 `test_complex_coldness (1).csv` | 既有交接范围内的 LP-PDBBind CSV、训练/验证/测试 manifest 与相似度元数据 |
| `CASE_STUDY_PLAN.md`、`AGENTS.md` | 原任务及协作要求 |
| `CONTINUE_IN_NEW_CHAT.md`、`ENVIRONMENT_SNAPSHOT.json` | 新会话交接及原环境版本 |
| `PACKAGE_MANIFEST.json`、`TRANSFER_CHECK.json` | 完整逐文件 SHA256/大小清单及实际打包验证记录 |
| `handoff/case_study_stage1_20261208/` | 历史交接记录，保留原三包及补充包的来源和校验依据；当前交付方式以本说明为准 |

## 实验状态

Full、1D-only、3D-only 正式推理校验通过，共同测试集 N=4,291，预测与归档一致。全量相互作用标注成功 4,291/4,291。Case B Tier 1 命中 2 对、Tier 2 命中 27 对，保存前 15 对；已有汇总图和 Case B 预览。

Case A 按原定两级规则均为 0，独立复核未发现导致空结果的实现错误。原始 `stage1_status.json` 仍为 incomplete；Case A 预览及 Stage 2 定稿图尚未完成。这个包汇集全部已完成成果，不改变实验完成状态或筛选规则。

## 使用

直接阅读、转移或用于写作只需本包。在具备原 Python 依赖的环境中，可在解压后的项目根目录使用已有脚本重新生成报告和现有预览：

```bash
python scripts/case_study/05_build_feedback_report.py
python scripts/case_study/04_plot_fig4.py
```

模型 checkpoint、原始特征/口袋 LMDB、运行时代码快照及完整 Conda 环境属于重新推理所需的大型输入，沿用原交接范围，未收入结果包。它们的原路径和哈希保存在环境及推理记录中。
