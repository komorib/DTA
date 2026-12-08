# 新会话接续文本

接续 GerNA-Bind 的 LP-PDBBind Section 3.4 case-study。完整成果包为 `LP_PDBBind_case_study_ALL_COMPLETED_20261208.zip`，解压后是一套完整目录；原服务器目录为 `/home/user/wangzhiwen/GerNA-Bind`。仓库为 `komorib/DTA`，分支为 `results/experiment-archive-20261120`。

先读根目录 `README_TRANSFER.md`、`CASE_STUDY_PLAN.md`、`AGENTS.md`、`FEEDBACK_FOR_WRITING.md`、`CASE_A_AUDIT.md`，再看 `results/case_study/stage1_status.json` 和 `case_selection.json`。

本包包含当前全部 case-study 结果、脚本、报告、图、候选、4,291 个详细数组及 Full/3D-only 共 8,582 个提取文件。根目录的三份核心报告/表与项目相对路径下的原文件字节一致。逐文件清单和验证记录见 `PACKAGE_MANIFEST.json`、`TRANSFER_CHECK.json`。

已完成事实：Full/1D-only/3D-only 正式推理通过，共同测试集 N=4,291，预测与归档最大差值均为 0。Full 指标 CI=0.689944、RMSE=1.439753、MAE=1.137137、Pearson=0.569519、Spearman=0.541239。全量标注成功 4,291/4,291。Pair AUROC：Full 最佳层 0.459445、对应 3D-only 层 0.493284、距离倒数 0.924350，须保留该负结果。

Case A 两级均为 0：39 个 Tier 2 预测条件合格样本中，所选第 3 层最高 AUROC=0.651724；任一原定层/层均值最高为 0.704310。全测试集中所选层 AUROC≥0.75 的 15 个样本全部未通过预测条件。39 个样本的源结构、映射、距离、独立 AUROC 均核对通过；3MSL 原始批次真实模型 CPU 复算通过。复核详情及脚本全部在包内。

Case B Tier 1 命中 2 对、Tier 2 命中 27 对，保存 15 对，涉及 25 个复合物；未触发 cold-ligand 补充。汇总图和 Case B Top-1 预览已生成，`1o3d / 1gi1` 仅为预览配对。

尚未完成：Case A 合格候选及预览、Stage 2 定稿图。Stage 1 仍为 incomplete；最终 PDB ID 尚未人工确认。金属配位未标注，原始 PDB 作者残基编号不可得，未运行 PyMOL 渲染。

沿用原任务严格限制，不重训、不改权重/正式预测，不自行放宽阈值、增加实验或候选。GPU 命令由用户执行，代码及报告由 Codex 处理并按既定分支提交推送。后续处理以用户新指令为准。
