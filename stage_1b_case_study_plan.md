# ISMB Section 3.4 Supplement (Stage 1B): Inference-Time Causal Perturbation & Final Case Deep Dive

## 0. 背景与严格红线（Codex 必读）

Stage 1 已经完成了全量推理校验并揭示了两个关键事实：
1. 跨模态全局检索（Section B）非常稳健（`raw` 与 `value_weighted` 口径几乎完全一致，证明不存在 Transformer attention sink 假象）。
2. 几何偏置 Transformer 跨头平均的原始自注意力不适合作为二元物理接触分类器（Section C 中 pair-level AUROC 为 $0.42\text{--}0.46$、residue-level AUROC 为 $0.44\text{--}0.46$），因此**正式论文将完全放弃原始自注意力 AUROC 评测**。

本补充阶段（Stage 1B）改用**纯推理期因果干预（Counterfactual Pathway Perturbation & In-Silico Pocket Residue Occlusion）**完成机制验证，继续严格遵守以下红线：
- **严禁重训模型或修改 checkpoint 权重**：继续沿用已校验的 `Full` checkpoint（`/home/user/wangzhiwen/GerNA-Bind/.codex_runtime/molformer-early-kv-gpu7-20261112_222241-63318/aligned_msa/best.pt`，`sha256=f5ecc499732ad62503b73b64d1488b1aa19032c052208d33ee6db4c2dee437ad`）。
- **严禁拆分、分析或提及 `delta_y_pair` / `y_base`**：所有脚本、表格、汇报文档均不得出现残差头拆解；一切扰动均只观测模型最终预测输出 `y_full`（按 checkpoint 原始全精度归一化参数还原至 $-\log_{10}(C/\text{M})$ 尺度）。
- **不得覆盖 Stage 1 已封存的正式结果文件**：本阶段所有产出统一写入新子目录 `results/case_study/stage1b_causal/`。

---

## 1. 任务一：全测试集因果通路反事实干预（`scripts/case_study/06_causal_pathway_ablation.py`）

在 LP-PDBBind 官方共同测试集（$N = 4,291$）上，对冻结的 `Full` 模型执行以下 **6 组纯 eval 推理期反事实干预实验**，记录全测试集 5 项指标（`CI`, `RMSE`, `MAE`, `Pearson`, `Spearman`）并保存逐样本预测表 `results/case_study/stage1b_causal/causal_pathway_preds.parquet`：

1. `baseline_intact`：无扰动完整模型（**强制自检**：必须复现论文指标 `CI=0.6899`, `RMSE=1.4398`, `MAE=1.1371`, `Pearson=0.5695`, `Spearman=0.5412`，容差 $10^{-4}$；不通过则立即中止）。
2. `mask_distal_protein_memory`：在跨模态注意力（Eq. 6）的 memory mask $\mathcal{M}_M$ 中，**仅屏蔽口袋外远端全链残基**（保留全部口袋内残基 $k \in \mathcal{I}_{\text{pocket}}$ 与分子全局 token $t_{\text{mol}}$）。
   - *验证目标*：因果检验 Section B 中约 $54\%$ 的口袋外全链检索是否真正贡献于 OOD 亲和力预测。
3. `mask_in_pocket_protein_memory`：在 $\mathcal{M}_M$ 中仅屏蔽口袋内蛋白残基（保留远端全链残基与 $t_{\text{mol}}$），作为位置对照。
4. `mask_tmol_memory`：在 $\mathcal{M}_M$ 中**仅屏蔽全局分子 token $t_{\text{mol}}$**（保留整条蛋白全链 $H_P$）。
   - *验证目标*：因果检验配体全局化学语义检索的直接贡献。
5. `zero_B_cross`：在 4 层几何偏置 Transformer（Eq. 8–9）中，**仅将跨界面 3D 几何偏置分量 $B_{\text{cross}}$ 置零**（保留 $B_{\text{type}}$, $B_{\text{dist}}$, $B_{\text{bond}}$, $B_{\text{seq}}$ 及完整跨模态上下文）。
   - *验证目标*：因果检验显式 3D 蛋白–配体界面几何偏置的直接贡献。
6. `zero_all_3d_bias`：在 Eq. 8 中将全部 3D 空间距离与界面偏置（$B_{\text{dist}} + B_{\text{cross}}$）置零（保留 $B_{\text{type}}$, $B_{\text{bond}}$, $B_{\text{seq}}$）。

### 统计检验要求
- 对每组扰动对比 `baseline_intact`，计算：
  - 指标变化量：$\Delta \text{CI}$, $\Delta \text{RMSE}$, $\Delta \text{MAE}$, $\Delta \text{Pearson}$, $\Delta \text{Spearman}$；
  - 逐样本绝对误差变化的双侧配对 Wilcoxon 符号秩检验 $p$ 值；
  - 预测偏移超过 $0.25$（即 $|\hat{y}_{\text{perturbed}} - \hat{y}_{\text{intact}}| > 0.25$）的样本占比与平均绝对偏移 $\text{Mean}(|\hat{y}_{\text{perturbed}} - \hat{y}_{\text{intact}}|)$。
- **OOD 难度分层统计**：额外按与实际训练集（$11,037$ 个样本）的相似度分层报告上述退化幅度：
  - 陌生蛋白子集（`train_max_seq_id < 0.40`）
  - 新骨架配体子集（`train_max_tanimoto < 0.40`）
  - 双重 OOD 子集（`train_max_seq_id < 0.40` 且 `train_max_tanimoto < 0.40`）

---

## 2. 任务二：锁定候选案例的因果敏感度与口袋残基逐一屏蔽（`scripts/case_study/07_case_causal_occlusion.py`）

针对已人工预审定的 **5 组候选（共 7 个复合物）**开展深度因果剖析：
- **Case A 候选（3 个真 OOD 复合物）**：`3zm6`, `4gkh`, `4mq6`
- **Case B 候选（2 组同靶点活性悬崖配对，共 4 个复合物）**：
  - Pair 1: `1o37`（强） vs `1ghz`（弱）
  - Pair 2: `1k1j`（强） vs `1pph`（弱）

对以上全部 **7 个复合物**（`3zm6`, `4gkh`, `4mq6`, `1o37`, `1ghz`, `1k1j`, `1pph`）分别执行以下三项分析：

### (A) 单复合物 6 组因果通路反事实预测值
直接从任务一提取这 7 个复合物在 6 种干预条件下的最终预测值 `y_pred` 及绝对误差变化；对 Case B 两组配对，额外汇总**亲和力差值** $\Delta \hat{y}_{A-B} = \hat{y}_A - \hat{y}_B$ 在 6 种干预下的变化（重点检验 `zero_B_cross` / `zero_all_3d_bias` 是否削弱强弱配体分辨能力）。

### (B) 计算机模拟口袋残基逐一屏蔽（In-Silico Pocket Residue Occlusion）
对每个复合物的每一个有效口袋残基 $i \in \{1, \dots, N_P\}$：
1. 在推理时单独屏蔽该残基（请同时记录两种最干净的屏蔽口径，并在报告中准确说明对应张量位置）：
   - `transformer_token_occlusion`：仅在进入 4 层几何偏置 Transformer 的 complex validity mask 中屏蔽残基 token $P_i$；
   - `mpn_plus_transformer_occlusion`：同时在 MPN 残基有效掩码与 Transformer validity mask 中屏蔽残基 $i$（完全移除该残基在局部 3D 分支中的所有参与）。
2. 计算该残基被屏蔽后导致的亲和力预测变化：
   $$\Delta \hat{y}_i = \hat{y}_{\text{intact}} - \hat{y}_{\text{mask}(i)}$$
   （正值表示该残基推动更高亲和力预测；$|\Delta \hat{y}_i|$ 衡量该残基的因果敏感度）。
3. 将每个口袋残基的 $\Delta \hat{y}_i$ 与结构信息对齐并保存为 `results/case_study/stage1b_causal/occlusion_<pdb_id>.csv`，必含字段：
   - 链 ID、缓存零基全链位置（`fullchain_position`）、氨基酸三字母名称（如 `ASP`, `PHE`, `TRP`）；
   - 若原始 `.pdb` 文件在本地可读，请反查并附带**原始 PDB 作者残基编号（`pdb_author_resseq`）**；若原始 `.pdb` 不存在，明确标注 `unavailable`；
   - 到配体的最小重原子距离 $d_i^{\min}$（单位 $\text{\AA}$）；
   - 该残基与配体的全部几何相互作用候选类型（`hbond`, `salt_bridge`, `pi_stacking`, `hydrophobic`, `halogen_bond`）及对应配体原子/距离。
4. **单复合物因果-接触一致性统计**：
   - 计算 $|\Delta \hat{y}_i|$ 在全部口袋残基中识别“存在几何相互作用残基”的 AUROC；
   - 计算 Top-5 与 Top-10 最高 $|\Delta \hat{y}_i|$ 残基中命中几何相互作用残基的数量、占比，以及同复合物的随机基线期望占比（交互残基数 / 口袋总残基数）。
5. **Case B 专属残基差值剖析**：
   - 对 `1o37 vs 1ghz` 和 `1k1j vs 1pph` 两对，按相同全链序列位置对齐两个复合物的口袋残基；
   - 计算因果贡献差值 $\Delta \hat{y}_i^{(A)} - \Delta \hat{y}_i^{(B)}$，导出按 $|\Delta \hat{y}_i^{(A)} - \Delta \hat{y}_i^{(B)}|$ 排序的 Top-10 关键口袋残基，并对照仅在强结合配体 $A$ 中存在的几何相互作用。

### (C) Case A 候选全链跨模态检索峰详情（针对 `3zm6`, `4gkh`, `4mq6`）
对 `3zm6`, `4gkh`, `4mq6` 三个复合物，基于 `value_weighted` 跨模态信息流（长度 $L+1$）：
- 报告 `G`, `P`, `L` 三类 Query 各自的 `in_pocket`, `distal_non_pocket`, `t_mol` 占比；
- 提取 `P` 与 `L` 在**口袋外远端全链残基**上得分最高的 Top-5 连续残基窗口（宽度 $5\text{--}10$ 个残基，报告起止位置、对应氨基酸序列片段，如有 PDB 作者编号一并给出），供后续对照 UniProt 功能域与保守基序。

---

## 3. 必须生成的标准回传报告

Stage 1B 运行结束后，请编写汇总脚本生成**单个 Markdown 报告文件**：

> **`results/case_study/stage1b_causal/FEEDBACK_FOR_WRITING_V2.md`**

该报告必须严格包含以下 5 个板块（使用纯 Markdown 表格，方便直接回传定稿 Section 3.4 正文与 Stage 2 终版作图）：

1. **Section 1: 全测试集（$N = 4,291$）因果通路反事实干预总表**
   - 6 种干预条件的 5 项全量指标、相对 `baseline_intact` 的变化量、双侧配对 Wilcoxon $p$ 值、平均绝对偏移及偏移 $> 0.25$ 的样本占比。
   - 按 OOD 相似度分层的退化幅度表（`train_max_seq_id < 0.40`, `train_max_tanimoto < 0.40`, `both < 0.40`）。
2. **Section 2: 3 个 Case A 候选（`3zm6`, `4gkh`, `4mq6`）深度对比表**
   - 6 种因果通路干预下的单样本预测值与绝对误差变化表；
   - 各自的跨模态检索占比及 Top-5 远端高亮序列片段（含起止位置与氨基酸序列）；
   - 各自的口袋残基逐一屏蔽汇总（同时汇报两种屏蔽口径的 Top-5 / Top-10 交互命中率与 AUROC，并展开表现更清晰口径的 Top-10 残基明细表：残基名/编号、$\Delta \hat{y}_i$、最小距离、几何相互作用类型）。
3. **Section 3: 2 组 Case B 候选（`1o37 vs 1ghz`, `1k1j vs 1pph`）深度对比表**
   - 6 种因果通路干预下，$A$、$B$ 的预测值及亲和力差值 $\Delta \hat{y}_{A-B}$ 变化表；
   - 每组配对的 Top-10 差异因果残基表（含残基名/编号、$A$ 与 $B$ 的 $\Delta \hat{y}_i$、差值、最小距离及差异几何相互作用）。
4. **Section 4: 原始 PDB 作者编号与配体一致性核查**
   - 逐一说明 7 个复合物是否成功映射回原始 PDB author residue numbering；
   - 特别核查并列出 `4gkh`、`3zm6`、`4mq6` 缓存中实际输入模型的配体 SMILES 与重原子数（确认 `4gkh` 的配体是抑制剂 1-NA-PP1 而非底物卡那霉素）。
5. **Section 5: 异常与诚实风险汇报**
   - 如实报告任何与预期方向不符的结果（例如某条通路屏蔽后误差反而下降、两种残基屏蔽口径差异很大、某复合物因果敏感残基与几何相互作用无显著重合、原始 PDB 缺失等），不得隐瞒或美化，以便据此敲定最严谨的论文表述与最终 Case A / Case B。