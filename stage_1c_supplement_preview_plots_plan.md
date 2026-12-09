# ISMB Section 3.4 Supplement (Stage 1C): Cohort Occlusion, 3D Pathway Check & Visual Previews

## 0. 任务目标与严格红线（Codex 必读）

本阶段有两个目的：
1. 完成两项轻量级补充验证（预计 GPU 总耗时 2–5 分钟），补齐群体水平的局部 3D 因果证据链。
2. 直接画出 **Fig. 4a 新版预览图** 以及 **Case A（`4gkh` vs `3zm6`）** 和 **Case B（`1o37 vs 1ghz` vs `1k1j vs 1pph`）** 的高分辨率对比预览图（PNG + PDF），供人工直接看图拍板最终入选案例。

### 严格红线
* **严禁重训模型或修改 checkpoint 权重**（沿用已校验的 `Full` checkpoint：`sha256=f5ecc499732ad62503b73b64d1488b1aa19032c052208d33ee6db4c2dee437ad`）。
* **严禁拆分、分析、画图或提及 `delta_y_pair` / `y_base`**。一切结果均只使用模型最终输出 `y_full`（原始 $-\log_{10}(C/\text{M})$ 尺度）。
* **不得覆盖 Stage 1 / Stage 1B 已封存文件**：本阶段所有产出写入新目录 `results/case_study/stage1c_supplement/`，预览图写入 `results/case_study/stage1c_supplement/previews/`。

---

## 1. 任务一：全测试集上游 3D 界面通路与全记忆对照干预（`scripts/case_study/08_mpn_3d_pathway_ablation.py`）

Stage 1B 表明仅置零 Transformer 层的 `B_cross` 几乎不影响输出，而上游 MPN 局部掩蔽效应显著。请在 LP-PDBBind 官方共同测试集（$N = 4,291$）上补充以下 **2 组纯 eval 推理干预**（与 Stage 1B 的 6 组结果合并汇总，输出至 `results/case_study/stage1c_supplement/pathway_ablation_v2.csv`）：

1. `zero_mpn_interface`：在推理时阻断上游 MPN 的局部 3D 界面交互贡献（请检查模型 `forward` 代码，将 MPN 产生的界面更新/摘要输出置零，同时保留完整全链跨模态记忆 $M$ 与基础节点特征；在报告中准确注明置零的张量/模块名）。
2. `mask_all_cross_modal_memory`：在跨模态注意力（Eq. 6）中同时屏蔽全部蛋白全链记忆与 $t_{\text{mol}}$（作为全局上下文干预的对照上限）。

### 统计输出要求
* 复用 Stage 1B 的统计口径，分别在 `all_common_test` ($N=4,291$)、`protein_lt040` ($N=1,234$)、`ligand_lt040` ($N=2,590$) 和 `both_lt040` ($N=723$) 四个子集上，报告 5 项指标、相对 `baseline_intact` 的变化量、平均绝对偏移、偏移 $>0.25$ 的样本占比及双侧配对 Wilcoxon $p$ 值。
* 同时提取 `3zm6`, `4gkh`, `4mq6`, `1o37`, `1ghz`, `1k1j`, `1pph` 这 7 个候选复合物在这 2 组新条件下的预测值。

---

## 2. 任务二：群体水平口袋残基因果屏蔽验证（$N = 100$ 分层抽样，`scripts/case_study/09_cohort_occlusion_100.py`）

为证明“局部口袋残基因果屏蔽能够识别真实理化相互作用”是群体普遍规律而非仅存在于 7 个精选案例中：

1. **分层抽样**：从 LP-PDBBind 官方共同测试集（$N = 4,291$）中，按真实亲和力 `y_true` 的 10 分位数做分层随机抽样（固定随机种子 `20261001`），抽取 **$N = 100$ 个复合物**（排除无有效几何相互作用残基或全为相互作用残基的退化样本，确保有效评估数 $= 100$）。
2. **逐残基屏蔽**：对这 100 个复合物中的每一个有效口袋残基，运行 Stage 1B 验证有效的 `mpn_plus_transformer_occlusion`（在 `forward` 前置 `batch["pocket_mask"][b, i] = False`），计算每个残基的因果贡献 $\Delta \hat{y}_i = \hat{y}_{\text{intact}} - \hat{y}_{\text{mask}(i)}$。
3. **群体汇总统计**（保存逐样本结果至 `cohort_occlusion_100.csv`，汇总至 `cohort_occlusion_summary.json`）：
   * $|\Delta \hat{y}_i|$ 识别几何相互作用残基的 **Mean ± SD & Median AUROC**（与随机期望 $0.50$ 做单样本/配对 Wilcoxon 检验）；
   * **Top-5 命中率**（Mean ± SD & Median）对比每个复合物自身的**随机期望命中率**（交互残基数 / 口袋总残基数），给出配对 Wilcoxon $p$ 值与平均富集倍数（**EF@5**）；
   * **Top-10 命中率**对比随机期望命中率及配对 Wilcoxon $p$ 值。

---

## 3. 任务三：生成全部候选可视化预览图（`scripts/case_study/10_plot_candidate_previews.py`）

请使用与论文 Fig. 2 / Fig. 3 一致的科研配色（深蓝 `#2B5B84` 代表 `Full`、砖红 `#B84A49` 代表关键高亮/相互作用、灰蓝/浅灰代表基线与消融），为每个预览图同时保存 **300 DPI PNG**（方便人工直接看图）和 **PDF 矢量图**至 `results/case_study/stage1c_supplement/previews/`：

### 预览图 1：`preview_fig4a_mechanistic.png`（测试集级定量机制三联图）
* **左子图**：跨模态 `value_weighted` 检索分布堆叠条形图（`G`, `P`, `L` 在 `in_pocket`, `distal_non_pocket`, `t_mol` 的占比，标出数值与平均口袋长度占比虚线 $24.8\%$）。
* **中子图**：因果通路反事实干预退化对比图（展示 `mask_distal_protein_memory`, `mask_in_pocket_protein_memory`, `mask_tmol_memory`, `zero_mpn_interface` 在全测试集及双重 OOD 子集 `both_lt040` 上的 $\Delta\text{RMSE}$ 与预测偏移 $>0.25$ 比例）。
* **右子图**：$N = 100$ 群体口袋残基因果屏蔽验证（箱线图/小提琴图展示 AUROC 分布与 Top-5 命中率 vs. 随机基线对比，标注 $p$ 值与平均富集倍数）。

### 预览图 2 & 3：Case A 两大候选对比图
分别生成 **`preview_caseA_4gkh.png`** 和 **`preview_caseA_3zm6.png`**，每张图包含 3 个清晰子图：
* **左上**：多模型预测值水平条形图对比（`Ground Truth`, `Full (Ours)`, `1D-only`, `3D-only`, `TANKBind`, `CASTER-DTA`, `3DProtDTA`，标注真实值虚线与各模型预测值/误差）。
* **左下**：沿全链序列 $1 \dots L$ 的跨模态 `value_weighted` 信息流剖面曲线（灰底阴影标出口袋残基区间，高亮标注 Top-3 口袋外远端检索峰及对应的 PDB 作者残基编号，右侧附 `t_mol` 柱状图）。
* **右侧**：`mpn_plus_transformer_occlusion` 的 **Top-12 因果重要口袋残基**水平条形图（纵轴直接标注 **PDB 作者残基名与编号**，如 `Phe53`, `Ile215`, `Ile101`；按是否命中几何相互作用上色区分——如砖红标出 H-bond/$\pi$-stacking/hydrophobic 并注明交互类型与距离，浅灰标出无直接几何接触残基；图内标注该复合物的 `AUROC` 与 `Top-5 hit rate`）。
* *附加*：同时为 `4gkh` 和 `3zm6` 各生成一份可直接在本地 PyMOL 运行的 `.pml` 脚本（`pymol_4gkh.pml`, `pymol_3zm6.pml`），高亮配体与 Top-6 因果关键残基。

### 预览图 4 & 5：Case B 两大候选配对对比图
分别生成 **`preview_caseB_1o37_1ghz.png`** 和 **`preview_caseB_1k1j_1pph.png`**，每张图包含 3 个清晰子图：
* **左侧**：RDKit 绘制的强结合配体（$A$）与弱结合配体（$B$）2D 分子结构图，高亮两者的差异子结构（最大公共子结构 MCS 之外的官能团），并标注 Tanimoto 相似度与实验亲和力。
* **中间**：亲和力差值 $\Delta \hat{y}_{A-B}$ 对比柱状图（`Ground Truth`, `Full (Ours)`, `1D-only`, `3D-only`, `TANKBind`, `CASTER-DTA`, `3DProtDTA` 以及 `Full (mask_tmol)`，直观展现 `Full` 准确拉开差距而 `1D-only`/基线严重压缩或反转）。
* **右侧**：对齐后的关键口袋残基因果贡献对比图（展示 `mpn_plus_transformer_occlusion` 中 Top-8 差异残基在配体 $A$ 与 $B$ 中各自的 $\Delta \hat{y}_i$ 并排柱状图，纵轴标注 **PDB 作者编号**，如 `His57`, `Gln192`, `Trp215`，并星号标注 `A-only` 新增几何相互作用）。

---

## 4. 必须生成的标准回传文档

运行结束后，生成单个汇总文档：
> **`results/case_study/stage1c_supplement/FEEDBACK_FOR_WRITING_V3.md`**

必须包含：
1. **Section 1**：新增 2 组通路干预（`zero_mpn_interface`, `mask_all_cross_modal_memory`）在全集与 3 个 OOD 分层上的完整指标表，以及实际置零的模块/张量说明。
2. **Section 2**：$N = 100$ 群体口袋残基因果屏蔽汇总表（AUROC、Top-5 / Top-10 命中率、随机基线、EF@5 及配对 Wilcoxon $p$ 值）。
3. **Section 3**：全部 5 张预览 PNG/PDF 图的文件路径清单，确认全部成功渲染无报错。