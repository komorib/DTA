# ISMB Manuscript Section 3.4: Case Study & Mechanistic Interpretability Execution Plan

## 0. 核心目标与严格红线（Codex 必读）

本任务旨在为论文 **Section 3.4 (Case study)** 提供**测试集级定量机制验证**与**两个互补 OOD 案例深度剖析**的完整实验数据、统计检验结果与候选可视化材料。

### 严格红线（Strict Constraints）
1. **严禁分析或提及输出层残差**：所有代码、统计表、图表、汇报文档中，**不得**拆分、计算、画图或提及 `delta_y_pair`（$\Delta y_{\text{pair}}$）与 `y_base`（$\hat{y}_{\text{base}}$）。预测结果一律只使用模型最终输出 `y_pred`（还原到原始 $-\log_{10}(C/\text{M})$ 尺度）。
2. **严禁重新训练模型**：全部实验基于已有训练好的 checkpoint 做纯推理与 PyTorch forward hook 提取，不得修改任何模型权重或推理数值。
3. **只围绕两大主干机制展开**：
   - **机制一：跨模态全局上下文检索（Section 2.4, Eq. 6）**：$Q = H$（$N = 1 + N_P + N_L$，即 `[G, P, L]`），$K = V = M = \text{Concat}_L(H_P, t_{\text{mol}})$（长度 $L+1$），$N_h = 8$ 头。验证局部口袋和配体是否主动检索了**口袋外全链远端残基**和**全局分子 token $t_{\text{mol}}$**。
   - **机制二：几何偏置 3D 界面交互注意力（Section 2.4, Eq. 9）**：4 层 Pre-LN Geometry-Biased Transformer 的注意力矩阵 $A^{(l)} \in \mathbb{R}^{8 \times N \times N}$ 中的**口袋残基—配体原子跨界面子块** $P \leftrightarrow L$，以及每层学到的几何偏置缩放权重 $\lambda^{(l)} \in \mathbb{R}^8$。验证在全局上下文引导下，模型是否比纯距离基线（$1/d_{ij}$）及 `3D-only` 更精准地识别真实非共价相互作用（氢键、盐桥、$\pi$-$\pi$ 堆积、疏水接触、卤键/金属配位）。
4. **必须做两阶段执行**：
   - **当前阶段（Stage 1，立刻执行）**：完成 Phase 0–3 的全部推理、统计、案例筛选，并生成汇总回传报告 `results/case_study/FEEDBACK_FOR_WRITING.md`。
   - **定稿阶段（Stage 2，等待人工确认 PDB ID 后执行）**：按最终选定的 Case A 和 Case B 的 PDB ID，运行 Phase 4 脚本生成 300+ DPI 论文级 Fig. 4 矢量图与 PyMOL 3D 渲染脚本。

---

## 1. 论文基准信息与强制自检标准

- **主评测集**：LP-PDBBind 官方共同测试集（$N = 4,291$）；原生完整测试集（$N = 4,751$）。
- **备选冷启动子集**（仅在 Case B 候选不足时补充检索）：`cold-ligand` ($N=804$)、`cold-protein` ($N=253$)、`cold-both` ($N=565$)。
- **标签反标准化参数**：`mean = 6.2377`, `std = 1.8774`（$\hat{y}_{\text{orig}} = \hat{y}_{\text{norm}} \times 1.8774 + 6.2377$）。
- **6 个外部基线**：`TANKBind`, `CASTER-DTA`, `3DProtDTA`, `GraphDTA-GIN`, `DeepDTAGen`, `AttentionMGT-DTA`。
- **2 个消融模型**：`1D-only`, `3D-only`。
- **强制一致性校验（Sanity Check）**：在跑任何下游统计前，必须先验证 `Full` 模型重新推理得到的 `y_pred` 在 $N=4,291$ 共同测试集上精确复现论文 Fig. 2 指标（容差 `1e-4`）：
  - `CI = 0.6899`, `RMSE = 1.4398`, `MAE = 1.1371`, `Pearson = 0.5695`, `Spearman = 0.5412`。
  - 若指标不一致，**立刻停止并报错排查**（检查 checkpoint、EMA 权重、测试集 ID 交集对齐、反标准化公式），不得带着错误预测继续跑后续实验。

---

## 2. 执行流程（Phase 0 – Phase 4）

> **输出根目录**：`results/case_study/`  
> **脚本目录**：`scripts/case_study/`

### Phase 0：仓库结构、Checkpoint 与环境自检（`00_env_audit.py`）
请先自动扫描当前仓库并确认以下信息（若某些路径找不到，请打印明确清单提示用户补充）：
1. 定位 `Full`、`1D-only`、`3D-only` 三个模型的模型定义代码与最佳验证集 CI checkpoint 路径。
2. 检查 **`3D-only` 是否包含 4 层几何偏置 Transformer**（即是否可提取 `A^(l)`）：
   - 若包含：后续 Phase 2/3 同时提取并对比 `Full` vs. `3D-only` vs. `1/d` 的界面注意力。
   - 若不包含：仅提取 `3D-only` 的预测值 `y_3d`，Phase 2 改为对比 `Full`（逐层 $l=1 \dots 4$ 及全层均值）vs. `1/d`。
3. 定位 $N=4,291$ 共同测试集的 PDB ID 列表、真实标签、6 个外部基线的预测结果文件、训练集与测试集序列/配体相似度元数据（如有）、以及原始 3D 复合物结构文件（`.pdb` / `.sdf` / `.mol2`）。
4. 检查 Python 依赖环境：是否已安装 `plip`、`rdkit`、`biopython`、`scipy`、`matplotlib`、`seaborn`、`pymol`（若未安装 `plip`，Phase 2 自动启用 RDKit + BioPython 几何相互作用检测方案，**无需强行联网安装重型依赖**）。

---

### Phase 1：主干推理与注意力 Hook 提取（`01_extract_backbone_interp.py`）
在 $N=4,291$ LP-PDBBind 共同测试集上运行纯推理（eval 模式，禁用 dropout，使用与论文一致的 EMA 权重）：

1. **统一预测表** (`results/case_study/all_test_predictions.parquet`)：
   - 字段：`pdb_id`, `y_true`, `y_full`, `y_1d`, `y_3d`, `y_TANKBind`, `y_CASTER`, `y_3DProtDTA`, `y_GraphDTA`, `y_DeepDTAGen`, `y_AttentionMGT`, 以及各模型绝对误差 `abs_err_*`。
   - 若可用，合并蛋白 UniProt ID / 蛋白序列、配体 SMILES、晶体分辨率、以及与训练集的最大蛋白序列一致性和最大配体 Morgan Tanimoto 相似度（若仓库无现成相似度表，可用 RDKit 快速计算每个测试配体与训练配体的最大 Tanimoto 相似度；蛋白序列相似度视计算耗时决定是否全量计算，至少必须对 Phase 3 筛选出的 Top-30 候选复合物计算精确的训练集最大序列一致性）。
2. **跨模态全局上下文注意力统计（Eq. 6）** (`results/case_study/cross_modal_summary.parquet`)：
   - 利用 forward hook 从 `Full` 的跨模态多头注意力层提取：
     - 原始 Softmax 权重 $\alpha^{\text{cm}}_{h, q, k} \in [0, 1]$（形状 $[8, N, L+1]$）
     - **Value-weighted 信息流模长** $w^{\text{cm}}_{h, q, k} = \|\alpha^{\text{cm}}_{h, q, k} \cdot V_{h, k}\|_2$（按 $k$ 归一化为分布，用于排除 Transformer attention sink 干扰）
   - 根据每个复合物的口袋残基在全链中的原始索引集合 $\mathcal{I}_{\text{pocket}}$，将长度为 $L+1$ 的 memory 划分为三块：
     - `in_pocket`（$k \in \mathcal{I}_{\text{pocket}}$）
     - `distal_non_pocket`（$k \in \{0,\dots,L-1\} \setminus \mathcal{I}_{\text{pocket}}$）
     - `t_mol`（$k = L$）
   - 分别对三类 Query（`G`, `P`, `L`）跨 8 头和同类 token 求平均，记录两个口径（raw attention 与 value-weighted）落入三个区域的占比，同时记录 `pocket_length_ratio = |I_pocket| / L`（用于后续对比“远端注意力占比是否仅由长度决定”还是具有选择性）。
3. **几何偏置 3D 界面注意力（Eq. 9）**：
   - 从 `Full`（以及 `3D-only`，若其包含该层）提取 4 层 Transformer 的注意力权重 $A^{(l)} \in \mathbb{R}^{8 \times N \times N}$ ($l=1,2,3,4$)。
   - 对每一层提取口袋残基 $P$ 与配体原子 $L$ 之间的对称跨界面注意力（跨 8 头平均）：
     $$S^{(l)}_{ij} = \frac{1}{2}\left(A^{(l)}_{P_i \to L_j} + A^{(l)}_{L_j \to P_i}\right)$$
     以及 4 层均值 $S^{\text{mean}}_{ij} = \frac{1}{4}\sum_{l=1}^4 S^{(l)}_{ij}$。
   - 同时提取并保存 `Full` 模型 4 层学到的几何偏置头权重矩阵 $\lambda^{(l)} \in \mathbb{R}^{4 \times 8}$ 至 `results/case_study/lambda_weights.json`。
   - 为避免磁盘爆炸：
     - 全量 $N=4,291$ 仅存统计摘要和指标；
     - 对 Phase 2 抽样的相互作用分析集（$N=500$ 或全量）和 Phase 3 选出的 Top-30 候选复合物，保存完整的逐残基跨模态曲线（长度 $L+1$）及完整 $P \leftrightarrow L$ 注意力矩阵与距离矩阵（存为 `results/case_study/detailed_npz/<pdb_id>.npz`）。

---

### Phase 2：测试集级定量机制验证（`02_mechanistic_stats.py`）
生成 `results/case_study/mechanistic_stats.json`，必须包含以下三项完整统计：

1. **跨模态全局检索分布统计（全量 $N=4,291$）**：
   - 分别报告 `G`, `P`, `L` 三类 Query 在 `in_pocket`, `distal_non_pocket`, `t_mol` 上的均值、标准差、中位数（同时给出 **raw attention** 和 **value-weighted** 两套口径）。
   - 计算每个复合物的“单位残基注意力密度比”（`per_residue_attn_in_pocket / per_residue_attn_distal`）以及蛋白侧远端检索占比，确保结论客观严谨。
2. **真实非共价相互作用富集检验（核心定量证据）**：
   - **相互作用标注**：
     - 优先使用 `plip` 对复合物 3D 结构进行注释；若无 `plip`，使用 RDKit + BioPython 实现标准理化几何规则（记录具体阈值）：
       - 氢键（H-bond）：供体/受体杂原子（N/O/F）距离 $\le 3.5\ \text{\AA}$（若含氢则检查夹角）；
       - 盐桥（Salt bridge）：带正电残基（Arg/Lys/His）与带负电配体原子（或 Asp/Glu 与带正电配体原子）距离 $\le 4.0\ \text{\AA}$；
       - 疏水接触（Hydrophobic）：蛋白非极性碳原子与配体疏水碳/卤素原子距离 $\le 4.0\ \text{\AA}$；
       - $\pi$-$\pi$ 堆积（Pi-stacking）：芳香环质心距离 $\le 5.5\ \text{\AA}$ 且法向量夹角满足平行或 T 型条件。
     - 样本量：若单复合物耗时 $<0.1\text{s}$，跑全量 $N=4,291$；否则按真实亲和力分位数分层随机抽样 $N=500$（固定随机种子 `20261001`），并记录实际成功解析的复合物数 `N_evaluated`。
   - **双粒度评测**（过滤掉正样本数为 0 或全为正样本的复合物）：
     - **粒度 A — 残基–原子对级（Pair-level，范围 $d_{ij} \le 6.0\ \text{\AA}$）**：以是否为真实相互作用残基–原子对为二元标签，分别评估以下打分器的 **Mean AUROC**、**Mean AUPRC**、**Mean EF@10**（Top-10 富集倍数）：
       1. `Full` 逐层界面注意力 $S^{(1)}, S^{(2)}, S^{(3)}, S^{(4)}$ 及均值 $S^{\text{mean}}$
       2. `3D-only` 界面注意力（若架构支持）
       3. 纯距离倒数基线 $1 / d_{ij}$
     - **粒度 B — 关键结合残基级（Residue-level，覆盖全部口袋残基）**：将界面注意力按配体原子求和 $S_i = \sum_j S_{ij}$，以是否为参与真实非共价相互作用的关键口袋残基为二元标签，对比 `Full` ($S^{(1..4)}, S^{\text{mean}}$) vs. `3D-only`（若有）vs. 最小距离倒数 $1 / \min_j d_{ij}$ 的 **Mean AUROC**、**Mean AUPRC**、**Mean EF@5**。
   - **统计显著性**：所有对比（`Full` vs. `1/d`、`Full` vs. `3D-only`）均计算配对 Wilcoxon 符号秩检验（paired Wilcoxon signed-rank test）双侧 $p$ 值与差值均值。
3. **几何偏置层权重 $\lambda^{(l)}$ 汇总**：
   - 报告 4 层每层 8 个头的 $\lambda^{(l)}$ 均值、标准差、最小/最大值，确认几何偏置在所有层均有效激活而非退化为零。

---

### Phase 3：两个互补案例自动化筛选（`03_select_cases.py`）

为防止筛选阈值过严导致空结果，请采用**分层递进筛选（Tier 1 严格标准 -> 若不足 10 个自动放宽至 Tier 2 并记录实际使用的条件）**，分别输出 Top-15 候选表供人工与论文撰稿审定。

#### Case A：困难 OOD 复合物——全局上下文引导局部 3D 界面建模
- **文件输出**：`results/case_study/case_a_candidates.csv`（Top-15）
- **筛选范围**：LP-PDBBind 共同测试集（$N=4,291$）。
- **Tier 1 严格条件**：
  1. `|y_full - y_true| <= 0.35`
  2. `|y_1d - y_true| >= 1.0` 且 `|y_3d - y_true| >= 1.0`
  3. 最强外部基线失准：`|y_TANKBind - y_true| >= 1.0` 且 `|y_CASTER - y_true| >= 1.0`
  4. 机制有效：相互作用识别 AUROC（使用 Phase 2 表现最好的层或 $S^{\text{mean}}$）$\ge 0.75$（若 `3D-only` 有注意力，优先选 `AUROC_full - AUROC_3d >= 0.08`）。
  5. 优先低训练相似度（蛋白最大序列一致性 $< 40\%$、配体最大 Tanimoto $< 0.40$）及高晶体分辨率（$\le 2.5\ \text{\AA}$）。
- **Tier 2 放宽条件**（仅当 Tier 1 候选 $< 5$ 时启用）：放宽 `|y_full - y_true| <= 0.50`，单模态与基线误差放宽至 `>= 0.80`。
- **CSV 必含字段**：`pdb_id`, `target_name/uniprot_id`, `resolution`, `train_max_seq_id`, `train_max_tanimoto`, `y_true`, `y_full`, `y_1d`, `y_3d`, `y_TANKBind`, `y_CASTER`, `y_3DProtDTA`, `y_GraphDTA`, `pair_auroc_full`, `pair_auroc_3d`, `pair_auroc_dist`, `res_auroc_full`, `distal_attn_frac`, `tmol_attn_frac`, `top5_distal_residue_ranges`, `top8_attended_contacts_with_plip_type`。

#### Case B：同靶点强弱结合对比 / 活性悬崖——显式 3D 界面特异性
- **文件输出**：`results/case_study/case_b_candidates.csv`（Top-15 配对）
- **筛选范围**：优先在 LP-PDBBind 共同测试集（$N=4,291$）内按**同一蛋白靶点**（相同蛋白序列哈希或 UniProt ID）分组；若有效配对 $< 5$ 组，同步扫描 `cold-ligand` 测试集（$N=804$）并明确标注 `source_split`。
- **Tier 1 严格条件**（同一靶点下的强结合配体 $A$ 与弱结合配体 $B$）：
  1. 实验亲和力差距大：$y_A - y_B \ge 2.0$（结合常数差 $\ge 100$ 倍）。
  2. 两配体具有结构可比性：Morgan 指纹（radius=2, 2048 bit）Tanimoto 相似度 $\in [0.35, 0.90]$（按相似度从高到低优先排序，突出活性悬崖）。
  3. `Full` 准确捕捉差距：`y_full_A > y_full_B` 且 `|(y_full_A - y_full_B) - (y_true_A - y_true_B)| <= 0.60`。
  4. `1D-only` 严重低估或反转：`y_1d_A - y_1d_B <= 0.80`（或比 `Full` 对差值的预测误差大至少 `0.80`）。
- **Tier 2 放宽条件**（仅当 Tier 1 候选 $< 5$ 时启用）：放宽 Tanimoto 相似度下限至 `0.20`（允许同靶点不同骨架强弱对比）或将 `y_true_A - y_true_B` 放宽至 `>= 1.5`。
- **CSV 必含字段**：`source_split`, `target_name/uniprot_id`, `pdb_A`, `pdb_B`, `tanimoto_AB`, `smiles_A`, `smiles_B`, `y_true_A`, `y_true_B`, `delta_true`, `y_full_A`, `y_full_B`, `delta_full`, `y_1d_A`, `y_1d_B`, `delta_1d`, `y_3d_A`, `y_3d_B`, `y_TANKBind_A`, `y_TANKBind_B`, `y_CASTER_A`, `y_CASTER_B`, `diff_interactions_A_only`, `top_diff_attended_residues_A_minus_B`。

---

### Phase 4：作图脚本预备（`04_plot_fig4.py` — 支持命令行参数）
提前写好可复用的绘图与 PyMOL 生成脚本，支持传入 `--case_a <PDB_ID> --case_b <PDB_A>,<PDB_B>`：
- 配色与论文 Fig. 2 / Fig. 3 保持一致：深蓝 `#2B5B84`（Model Full）、砖红 `#B84A49`（高亮交互/关键对比）、灰蓝/浅灰（Baselines / Ablations）。
- 产出 4 个独立 300+ DPI 矢量图/渲染脚本（便于最终拼成 Fig. 4）：
  - `fig4a_mechanistic_stats.pdf`: 左图跨模态注意力分布堆叠条形图；右图 `Full` vs. `3D-only`（若有）vs. `1/d` 识别真实相互作用的 AUROC / EF@10 对比图。
  - `fig4b_caseA_profile.pdf`: 上图多模型预测值水平对比；下图全链序列 $1 \dots L$ 跨模态注意力曲线（灰底阴影标出口袋残基区间，标出 Top 远端高亮残基区间 + 右侧 $t_{\text{mol}}$ 柱）。
  - `fig4c_caseA_pymol.pml`: 可直接用 PyMOL 运行的 3D 渲染脚本（展示蛋白口袋 cartoon/sticks、配体 sticks、按 $S_{ij}$ 权重缩放虚线粗细的 Top-8 高注意力接触及 PLIP 交互类型标签）。
  - `fig4d_caseB_cliff.pdf`: Case B 强弱结合配体 2D RDKit 结构对比（高亮最大公共子结构 MCS 外的差异官能团）、Full vs. 1D-only 预测差值柱状图、以及关键口袋残基注意力差值条形图。
- **在 Stage 1 中**：先直接画出 `fig4a_mechanistic_stats.pdf`，并对 Case A Top-1 和 Case B Top-1 试跑出预览图以验证脚本无报错；待人工选定最终 PDB ID 后再用指定参数重跑定稿版。

---

## 3. 必须自动生成的标准回传文档（极其重要）

Stage 1 运行完毕后，请编写脚本 `05_build_feedback_report.py`，将全部核心结果汇总生成**单个 Markdown 文件**：

> **`results/case_study/FEEDBACK_FOR_WRITING.md`**

该文档必须严格包含以下 6 个板块（纯文本/Markdown 表格，方便用户直接复制回传给论文撰写助手）：

1. **Section A: 环境与校验摘要**
   - 实际使用的 checkpoint 路径、`3D-only` 是否含几何偏置 Transformer、相互作用标注工具（`PLIP` 或 `RDKit/BioPython 几何规则`及具体距离阈值）、实际解析的复合物数量 `N_evaluated`。
   - **Sanity Check 指标表**：重新推理得到的 `Full`、`1D-only`、`3D-only` 在 $N=4,291$ 共同测试集上的 5 项指标（CI, RMSE, MAE, Pearson, Spearman），明确注明是否与论文 Fig. 2 一致（`CI=0.6899, RMSE=1.4398`）。
2. **Section B: 测试集级跨模态全局检索结果（Full, N=4,291）**
   - 完整表格：行 = Query 类型（`G`, `P`, `L`），列 = `in_pocket`, `distal_non_pocket`, `t_mol`（分别给出 **Raw Attention** 和 **Value-Weighted** 两张表，格式为 `Mean ± SD`，并附平均口袋长度占比 `|I_pocket| / L`）。
3. **Section C: 界面注意力识别真实非共价相互作用的富集结果**
   - 完整表格：分别列出 **Pair-level ($d \le 6.0\ \text{\AA}$)** 和 **Residue-level** 下，`Full (Layer 1, 2, 3, 4, Mean)`、`3D-only`（若有）、`1/d` 的 `AUROC`, `AUPRC`, `EF@10 (或 EF@5)`，以及 `Full` vs. `1/d`、`Full` vs. `3D-only` 的配对 Wilcoxon $p$ 值。
   - 附上 4 层 $\lambda^{(l)}$ 的统计表（每层 8 个头的均值 ± 标准差与范围）。
4. **Section D: Case A 候选清单（Top-10）**
   - 注明触发的是 Tier 1 还是 Tier 2 条件、命中总数。
   - Markdown 表格列出 Top-10 候选的完整指标（PDB ID、靶点/配体信息、分辨率、训练相似度、真实值与各模型预测值、相互作用 AUROC、远端注意力占比与远端峰残基区间）。
   - 对 **Top-3 候选**，额外展开列出每个复合物的 **Top-8 高注意力残基–原子接触明细**（残基名/编号、配体原子元素/编号、距离 Å、注意力权重、对应 PLIP 交互类型）。
5. **Section E: Case B 候选清单（Top-10 配对）**
   - 注明来源数据集（LP-PDBBind test / cold-ligand）与触发条件（Tier 1 / Tier 2）。
   - Markdown 表格列出 Top-10 配对（靶点、PDB A/B、Tanimoto 相似度、真实值及差值、Full/1D-only/3D-only/TANKBind/CASTER 预测值及差值）。
   - 对 **Top-3 配对**，额外展开列出两个配体的 SMILES、仅存在于高亲和力配体 A 的 PLIP 关键交互，以及注意力增幅最大的前 5 个口袋残基。
6. **Section F: 异常与风险自查**
   - 如实汇报任何异常现象（例如：某层注意力低于 `1/d`、Raw attention 存在 attention sink 但 Value-weighted 正常、某些 PDB 缺少 3D 文件或解析失败、Case B 在 LP-PDBBind 测试集内高相似度对稀缺等），不要隐瞒或美化数据，便于后续做科学的论证策略调整。