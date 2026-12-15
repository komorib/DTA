# LP-PDBBind：30/35/40/45% 蛋白相似度分层

固定既有 Full 模型及实际训练集 11,037 条，给原始测试集 4,860 条分别标记相对实际训练集的最大蛋白序列一致性是否 ≤30%、≤35%、≤40%、≤45%。模型已有 4,751 条测试预测，直接复用，不训练或推理，不增加模型或阈值。

```bash
bash scripts/lp_similarity_thresholds/run_cpu.sh
```

使用原始 `data/LP_PDBBind.csv` 的 `seq`，按官方当前全局比对代码移除 `:` 链分隔符。比对为全局 Needleman–Wunsch、BLOSUM62、gap open −10、extend −0.5，identity 为相同残基数除以含 gap 的总比对长度。固定 test 在前、train 在后，使用 Biopython 1.79 首条最优路径的同分规则。

算法保留四个阈值标签的严格准确性：先用长度/组成上界和 SIMD 全局比对证书排除不可能超过 30% 的训练序列；其余调用与官方首路径逐项核对过的 C 实现。若找到 >45% 的真实比对见证，四个标签均为 false。只有精确求得最大值时填写 `max_identity_exact`，其余输出明确的上下界；阈值用整数交叉乘法判断。旧局部比对的训练见证只用于候选排序，未复用任何旧相似度数值，也未据此删除候选。

SIMD 证书的证明：将一个任意全局比对的得分定义为 `10 × 匹配数 − 3 × 对齐长度`，则用 match=7、mismatch=−3、线性 gap=−3 的全局动态规划可求其最大值。若该最大值 ≤0，所有可能比对的 identity 都 ≤0.30，因此官方 BLOSUM62 首条最优比对也满足该上界。该证书不改变任何四阈值分组。

当前任务沿用历史固定 train 与 test；配体保留历史 LP 划分规则，不按 30–45% 另行筛选。官方 2026-12-13 清理部分 train/val 的新划分不替换旧 checkpoint 的训练参考。

新产物都位于 `results/lp_pdbbind_similarity_thresholds_20261213/`：

- `test_similarity_labels.csv`：所有原始测试样本、四标签、明确的相似度上下界及预测覆盖。
- `full_predictions_with_similarity.csv/.parquet`：4,751 条冻结 Full 预测与标签连接表。
- `threshold_metrics.csv`、`RESULTS.md`：四个累计子集的样本数和 CI/RMSE/MAE/Pearson/Spearman。
- `protocol.json`、`input_audit.json`、`label_complete.json`、`status.json`：参数、来源和校验记录。
- `final_validation.json`：独立官方比对见证回放、四组指标和结果包校验。
- `transfer/`：结果专用 ZIP、SHA256 与 receipt，包含报告、表格和小型来源记录。

`runtime/` 是本机编译库，`label_shards/` 是可续算的序列证书缓存，均不进入结果包。CPU worker 根据主机实时空闲量调整，并降低调度优先级，避免挤占现有任务。

## 六个既有外部模型的相同分层

用户追加授权后，复用正式 `LP_PDBBind_ExternalFair_v1` 六模型冻结预测，与当前 Full 共享上述四标签：

```bash
/home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python scripts/lp_similarity_thresholds/build_external_results.py
/home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python scripts/lp_similarity_thresholds/check_external_results.py
```

产物在同一结果目录的 `external_models/`。`RESULTS.md` 和 `common_threshold_metrics.csv` 以七者共同覆盖的 4,291 个 PDB 为基底再分层，四组共同 N 分别为 695、1,070、1,374、1,485；`native_threshold_metrics.csv` 另保留各模型自身可用预测的全部覆盖。两种口径分开，不混用样本数。

所有标签的训练参考仍为 Full 实际训练 11,037 条，并非外部模型各自训练池。外部实际训练数不同，分层只用于同一固定测试子集的比较。使用的六个模型为 TankBind、CASTER-DTA、3DProtDTA、GraphDTA、DeepDTAGen、AttentionMGT-DTA，没有使用历史 pretrained 诊断结果或旧 Full v2。`source_audit.json` 记录冻结预测、checkpoint、历史封存报告及原标签的来源哈希。结果专用 ZIP 在 `external_models/transfer/`，不更改原 Full 结果包。

## 追加 ≤20%、≤25%：六个阈值

2026-12-14 按用户要求将上限扩展为 20%、25%、30%、35%、40%、45%，仍使用当前 Full 和六个外部模型的既有预测。

```bash
bash scripts/lp_similarity_thresholds/run_cpu_six.sh
```

新产物单独存放在 `results/lp_pdbbind_similarity_thresholds_20_45_20261214/`。原四阈值产物保持封存；新标签逐行保留四个旧标记，原 Full、共同样本和 native 的旧四组指标按原顺序复算并要求数值完全相等。

旧计算对部分样本只证明相似度 ≤30%，不能直接用于判定 ≤20% 或 ≤25%。`extend_lower_thresholds.py` 先复用已有精确值或足以判定两个新标签的上下界，再对未决序列补算。新增 SIMD 证书最大化 `5×匹配数−对齐长度`（match=4、mismatch=−1、线性 gap=−1），非正最优分证明所有全局比对 identity 均 ≤20%；未被证书排除的训练序列继续用原官方首条最优路径计算。真实 identity >25% 的见证可终止两个新标签的判定，新旧上下界取交集，连续最大值仍只在精确求得时填写。

`threshold_metrics.csv` 为 Full 六组全覆盖指标；`common_threshold_metrics.csv`、`native_threshold_metrics.csv` 分别有 42 行。共同集仍为七模型均有预测的 4,291 个 PDB，再按六阈值筛选；所有模型共用相对 Full 训练集的标签。报告和结果专用 ZIP 一并包含六个阈值的五项指标、逐条预测、覆盖账本及来源记录。空样本或不足以定义的指标留空并记录原因，不补预测。

`lower_alignment_check.json` 记录新证书与官方比对的小型正确性校验；`final_validation.json` 记录六阈值指标、变化值、见证、旧结果一致性和 ZIP 的独立复核。`runtime/`、`label_shards/` 仅供本地续算，不进入结果包或代码提交。

## 互斥区间统计

2026-12-15 将原 ≤45% 范围按 `<25%`、`[25%,30%)`、`[30%,35%)`、`[35%,40%)`、`[40%,45%]` 分成五组。边界值归入以该值为下限的一组。旧计算中 151 条去重序列只确定了最大一致性 ≤30%，补查等号时保留组成上界等于 30% 或线性打分等于 0 的候选，并按原首路径计算实际匹配数。

```bash
/home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python -B scripts/lp_similarity_thresholds/resolve_interval_boundary.py
/home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python -B scripts/lp_similarity_thresholds/build_interval_results.py
```

两步均用 CPU。脚本读取已校验的六阈值标签和逐条预测，输出至 `results/lp_pdbbind_disjoint_intervals_20261215/`。主表按七模型共同样本逐组重算，补充表按各模型可用预测重算。原始 PDB、Full 和共同样本分别合计 1,783、1,737 和 1,485 条。各组互斥，并集与原 ≤45% 集合相同。

## 追加 45%–50% 区间

```bash
/home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python -B scripts/lp_similarity_thresholds/resolve_upper_50.py
/home/user/wangzhiwen/miniconda3/envs/gernabind/bin/python -B scripts/lp_similarity_thresholds/build_intervals_to_50.py
```

两步继续复用已有模型预测和 Full 的 11,037 条实际训练记录。旧标签的 45% 以上样本中，已有严格高于 50% 的比对见证者直接排除，其余 195 条记录对应 155 条去重序列。程序检查所有可能改善原见证的训练序列。仅在实际比对一致性严格超过 50% 后才可提前停止，原值恰好为 50% 仍需检查其余候选。保留在新组内的样本记录精确最大值，最终见证用 Bio.Align 的首条最优路径复核。

新报告和轻量结果包在 `results/lp_pdbbind_disjoint_intervals_to_50_20261215/`。原始测试集没有恰好 45% 的样本，末两组记为 `[40%,45%)`、`[45%,50%]`。合并时逐项核对前五组的 PDB 集合和五项指标。

官方来源：[相似度定义](https://github.com/THGLab/LP-PDBBind/blob/543d8acdc203f2d22dab0f6acc385686bc417804/dataset_creation/calc_similarities.ipynb)、[划分参数](https://github.com/THGLab/LP-PDBBind/blob/543d8acdc203f2d22dab0f6acc385686bc417804/dataset_creation/create_splitting.ipynb)、[全局比对与跨类别修复](https://github.com/THGLab/LP-PDBBind/blob/543d8acdc203f2d22dab0f6acc385686bc417804/dataset_creation/filter_cross_category_leakage.py)。
