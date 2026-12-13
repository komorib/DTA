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

官方来源：[相似度定义](https://github.com/THGLab/LP-PDBBind/blob/543d8acdc203f2d22dab0f6acc385686bc417804/dataset_creation/calc_similarities.ipynb)、[划分参数](https://github.com/THGLab/LP-PDBBind/blob/543d8acdc203f2d22dab0f6acc385686bc417804/dataset_creation/create_splitting.ipynb)、[全局比对与跨类别修复](https://github.com/THGLab/LP-PDBBind/blob/543d8acdc203f2d22dab0f6acc385686bc417804/dataset_creation/filter_cross_category_leakage.py)。
