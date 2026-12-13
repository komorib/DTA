# LP-PDBBind Full 模型：30/35/40/45% 蛋白相似度补充分层

固定 Full 模型在蛋白序列相似度 ≤30% 子集中有 840 条可评估预测，CI 0.704510、RMSE 1.552373。以下四组均从同一冻结 checkpoint 的既有 test 预测复算，没有重新训练或推理。

| 相似度上限 | 原始 test N | 可评估 N | 无预测 N | CI | RMSE | MAE | Pearson | Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ≤30% | 871 | 840 | 31 | 0.704510 | 1.552373 | 1.241102 | 0.585263 | 0.577257 |
| ≤35% | 1289 | 1252 | 37 | 0.694925 | 1.461011 | 1.160959 | 0.566791 | 0.555519 |
| ≤40% | 1650 | 1607 | 43 | 0.701035 | 1.457396 | 1.145222 | 0.577241 | 0.570278 |
| ≤45% | 1783 | 1737 | 46 | 0.700078 | 1.456050 | 1.144234 | 0.574997 | 0.568630 |

四组是累积子集。每个原始 test 样本相对实际训练集 11,037 条记录取蛋白相似度最大值，分别判断其是否 ≤30%、≤35%、≤40%、≤45%；配体沿用历史 LP 原划分规则，本次不增加配体相似度阈值，亦不重新划分 train/validation/test。

比对沿用官方 Needleman–Wunsch 全局算法：BLOSUM62、gap open −10、gap extend −0.5；identity=相同字符数/对齐后长度（包含 gap）。序列来自固定原始 CSV 的 seq 列，去除冒号链分隔符。固定方向为 test → actual train，使用官方首条最优比对路径，阈值以整数交叉乘法判断，包含等于边界。

阈值证书不是近似筛选：数学上界已证明 ≤30% 或官方比对见证已证明 >45% 时可以提前结束；其余样本继续完成足以确定四个标签的计算。identity_lower_bound/identity_upper_bound 明确保留区间，只有完成精确最大值计算的样本填写 max_identity_exact（本次 1650/4860 条）。不把证书区间的端点冒充连续最大 identity。

采用历史固定 train 的 11,037 条模型训练样本与原始 test 4,860 条，没有采用 2026-12-13 官方新版清空部分 train/val 归属的修改，也没有重训 checkpoint。

原始 test 共 4860 条，既有 Full 预测覆盖 4751 条（97.76%），缺少 109 条：75 条在历史导入 split index 中已未保留，现有记录不能确定其最初逐项剔除原因；34 条在 index 中但缺少 LMDB，对应已有 split_summary.json 缺失账本。无预测样本仍参与相似度标签与原始分层计数，指标只在有既有预测的样本上计算。

CI 忽略真值差 ≤1e-8 的样本对；预测差 ≤1e-8 的可比较样本对只计 0.5 分，其余按同序计分。Spearman 使用 scipy.stats.spearmanr 的平均并列秩，与此前 case-study 分析口径一致；原 Full summary 中 Spearman 使用 legacy stable-rank，因此不将该字段视为本表 Spearman 的精确校验值。RMSE、MAE、Pearson 已与固定 Full summary 复核。不可计算指标写空值，原因记录于 status.json。

四组指标均可计算。

固定输入 SHA-256：

- `source_csv`: `121ca090fede90ec87b214ddae939f2c37803b2ab7b36be6933819b29216f93a`
- `train_manifest`: `def47b0307750099bcd8accc17ac5c6960d4d92ffc789daac2cadb10faf55213`
- `test_manifest`: `f8741d40837568c552ca0bd3725e0b079ba855d56d2a663c0bb95c4bc09c95b8`
- `checkpoint`: `f5ecc499732ad62503b73b64d1488b1aa19032c052208d33ee6db4c2dee437ad`
- `predictions`: `66136961dca14d5a16b85d0096abd12861206bdfdf2c8e83b7aee98d5cc5ea46`

官方源码：

- [相似度算法](https://github.com/THGLab/LP-PDBBind/blob/master/dataset_creation/calc_similarities.ipynb)
- [原始划分与阈值](https://github.com/THGLab/LP-PDBBind/blob/master/dataset_creation/create_splitting.ipynb)
- [跨类别蛋白泄露修复](https://github.com/THGLab/LP-PDBBind/blob/master/dataset_creation/filter_cross_category_leakage.py)

results-only ZIP 仅包含本次四阈值标签、Full 预测连接表、指标、说明与来源记录；MANIFEST.json 列出包内文件 SHA-256，ZIP 的 SHA-256 与 receipt 位于 transfer/。
