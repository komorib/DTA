# Stage 1B 因果通路与指定案例完整交付

任务依据：`stage_1b_case_study_plan.md`。冻结 checkpoint SHA256 为 `f5ecc499732ad62503b73b64d1488b1aa19032c052208d33ee6db4c2dee437ad`，所有观测只使用最终亲和力预测。

## 运行与完成入口

按既有分工，由用户执行 GPU 7 命令：

```bash
bash scripts/case_study/run_stage1b_gpu7.sh
```

命令依次执行完整模型强制自检、5 组指定通路干预、7 个指定复合物的两种逐残基屏蔽、全测试集实际训练相似度分层、五板块报告和最终统一打包。自检未通过即停止；已完成的逐批次/逐残基结果可验证后续跑。

完成状态以 `stage1b_status.json` 为准；报告为 `FEEDBACK_FOR_WRITING_V2.md`。只有任务数据与报告全部完成后才允许生成完整包。

## 完整包

最终只生成一个包：`transfer/LP_PDBBind_case_study_STAGE1B_ALL_COMPLETED_20261208.zip`。它包含此前完整 Stage 1 成果和本次全部 Stage 1B 成果，合并到同一个目录；根目录直接提供 `FEEDBACK_FOR_WRITING_V2.md`、通路预测表、通路指标表和残基屏蔽汇总。

完整 Stage 1 的已封存文件保持原样。新实验状态、报告、全量逐样本预测、24 行全量/分层指标、7 个复合物的逐残基表、原始作者编号映射、配体核查、Case A 远端窗口、两组 Case B 差异残基、全部代码、原始结构输入和校验记录都在包内。根目录 `STAGE1B_PACKAGE_MANIFEST.json` 和 `STAGE1B_TRANSFER_CHECK.json` 是本次完整清单及完整性验证入口。

## 计算定义

- 保持原 native-test 批次及 GPU BF16 精度；共同测试集为 4,291 个样本；反标准化参数从 checkpoint 读取全精度值。
- memory 干预只修改 `fullchain_attention.key_padding_mask` 的指定蛋白位置或最后的分子 token。
- `zero_B_cross` 删除 `evolutionary_summary_bias` 生成的门控跨界面项及 `interface_pair_bias`；`zero_all_3d_bias` 额外删除 `distance_bias`，保留其余偏置和上游 MPN 特征。它不是删除全部上游几何信息。
- `transformer_token_occlusion` 只改四层 block 的 complex mask；`mpn_plus_transformer_occlusion` 改输入 `pocket_mask`，同步作用于 MPN、Transformer 和局部池化掩码。两者都保留 full-chain memory，详细张量范围见 JSON 和正式报告。
- OOD 相似度只使用实际 11,037 个训练样本。序列使用 SIMD Smith–Waterman、BLOSUM62、gap 11/1、最优局部比对中的精确字符匹配数除查询长度；同分处理规则记录在 provenance 中。配体使用 Morgan radius=2、2048-bit Tanimoto，全量覆盖修复后的训练分子。
- 作者编号通过原始 PDB 重原子坐标和原子名称核对；缓存 fullchain_position 为零基，作者编号和插入码分别保存。几何相互作用沿用封存的 Stage 1 标签。

重新执行 GPU 推理仍需原服务器的 checkpoint、LMDB 和运行时代码快照；完整结果包不包含这些大型输入。Stage 1B 未要求执行 Stage 2 定稿图。
