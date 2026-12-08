"""Build the five required Stage 1B report sections from completed frozen inference."""
from causal_common import *


def markdown(frame, columns=None):
    if columns is not None:
        frame = frame.loc[:, columns]
    if not len(frame):
        return 'No rows.\n'
    def cell(value):
        if value is None or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
            return 'unavailable'
        if isinstance(value, (float, np.floating)):
            return '%.7g' % value
        return str(value).replace('|', '\\|').replace('\n', '<br>')
    lines = ['| ' + ' | '.join(map(str, frame.columns)) + ' |', '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
    lines += ['| ' + ' | '.join(cell(x) for x in row) + ' |' for row in frame.itertuples(index=False, name=None)]
    return '\n'.join(lines) + '\n'


def residue_correspondence(a, b):
    from Bio import Align
    from Bio.Align import substitution_matrices
    if a == b:
        return dict(enumerate(range(len(a)))), 'identical full-chain sequence; direct zero-based positions'
    aligner = Align.PairwiseAligner()
    aligner.mode = 'global'
    aligner.substitution_matrix = substitution_matrices.load('BLOSUM62')
    aligner.open_gap_score, aligner.extend_gap_score = -11., -1.
    first = next(iter(aligner.align(a, b)))
    positions = {}
    for (start_a, end_a), (start_b, end_b) in zip(*first.aligned):
        for i, j in zip(range(start_a, end_a), range(start_b, end_b)):
            if a[i] == b[j]:
                positions[i] = j
    return positions, 'global BLOSUM62 alignment, open 11 / extend 1; identical aligned residues only; A/B positions reported separately'


def case_b_differences(occlusions):
    rows, coverage = [], []
    for pa, pb in CASE_B:
        with np.load(STAGE1 / 'detailed_npz' / (pa + '.npz'), allow_pickle=False) as a:
            sequence_a = str(a['fullchain_sequence'])
        with np.load(STAGE1 / 'detailed_npz' / (pb + '.npz'), allow_pickle=False) as b:
            sequence_b = str(b['fullchain_sequence'])
        correspondence, method = residue_correspondence(sequence_a, sequence_b)
        for occlusion in OCCLUSIONS:
            a = occlusions[pa][occlusions[pa].method.eq(occlusion)].set_index('fullchain_position')
            b = occlusions[pb][occlusions[pb].method.eq(occlusion)].set_index('fullchain_position')
            matched = [(i, correspondence[i]) for i in a.index if i in correspondence and correspondence[i] in b.index]
            coverage.append(dict(pdb_A=pa, pdb_B=pb, method=occlusion, alignment_method=method,
                pocket_residues_A=len(a), pocket_residues_B=len(b), jointly_occluded_aligned_residues=len(matched),
                A_unmatched=len(a)-len(matched), B_unmatched=len(b)-len(matched)))
            for i, j in matched:
                left, right = a.loc[i], b.loc[j]
                types_a = set(filter(None, str(left.interaction_types).split(';')))
                types_b = set(filter(None, str(right.interaction_types).split(';')))
                difference = float(left.delta_y - right.delta_y)
                rows.append(dict(pdb_A=pa, pdb_B=pb, method=occlusion,
                    fullchain_position_A=int(i), fullchain_position_B=int(j), residue_name=left.residue_name,
                    chain_A=left.chain_id, chain_B=right.chain_id,
                    pdb_author_chain_A=left.pdb_author_chain, pdb_author_chain_B=right.pdb_author_chain,
                    pdb_author_resseq_A=str(left.pdb_author_resseq), pdb_author_resseq_B=str(right.pdb_author_resseq),
                    pdb_author_icode_A=str(left.pdb_author_icode), pdb_author_icode_B=str(right.pdb_author_icode),
                    delta_y_A=float(left.delta_y), delta_y_B=float(right.delta_y), difference=difference,
                    abs_difference=abs(difference), min_ligand_distance_A=float(left.min_ligand_distance_A),
                    min_ligand_distance_B=float(right.min_ligand_distance_A),
                    A_only_interaction_types=';'.join(sorted(types_a-types_b)),
                    interaction_types_A=';'.join(sorted(types_a)), interaction_types_B=';'.join(sorted(types_b)),
                    interaction_details_A=left.interaction_details, interaction_details_B=right.interaction_details))
    frame = pd.DataFrame(rows)
    frame = frame.sort_values(['pdb_A', 'pdb_B', 'method', 'abs_difference', 'fullchain_position_A'], ascending=[True, True, True, False, True])
    frame.to_csv(CAUSAL / 'case_b_residue_differences.csv', index=False)
    frame.groupby(['pdb_A', 'pdb_B', 'method'], sort=False).head(10).to_csv(CAUSAL / 'case_b_top10_differential_residues.csv', index=False)
    pd.DataFrame(coverage).to_csv(CAUSAL / 'case_b_residue_alignment_coverage.csv', index=False)
    return frame, pd.DataFrame(coverage)


def main():
    require_inference()
    verify_seal()
    pathway_done = read(CAUSAL / 'pathway_complete.json')
    occlusion_done = read(CAUSAL / 'occlusion_complete.json')
    provenance = read(CAUSAL / 'actual_train_similarity_provenance.json')
    require(pathway_done['status'] == occlusion_done['status'] == provenance['status'] == 'passed', 'Stage 1B inference/preparation incomplete')
    require(pathway_done['predictions_sha256'] == sha(CAUSAL / 'causal_pathway_preds.parquet'), 'pathway file changed')
    require(provenance['output_sha256'] == sha(CAUSAL / 'actual_train_similarities.parquet'), 'similarities changed')
    for pid in CASES:
        require(occlusion_done['output_sha256'][pid] == sha(CAUSAL / ('occlusion_' + pid + '.csv')), 'occlusion file changed: ' + pid)
    pathway = pd.read_parquet(CAUSAL / 'causal_pathway_preds.parquet')
    similarity = pd.read_parquet(CAUSAL / 'actual_train_similarities.parquet')
    frame = pathway.merge(similarity, on='pdb_id', how='left', validate='one_to_one')
    require(len(frame) == 4291 and frame[['train_max_seq_id', 'train_max_tanimoto']].notna().all().all(), 'actual-train stratification incomplete')
    sanity(metrics(frame.y_true.to_numpy(), frame.baseline_intact.to_numpy()))
    statistics = table_statistics(frame)
    statistics.to_csv(CAUSAL / 'causal_pathway_metrics.csv', index=False)
    write(CAUSAL / 'causal_pathway_stats.json', dict(reference=provenance,
        delta_convention='perturbed minus baseline for every metric and absolute error; final-prediction shift is absolute.',
        records=json.loads(statistics.to_json(orient='records', double_precision=15)),
        wilcoxon='Two-sided paired absolute-error changes; zeros dropped with zero_method=wilcox. All-zero changes yield p=1. Unadjusted across the prescribed comparisons. Numeric p=0 denotes floating-point underflow.',
        pathway_scope=PATHWAY_SCOPE))
    indexed = frame.set_index('pdb_id')
    case_predictions, gaps = [], []
    for pid in CASES:
        record = indexed.loc[pid]
        for arm in ARMS:
            value, base, truth = float(record[arm]), float(record.baseline_intact), float(record.y_true)
            case_predictions.append(dict(pdb_id=pid, condition=arm, y_true=truth, y_pred=value,
                absolute_error=abs(value-truth), absolute_error_change=abs(value-truth)-abs(base-truth),
                prediction_change_vs_intact=value-base))
    for pa, pb in CASE_B:
        a, b = indexed.loc[pa], indexed.loc[pb]
        truth = float(a.y_true-b.y_true)
        baseline_gap = float(a.baseline_intact-b.baseline_intact)
        for arm in ARMS:
            gap = float(a[arm]-b[arm])
            gaps.append(dict(pdb_A=pa, pdb_B=pb, condition=arm, y_true_A=float(a.y_true), y_true_B=float(b.y_true),
                gap_true=truth, y_pred_A=float(a[arm]), y_pred_B=float(b[arm]), gap_pred=gap,
                gap_change_vs_intact=gap-baseline_gap, absolute_gap_error=abs(gap-truth),
                absolute_gap_error_change=abs(gap-truth)-abs(baseline_gap-truth), correct_order=gap>0))
    case_predictions, gaps = pd.DataFrame(case_predictions), pd.DataFrame(gaps)
    case_predictions.to_csv(CAUSAL / 'case_pathway_predictions.csv', index=False)
    gaps.to_csv(CAUSAL / 'case_b_pathway_gaps.csv', index=False)
    occlusions = {pid: pd.read_csv(CAUSAL / ('occlusion_' + pid + '.csv'), keep_default_na=False) for pid in CASES}
    differential, alignment_coverage = case_b_differences(occlusions)
    summary = pd.read_csv(CAUSAL / 'occlusion_summary.csv')
    fractions = pd.read_csv(CAUSAL / 'case_a_cross_modal_fractions.csv')
    windows = pd.read_csv(CAUSAL / 'case_a_distal_windows.csv', keep_default_na=False)
    audit = read(CAUSAL / 'case_input_audit.json')
    displayed = {}
    report = ['# Stage 1B: causal pathway perturbation and case deep dive',
              '\nAll predictions below are the frozen model final output on the original affinity scale. '
              'Normalization: mean=%r, std=%r. Checkpoint SHA256: `%s`.' %
              (pathway_done['label_mean'], pathway_done['label_std'], CHECKPOINT_SHA256),
              '\n## Section 1: 全测试集（N=4,291）因果通路反事实干预总表',
              '\n变化量均为干预减完整模型；MAE/RMSE 增大表示退化。偏移比例阈值严格为 >0.25。',
              markdown(statistics[statistics.subset.eq('all_common_test')]),
              '\n### 实际 11,037 个训练样本的相似度分层',
              markdown(statistics[~statistics.subset.eq('all_common_test')]),
              '\n序列方法：' + provenance['signature']['engine'] + '。配体方法：' + provenance['ligand_method'],
              '\n序列采用 LP_PDBBind.csv 中实际训练 ID 对应的完整序列记录及共同测试集对应记录；缓存中有坐标的全链残基数另见 Section 4。',
              '\n未将旧表中的 official 参考范围冒充实际训练参考；SIMD 最优比对的同分选择规则与 Stage 1 候选专用 BioPython first-optimal 记录分开保存。',
              '\nWilcoxon 为逐样本绝对误差变化的双侧配对检验，未做多重比较校正；全零变化 p=1，数值 p=0 表示浮点下溢。',
              '\n### 实际干预张量位置',
              markdown(pd.DataFrame([dict(condition=k, tensor_scope=v) for k,v in PATHWAY_SCOPE.items()])),
              '\n## Section 2: 三个 Case A 候选深度对比',
              '\n残基 delta_y = 完整模型最终预测减屏蔽后最终预测，正值表示该残基推动更高亲和力预测。残基距离单位统一为 Å，缓存全链位置为零基；原始作者链、编号和插入码另列。']
    residue_columns = ['residue_name', 'chain_id', 'fullchain_position', 'pdb_author_chain', 'pdb_author_resseq', 'pdb_author_icode',
                       'delta_y', 'abs_delta_y', 'min_ligand_distance_A', 'interaction_types', 'interaction_details']
    for pid in CASE_A:
        record = indexed.loc[pid]
        report += ['\n### ' + pid,
                   '\nActual-train sequence identity=%.7g; ligand Tanimoto=%.7g.' % (record.train_max_seq_id, record.train_max_tanimoto),
                   markdown(case_predictions[case_predictions.pdb_id.eq(pid)]),
                   '\n跨模态 value-weighted 检索占比：', markdown(fractions[fractions.pdb_id.eq(pid)]),
                   '\nP/L 远端 Top-5 连续窗口；固定宽度 8、完整落在口袋外、同链、按质量和排序并排除重叠：',
                   markdown(windows[windows.pdb_id.eq(pid)]),
                   '\n两种残基屏蔽口径的因果–接触一致性：', markdown(summary[summary.pdb_id.eq(pid)])]
        choices = summary[summary.pdb_id.eq(pid)].copy()
        choices['tie_priority'] = choices.method.map({OCCLUSIONS[0]: 0, OCCLUSIONS[1]: 1})
        choice = choices.sort_values(['AUROC', 'top10_hit_fraction', 'top5_hit_fraction', 'tie_priority'],
                                    ascending=[False, False, False, True], na_position='last').iloc[0].method
        displayed[pid] = choice
        top = occlusions[pid][occlusions[pid].method.eq(choice)].sort_values(['abs_delta_y', 'pocket_index'], ascending=[False, True]).head(10)
        report += ['\n展开口径：`%s`。预定展示规则为较高 AUROC，依次以 Top-10、Top-5 命中率破同分，最终优先 transformer_token_occlusion；两种口径的完整逐残基值均已保存。' % choice,
                   markdown(top, residue_columns)]
    write(CAUSAL / 'case_a_display_methods.json', dict(rule='AUROC, Top-10 fraction, Top-5 fraction; final tie transformer_token_occlusion', values=displayed))
    report += ['\n## Section 3: 两组 Case B 候选深度对比',
               '\n残基差值按相同或全局比对后同一氨基酸的位置对齐，仅对 A、B 都实际完成屏蔽的位置计算。未在另一口袋中的残基不填零；覆盖情况单列。A-only 类型表示同一对齐残基上 A 有、B 无的几何类型，不直接比较两配体原子编号。']
    diff_columns = ['method', 'residue_name', 'chain_A', 'fullchain_position_A', 'fullchain_position_B',
                    'pdb_author_chain_A', 'pdb_author_resseq_A', 'pdb_author_icode_A',
                    'pdb_author_chain_B', 'pdb_author_resseq_B', 'pdb_author_icode_B', 'delta_y_A', 'delta_y_B', 'difference',
                    'min_ligand_distance_A', 'min_ligand_distance_B', 'A_only_interaction_types']
    for pa, pb in CASE_B:
        report += ['\n### %s vs %s' % (pa, pb), markdown(gaps[gaps.pdb_A.eq(pa) & gaps.pdb_B.eq(pb)]),
                   '\n残基对齐与有效差值覆盖：', markdown(alignment_coverage[alignment_coverage.pdb_A.eq(pa)]),
                   '\n两种屏蔽口径分别展开按绝对贡献差排序的 Top-10：']
        for method in OCCLUSIONS:
            top = differential[differential.pdb_A.eq(pa) & differential.pdb_B.eq(pb) & differential.method.eq(method)].head(10)
            report += [markdown(top, diff_columns)]
    report += ['\n## Section 4: 原始 PDB 作者编号与配体一致性核查',
               '\n缓存 fullchain_position 为拼接全链的零基位置；原始作者编号另列，插入码单独保存。',
               '\n映射方法：' + audit['author_mapping_method'], markdown(pd.DataFrame(audit['structures'])),
               '\n三个 Case A 实际输入模型的配体：',
               markdown(pd.DataFrame([r for r in audit['ligands'] if r['pdb_id'] in CASE_A])),
               '\n4gkh 的缓存分子图已与指定 1-NA-PP1 SMILES 比对，必须一致才允许继续；缓存分子图、原始 SDF 的比对结果及重原子数如上。',
               '\n## Section 5: 异常与诚实风险汇报']
    improved = statistics[statistics.condition.ne('baseline_intact') & (statistics.delta_MAE.lt(0) | statistics.delta_RMSE.lt(0))]
    report += ['\n误差反而下降的通路/分层：', markdown(improved, ['subset', 'condition', 'N', 'delta_MAE', 'delta_RMSE', 'delta_CI', 'p_wilcoxon_two_sided'])]
    weakened = gaps[gaps.condition.ne('baseline_intact') & (gaps.absolute_gap_error_change.gt(0) | ~gaps.correct_order)]
    report += ['\nCase B 差值误差增加或强弱排序不正确的条件：', markdown(weakened)]
    method_differences = []
    from scipy.stats import spearmanr
    for pid, values in occlusions.items():
        pivot = values.pivot(index='pocket_index', columns='method', values='delta_y')
        difference = np.abs(pivot[OCCLUSIONS[0]]-pivot[OCCLUSIONS[1]])
        correlation = float(spearmanr(pivot[OCCLUSIONS[0]].abs(), pivot[OCCLUSIONS[1]].abs())[0])
        method_differences.append(dict(pdb_id=pid, mean_abs_difference_between_methods=float(difference.mean()),
            max_abs_difference_between_methods=float(difference.max()), abs_contribution_rank_spearman=correlation if np.isfinite(correlation) else None))
    pd.DataFrame(method_differences).to_csv(CAUSAL / 'occlusion_method_comparison.csv', index=False)
    report += ['\n两种屏蔽口径差异：', markdown(pd.DataFrame(method_differences)),
               '\n全部单复合物因果–接触一致性（含随机基线和 Top-k 边界同分标记）：', markdown(summary),
               '\n两种口径的确切作用位置：', markdown(pd.DataFrame([dict(method=k, tensor_scope=v) for k,v in OCCLUSION_SCOPE.items()])),
               '\n几何类型来自 Stage 1 已封存的重原子规则标注；它们是几何候选。逐原子距离字段为残基全部重原子的最小距离，不是指定供体/受体原子的专用距离。金属配位仍不在现有标注中。',
               '\n所有推理使用原始 native-test 批次及 BF16 精度，逐残基 Top-k 采用绝对最终预测变化降序、口袋索引升序破同分；同分边界已标记。变动为零或低 AUROC 时不视为正机制证据。',
               '\nzero_all_3d_bias 只移除指定 Transformer 偏置；上游 MPN 的几何信息保留，因此不能将它解释为删除模型所有三维信息。局部屏蔽保留同一残基在全链 memory 中的可检索表示。',
               '\n这是冻结模型内部的推理期通路/表示干预；不同通路和残基的效应不按加和解释。Stage 1 文件、checkpoint 和人工指定的候选集合均未改变。']
    feedback = CAUSAL / 'FEEDBACK_FOR_WRITING_V2.md'
    feedback.write_text('\n\n'.join(report) + '\n', encoding='utf-8')
    verify_seal()
    write(CAUSAL / 'stage1b_status.json', dict(status='complete', full_common_test=4291, conditions=list(ARMS),
        cases=list(CASES), occlusion_methods=list(OCCLUSIONS), actual_train_reference=11037,
        feedback_sha256=sha(feedback), checkpoint_sha256=CHECKPOINT_SHA256,
        stage1_seal_unchanged=True, pathway_predictions_sha256=sha(CAUSAL / 'causal_pathway_preds.parquet'),
        report_sections=5, stage2='No Stage 2 figure generation was requested by this Stage 1B plan.'))
    print('Stage 1B complete: ' + str(feedback), flush=True)


if __name__ == '__main__':
    main()
