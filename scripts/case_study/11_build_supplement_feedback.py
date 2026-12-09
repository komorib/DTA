"""The three required Stage 1C feedback sections, from completed real results only."""
from supplement_common import *


def table(frame):
    def cell(x):
        if isinstance(x,(float,np.floating)): return '%.7g'%x if np.isfinite(x) else 'unavailable'
        return str(x).replace('|','\\|').replace('\n','<br>')
    return '\n'.join(['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
        ['| '+' | '.join(cell(x) for x in r)+' |' for r in frame.itertuples(index=False,name=None)])+'\n'


def main():
    initialize()
    pathway=read(SUPPLEMENT/'pathway_complete.json');cohort=read(SUPPLEMENT/'cohort_complete.json')
    figures=read(SUPPLEMENT/'preview_manifest.json');sampling=read(SUPPLEMENT/'sampling_audit.json')
    require(pathway['status']==cohort['status']=='passed' and figures['status']=='complete','Stage 1C incomplete')
    require(pathway['prediction_sha256']==sha(SUPPLEMENT/'pathway_predictions_v2.parquet') and pathway['statistics_sha256']==sha(SUPPLEMENT/'pathway_ablation_v2.csv'),'pathway results changed')
    require(cohort['result_sha256']==sha(SUPPLEMENT/'cohort_occlusion_100.csv') and cohort['summary_sha256']==sha(SUPPLEMENT/'cohort_occlusion_summary.json'),'cohort results changed')
    require(len(figures['figures'])==5,'all five figures required')
    figure_rows=[]
    for figure in figures['figures']:
        for kind in ('png','pdf'):require(sha(ROOT/figure[kind])==figure[kind+'_sha256'],'rendered figure changed')
        figure_rows.append(dict(figure=figure['stem'],PNG=figure['png'],PDF=figure['pdf'],DPI=figure['dpi'],vector_PDF=figure['vector_pdf'],render_status='passed'))
    stats=pd.read_csv(SUPPLEMENT/'pathway_ablation_v2.csv')
    require(len(stats)==32,'eight conditions x four subsets required')
    summary=read(SUPPLEMENT/'cohort_occlusion_summary.json')
    rows=[]
    for key,label,random,pkey in [('AUROC','AUROC',.5,'p_AUROC_vs_050'),
        ('top5_hit_fraction','Top-5 hit fraction','per-complex interaction fraction','p_top5_vs_own_random'),
        ('top10_hit_fraction','Top-10 hit fraction','per-complex interaction fraction','p_top10_vs_own_random'),
        ('random_expected_fraction','Own random hit fraction','—',None),('EF_at5','EF@5','1',None)]:
        values=summary[key]
        rows.append(dict(metric=label,N=values['N'],mean=values['mean'],SD=values['sd'],median=values['median'],random_reference=random,
            paired_Wilcoxon_p=summary[pkey] if pkey else '—'))
    report=['# Stage 1C: supplement and candidate visual previews',
        '冻结 Full checkpoint SHA256: `'+CHECKPOINT_SHA256+'`。所有观测为原始亲和力尺度上的最终预测，使用原 native-test 批次和 CUDA BF16；Stage 1 / 1B 封存结果未改动。',
        '## Section 1: 新增两组通路干预与实际张量范围',
        table(stats[stats.condition.isin(NEW_ARMS)]),
        '变化量均为干预减 baseline_intact；负 ΔRMSE / ΔMAE 表示误差改善。完整 8 条件 × 4 子集共 32 行见 `pathway_ablation_v2.csv`；逐样本预测见 `pathway_predictions_v2.parquet`。',
        table(pd.DataFrame([dict(condition=k,actual_tensor_scope=v) for k,v in NEW_SCOPE.items()])),
        'MPN 干预后仍保留直接距离特征、几何排序、Transformer 偏置和下游仿射常数，因此不能解释为删除所有三维信息。全记忆干预采用安全零 key 并强制 attention context 为零，未对空 softmax 求值。',
        '七个预定案例在两组新条件下的最终预测：',table(pd.read_csv(SUPPLEMENT/'case_new_pathway_predictions.csv')),
        '## Section 2: N=100 分层群体口袋残基因果屏蔽',
        '固定种子 20261001；先在共同测试集的 y_true 上确定十个分位层，再排除无交互/全交互残基的样本，每层无放回抽取 10 个。有效数 = 100；逐残基干预数 = %d；总体退化样本排除数 = %d。'%(cohort['residue_interventions'],sampling['excluded']),
        table(pd.DataFrame(rows)),
        'SD 为样本标准差（ddof=1），每个复合物等权。AUROC 对 0.50 的单样本符号秩检验等价于对 AUROC−0.50 的配对差检验；Top-k 对各复合物自身随机期望作双侧配对 Wilcoxon。EF@5 为逐复合物富集比的平均值，未以两组均值的比值代替。未做多重比较校正。',
        'Top-k 按绝对最终预测效应降序、口袋索引升序破同分；边界同分列保留在 `cohort_occlusion_100.csv`。几何标签沿用已封存的重原子规则，是几何相互作用候选。',
        '## Section 3: 全部五张候选预览图与 PyMOL 脚本',table(pd.DataFrame(figure_rows)),
        '全部五张图的 PNG / PDF 已成功渲染并校验。PNG 均为 300 DPI；PDF 的曲线、文字、柱图和 RDKit 分子图均保留矢量内容。',
        'PyMOL 脚本：`previews/pymol_4gkh.pml`、`previews/pymol_3zm6.pml`。脚本内嵌原始蛋白与配体结构，可直接在本地运行；Top-6 选择使用原始 PDB 作者链、编号和插入码。这里只生成脚本，未声称执行 PyMOL 渲染。',
        '多模型亲和力差值按实际数值展示，未强制所有基线呈现压缩/反转；完整绘图数值：',table(pd.read_csv(SUPPLEMENT/'preview_model_gaps.csv'))]
    feedback=SUPPLEMENT/'FEEDBACK_FOR_WRITING_V3.md'
    feedback.write_text('\n\n'.join(report).rstrip()+'\n',encoding='utf-8')
    verify_inputs()
    write(SUPPLEMENT/'stage1c_status.json',dict(status='complete',common_test=4291,new_conditions=list(NEW_ARMS),
        cohort_N=100,cohort_residue_interventions=cohort['residue_interventions'],preview_figures=5,PNG_DPI=300,vector_PDF=True,
        pymol_scripts=2,feedback_sha256=sha(feedback),sealed_inputs_unchanged=True,checkpoint_sha256=CHECKPOINT_SHA256))
    print('Stage 1C complete: '+str(feedback),flush=True)


if __name__=='__main__':main()
