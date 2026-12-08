"""Build the six-section manuscript feedback from verified fresh outputs."""
from common import *


def display(value):
    if value is None:
        return 'NA'
    if isinstance(value,(float,np.floating)):
        return 'NA' if not np.isfinite(value) else '%.6g' % value
    if isinstance(value,(dict,list)):
        return json.dumps(value,ensure_ascii=False)
    return str(value).replace('|','/').replace('\n',' ')


def md(frame):
    if not len(frame):
        return 'No eligible rows.\n'
    cols = list(frame.columns)
    return '\n'.join(['| '+' | '.join(map(str,cols))+' |','| '+' | '.join(['---']*len(cols))+' |']+
                     ['| '+' | '.join(display(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])+'\n'


def load_csv(name):
    try:
        return pd.read_csv(OUT/name)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def completion_blockers(selection, ca, cb):
    blockers = []
    if not len(ca):
        d = selection.get('case_a_attrition',{}).get('tier'+str(selection['tier_a']),{})
        blockers.append('Case A: no eligible complexes. Tier %d prediction filters retain %s; '
                        '%s have valid AUROC; maximum Full pair AUROC=%s, required >=0.75. '
                        'Case A profile/PyMOL preview cannot be produced under the specified criteria.' %
                        (selection['tier_a'],d.get('prediction_eligible','NA'),d.get('valid_auroc_count','NA'),
                         display(d.get('max_pair_auroc_full'))))
    if not len(cb):
        blockers.append('Case B: no eligible pairs; Case B preview unavailable.')
    if selection['cold_ligand_fallback_required']:
        blockers.append('Cold-ligand fallback: '+selection['cold_ligand_fallback_status'])
    if selection['errors']:
        blockers.append('Candidate processing errors: '+json.dumps(selection['errors'],ensure_ascii=False))
    return blockers


def main():
    inference = require_inference()
    stats,selection,audit = [read(OUT/p) for p in ('mechanistic_stats.json','case_selection.json','environment_audit.json')]
    ca,cb = load_csv('case_a_candidates.csv'),load_csv('case_b_candidates.csv')
    blockers = completion_blockers(selection, ca, cb)
    complete = not blockers
    text = ['# Section 3.4 experiment feedback',
            'Stage 1 status: '+('complete; final case IDs await human selection.' if complete else 'incomplete; outstanding items are listed in Section F.'),
            'Fresh inference passed. Interaction annotations: %d / %d requested. Case A: %d saved; Case B: %d saved. '
            'An empty Case A is a selection result, not an inference crash. Thresholds have not been changed.' %
            (stats['N_evaluated'],stats['N_requested'],len(ca),len(cb)),
            '## Section A: 环境与校验摘要',
            md(pd.DataFrame([{'model':n,'checkpoint':v['checkpoint'],'sha256':v['sha256'],
                             'four_geometry_layers':v['has_four_geometry_layers']} for n,v in audit['models'].items()])),
            'Fresh inference reproduces the manuscript Full metrics within 1e-4. The checkpoint normalization constants are used at full precision.',
            md(pd.DataFrame([dict(model=n,**values) for n,values in inference['metrics'].items()])),
            'Manuscript reference: CI=0.6899, RMSE=1.4398, MAE=1.1371, Pearson=0.5695, Spearman=0.5412.',
            'Annotations: RDKit geometric rules on model-input heavy atoms. N_evaluated=%d / N_requested=%d.' % (stats['N_evaluated'],stats['N_requested']),
            md(pd.DataFrame([{'type':k,'rule':v} for k,v in stats['annotation_rules'].items()])),
            '## Section B: 测试集级跨模态全局检索结果（Full, N=4,291）']
    for kind in ('raw','value_weighted'):
        rows=[]
        for q in ('G','P','L'):
            record=stats['cross_modal'][kind+'/'+q]
            row={'Query':q}
            for region in ('in_pocket','distal_non_pocket','t_mol'):
                value=record[region]
                row[region]='%.6f ± %.6f (median %.6f)' % (value['mean'],value['sd'],value['median'])
            row['mean_pocket_length_ratio']=record['pocket_length_ratio']['mean']
            row['density_ratio_mean']=record['density_ratio'].get('mean')
            row['density_ratio_median']=record['density_ratio'].get('median')
            row['protein_side_distal_fraction']=record['protein_side_distal_fraction'].get('mean')
            rows.append(row)
        text += ['### '+kind,md(pd.DataFrame(rows))]
    text += ['## Section C: 界面注意力识别非共价相互作用的富集结果',
             'Labels describe geometric interaction candidates. Pair-level uses minimum residue-heavy-atom distance ≤6 Å. Degenerate binary-label complexes are excluded separately at each granularity. EF uses fractional credit for ties at the top-k boundary.']
    for gran in ('pair','residue'):
        rows=[]
        for key,values in stats['interaction'].items():
            if key.startswith(gran+'/'):
                rows.append({'scorer':key.split('/')[1],'N':values['AUROC']['n'],
                     'Mean AUROC':values['AUROC']['mean'],'Mean AUPRC':values['AUPRC']['mean'],
                     'Mean EF@'+('10' if gran=='pair' else '5'):values['EF']['mean']})
        text += ['### '+gran,md(pd.DataFrame(rows))]
    chosen = selection['selected_geometry_scorer']
    matched_3d = chosen.replace('full','3d')
    means = {name:stats['interaction'].get('pair/'+name,{}).get('AUROC',{}).get('mean')
             for name in (chosen,matched_3d,'distance')}
    if all(v is not None for v in means.values()):
        text += ['Pair-level mean AUROC: %s=%.6f; %s=%.6f; distance=%.6f.' %
                 (chosen,means[chosen],matched_3d,means[matched_3d],means['distance'])]
        if means[chosen]<=min(means[matched_3d],means['distance']):
            text += ['Under these geometric interaction labels, the current results do not support more accurate '
                     'interaction identification by Full attention than the matched 3D-only layer or distance baseline. '
                     'The geometric labels themselves include distance thresholds.']
    text += [md(pd.DataFrame(stats['wilcoxon'])),
             'P values are two-sided paired Wilcoxon tests, unadjusted across the prespecified layer/metric comparisons.',
             'Layer used for exploratory case selection: '+selection['selected_geometry_scorer']+'.',
             md(pd.DataFrame(stats['lambda'])),
             '## Section D: Case A 候选清单（Top-10）',
             'Tier %d. Hit counts: %s.' % (selection['tier_a'],json.dumps(selection['hit_counts'])),
             'Training similarities in train_max_seq_id / train_max_tanimoto use the actual 11,037 model-training samples; columns ending in _official use the supplied larger official training reference.',
             md(ca.head(10))]
    diagnostic_rows = []
    for tier, data in selection.get('case_a_attrition',{}).items():
        for stage in data['prediction_filters']:
            diagnostic_rows.append(dict(tier=tier, criterion='abs_err_%s %s %s' %
                (stage['model'],'<=' if stage['absolute_error_comparison']=='le' else '>=',stage['threshold']),
                cumulative_remaining=stage['remaining']))
        diagnostic_rows.append(dict(tier=tier,criterion='Full pair AUROC >=0.75',
                                    cumulative_remaining=data['mechanism_eligible']))
    text += [md(pd.DataFrame(diagnostic_rows))]
    if not len(ca):
        text += [blockers[0]]
    for _,row in ca.head(3).iterrows():
        text += ['### '+row.pdb_id.upper()+' top eight contacts',md(pd.DataFrame(json.loads(row.top8_attended_contacts_with_plip_type)))]
    text += ['## Section E: Case B 候选清单（Top-10 配对）',
             'Tier %d. Source: LP-PDBBind official common test.' % selection['tier_b'],md(cb.head(10))]
    for _,row in cb.head(3).iterrows():
        text += ['### '+row.pdb_A.upper()+' / '+row.pdb_B.upper(),
                 'SMILES A: `'+str(row.smiles_A)+'`', 'SMILES B: `'+str(row.smiles_B)+'`',
                 'A-only interaction types/residue positions: '+str(row.diff_interactions_A_only),
                 'Five greatest residue-attention increases: '+str(row.top_diff_attended_residues_A_minus_B)]
    text += ['## Section F: 异常与风险自查']
    text += ['Stage 1 completion blockers: '+json.dumps(blockers,ensure_ascii=False)]
    metadata = selection.get('ligand_metadata_coverage',{})
    if metadata:
        text += ['### Ligand metadata and similarity-reference coverage',
                 md(pd.DataFrame([dict(split=k,**v) for k,v in metadata.items()])),
                 'Missing/placeholder CSV values are rejected before RDKit parsing and recovered from the original '
                 'model-input LMDB molecule/SMILES. Recovered molecule atomic numbers are checked against cached '
                 'atom features. The resolved table is separate from the sealed predictions. Sources, recovered/unresolved '
                 'counts and source-record hashes are saved in resolved_ligand_metadata.parquet / ligand_metadata_coverage.json. '
                 'Training maximum Tanimoto uses every fingerprint in the actual model-training manifest.']
    anomalies=[]
    for result in stats['wilcoxon']:
        if result['mean_difference'] is not None and result['mean_difference']<0:
            anomalies.append('%s %s vs %s, %s: mean difference %.6g, p=%s' %
                    (result['granularity'],result['full'],result['baseline'],result['metric'],result['mean_difference'],display(result['p_two_sided'])))
    text += [md(pd.DataFrame({'negative_comparisons':anomalies})),
             'Annotation failures: '+json.dumps(stats['annotation_failures'],ensure_ascii=False),
             'Candidate-processing failures: '+json.dumps(selection['errors'],ensure_ascii=False),
             'Cold-ligand fallback: '+selection['cold_ligand_fallback_status']+'.',
             'PLIP and PyMOL are unavailable in the audited environment. Figures are generated with Matplotlib/RDKit; PyMOL scripts are prepared but their rendering is not claimed complete.',
             'Cache-based protein chain sequence positions are not original PDB author residue numbers. Metal-ion coordination and water-mediated contacts cannot be established from the standard-protein cache.',
             'Attention weights are descriptive; raw/value-weighted differences and length-adjusted densities are reported without interpreting them alone as causal evidence.',
             'Stage 2 remains pending human confirmation of final Case A / Case B PDB IDs.']
    (OUT/'FEEDBACK_FOR_WRITING.md').write_text('\n\n'.join(text)+'\n')
    write(OUT/'stage1_status.json',{'status':'complete' if complete else 'incomplete',
          'completion_blockers':blockers,'inference':'passed','interaction_annotations':stats['N_evaluated'],
          'case_a_saved':len(ca),'case_b_saved':len(cb),
          'feedback_sha256':sha(OUT/'FEEDBACK_FOR_WRITING.md'),'stage2':'awaiting human-selected PDB IDs'})
    print('Stage 1 '+('complete' if complete else 'incomplete')+': '+str(OUT/'FEEDBACK_FOR_WRITING.md'))
    for blocker in blockers:
        print(blocker)


if __name__=='__main__':
    main()
