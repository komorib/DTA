"""Five data-faithful 300-DPI/vector previews and self-contained PyMOL scripts."""
import argparse
import io
import re

from supplement_common import *

BLUE, RED, GREY, LIGHT = '#2B5B84', '#B84A49', '#879DAC', '#DDE3E8'
MODELS = [('Ground Truth',None),('Full (Ours)','full'),('1D-only','1d'),('3D-only','3d'),
          ('TANKBind','TANKBind'),('CASTER-DTA','CASTER'),('3DProtDTA','3DProtDTA')]
PREVIEWS = SUPPLEMENT/'previews'


def configure():
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,
        'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})


def save(fig, stem, molecules=()):
    import fitz
    from PIL import Image
    import matplotlib.pyplot as plt
    fig.canvas.draw()
    memory=io.BytesIO();fig.savefig(memory,format='pdf')
    document=fitz.open(stream=memory.getvalue(),filetype='pdf')
    page=document[0]
    for ax,svg in molecules:
        bounds=ax.get_position()
        rect=fitz.Rect(bounds.x0*page.rect.width,(1-bounds.y1)*page.rect.height,
                       bounds.x1*page.rect.width,(1-bounds.y0)*page.rect.height)
        source=fitz.open(stream=svg.encode('utf-8'),filetype='svg')
        vector=fitz.open(stream=source.convert_to_pdf(),filetype='pdf')
        page.show_pdf_page(rect,vector,0,keep_proportion=True)
        vector.close();source.close()
    require(not page.get_images(full=True),'PDF contains rasterized graphics')
    pdf=PREVIEWS/(stem+'.pdf');png=PREVIEWS/(stem+'.png')
    pdf.write_bytes(document.tobytes(garbage=4,deflate=True))
    document.close()
    # Reopen after garbage collection: a saved page's old resource references
    # can otherwise render a blank PNG in this installed MuPDF version.
    rendered=fitz.open(str(pdf))
    require(len(rendered[0].get_text())>100,'PDF text layer is empty')
    rendered[0].get_pixmap(dpi=300).save(str(png))
    rendered.close();plt.close(fig)
    with Image.open(png) as im:
        require(all(abs(x-300)<.1 for x in im.info.get('dpi',(0,0))),'PNG resolution is not 300 DPI')
        require(im.convert('L').getextrema()[0]<100,'PNG has no visible plotted content')
        dimensions=list(im.size)
    with Image.open(png) as im:
        im.verify()
    print('Rendered '+stem,flush=True)
    return dict(stem=stem,png=str(png.relative_to(ROOT)),pdf=str(pdf.relative_to(ROOT)),
        png_sha256=sha(png),pdf_sha256=sha(pdf),png_pixels=dimensions,dpi=300,vector_pdf=True)


def residue_label(row, suffix=''):
    name=str(row['residue_name']).title()
    number=str(row['pdb_author_resseq'+suffix])+str(row.get('pdb_author_icode'+suffix,''))
    return name+number


def pymol(pid, top):
    protein=(CAUSAL/'structure_inputs'/pid/(pid+'_protein.pdb')).read_text(encoding='utf-8')
    ligand=(CAUSAL/'structure_inputs'/pid/(pid+'_ligand.sdf')).read_text(encoding='utf-8')
    lines=['python','from pymol import cmd','cmd.reinitialize()',
        'cmd.read_pdbstr('+repr(protein)+', "protein")','cmd.read_molstr('+repr(ligand)+', "ligand")',
        'cmd.bg_color("white")','cmd.hide("everything")','cmd.show("cartoon", "protein")',
        'cmd.color("gray75", "protein")','cmd.set_color("study_blue", [0.1686,0.3569,0.5176])',
        'cmd.set_color("study_red", [0.7216,0.2902,0.2863])','cmd.show("sticks", "ligand")',
        'cmd.color("study_blue", "ligand")']
    names=[]
    for rank,(_,row) in enumerate(top.head(6).iterrows(),1):
        chain=str(row.pdb_author_chain);number=str(row.pdb_author_resseq)+str(row.pdb_author_icode)
        require(re.fullmatch(r'[A-Za-z0-9 ]*',chain) is not None and re.fullmatch(r'-?\d+[A-Za-z]?',number) is not None,'unsupported PyMOL author identifier')
        select='protein and chain "'+chain+'" and resi '+number
        name='causal_'+str(rank);names.append(name)
        lines += ['cmd.select('+repr(name)+','+repr(select)+')','cmd.show("sticks",'+repr(name)+')',
                  'cmd.color("study_red",'+repr(name)+')',
                  'cmd.label('+repr(name+' and name CA')+','+repr(repr(residue_label(row)))+')']
    lines+=['cmd.set("stick_radius",0.17)','cmd.set("label_size",16)',
            'cmd.orient('+repr('ligand or '+' or '.join(names))+')',
            'cmd.zoom('+repr('ligand or '+' or '.join(names))+',6)','python end']
    body='\n'.join(lines)+'\n'
    compile('\n'.join(lines[1:-1]),'<pymol_'+pid+'>','exec')
    (PREVIEWS/('pymol_'+pid+'.pml')).write_text(body,encoding='utf-8')


def case_a(pid, table):
    import matplotlib.pyplot as plt
    row=table.loc[pid]
    with np.load(STAGE1/'detailed_npz'/(pid+'.npz'),allow_pickle=False) as a:
        curves=a['cm_value_weighted'];pocket=a['memory_in_pocket'].astype(bool)
    occlusion=pd.read_csv(CAUSAL/('occlusion_'+pid+'.csv'),keep_default_na=False)
    top=occlusion[occlusion.method.eq(OCCLUSIONS[1])].sort_values(['abs_delta_y','pocket_index'],ascending=[False,True]).head(12)
    summary=pd.read_csv(CAUSAL/'occlusion_summary.csv')
    summary=summary[summary.pdb_id.eq(pid)&summary.method.eq(OCCLUSIONS[1])].iloc[0]
    fig=plt.figure(figsize=(15,8))
    grid=fig.add_gridspec(2,2,left=.07,right=.80,bottom=.14,top=.87,width_ratios=[1.12,1],hspace=.50,wspace=.55)
    bars=fig.add_subplot(grid[0,0]);profilegrid=grid[1,0].subgridspec(1,2,width_ratios=[5,1.1],wspace=.5)
    profile=fig.add_subplot(profilegrid[0,0]);molecule=fig.add_subplot(profilegrid[0,1]);residues=fig.add_subplot(grid[:,1])
    predictions=[float(row.y_true) if key is None else float(row['y_'+key]) for label,key in MODELS]
    colors=[RED,BLUE]+[GREY]*5
    bars.barh(range(7),predictions,color=colors,height=.62)
    bars.set_yticks(range(7));bars.set_yticklabels([label for label,key in MODELS]);bars.invert_yaxis()
    bars.axvline(row.y_true,color=RED,linestyle='--',linewidth=1)
    right=max(predictions)+3.0;bars.set_xlim(0,right)
    for i,value in enumerate(predictions):bars.text(right-.1,i,'%.2f | AE %.2f'%(value,abs(value-row.y_true)),ha='right',va='center',fontsize=8)
    bars.set_xlabel('pAffinity');bars.set_title('a  Model predictions',loc='left')
    x=np.arange(1,len(pocket)+1)
    for q,label,color in [(1,'P query',BLUE),(2,'L query',GREY)]:profile.plot(x,curves[q,:-1],color=color,lw=1.2,label=label)
    edges=np.diff(np.r_[False,pocket,False].astype(int));starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
    for start,end in zip(starts,ends):profile.axvspan(start+.5,end+.5,color=LIGHT,alpha=.9,zorder=0)
    windows=pd.read_csv(CAUSAL/'case_a_distal_windows.csv',keep_default_na=False)
    windows=windows[windows.pdb_id.eq(pid)&windows['query'].eq('P')].sort_values('rank').head(3)
    for j,w in enumerate(windows.itertuples(index=False)):
        start,end=int(w.start_fullchain_position),int(w.end_fullchain_position)
        peak=start+int(np.argmax(curves[1,start:end+1]));author=json.loads(w.pdb_author_positions)
        label='P%d %s–%s'%(j+1,author[0],author[-1].split(':')[-1])
        profile.axvspan(start+.5,end+1.5,color=RED,alpha=.14)
        profile.annotate(label,(peak+1,curves[1,peak]),xytext=(float(np.clip((peak+1)/len(pocket),.12,.86)),1.03+j*.13),textcoords='axes fraction',
            fontsize=7,color=RED,ha='center',arrowprops=dict(arrowstyle='-',color=RED,lw=.6))
    profile.set(xlim=(1,len(pocket)),xlabel='Cached complete-chain position (1-based)',ylabel='Value-weighted mass')
    profile.ticklabel_format(axis='y',style='sci',scilimits=(-2,2));profile.legend(frameon=False,fontsize=7,loc='upper right')
    profile.set_title('b  Full-chain retrieval',loc='left',pad=40)
    molecule.bar(['P','L'],curves[[1,2],-1],color=[BLUE,GREY]);molecule.set_title('$t_{mol}$',fontsize=10)
    molecule.set_ylabel('Fraction',fontsize=8)
    for i,v in enumerate(curves[[1,2],-1]):molecule.text(i,v,'%.1f%%'%(100*v),ha='center',va='bottom',fontsize=7)
    hits=top.has_geometric_interaction.astype(str).str.lower().eq('true')
    residues.barh(range(len(top)),top.delta_y,color=[RED if x else LIGHT for x in hits],height=.68)
    residues.set_yticks(range(len(top)));residues.set_yticklabels([residue_label(r) for _,r in top.iterrows()]);residues.invert_yaxis()
    residues.axvline(0,color=GREY,lw=.8);residues.set_xlabel('ΔpAffinity: intact − occluded')
    residues.set_title('c  Top-12 pocket residues by |ΔpAffinity|',loc='left')
    scale=max(top.abs_delta_y.max(),.01);residues.set_xlim(min(-.08*scale,top.delta_y.min()-.2*scale),max(.15*scale,top.delta_y.max()+.35*scale))
    replacements={'hbond':'H-bond','salt_bridge':'salt','hydrophobic':'hydro','pi_stacking':'π stack','halogen_bond':'halogen'}
    for i,(_,r) in enumerate(top.iterrows()):
        types=' + '.join(replacements.get(t,t) for t in str(r.interaction_types).split(';') if t) or 'No assigned interaction'
        residues.text(1.03,i,types+' · %.2f Å'%r.min_ligand_distance_A,transform=residues.get_yaxis_transform(),va='center',fontsize=7,color=RED if hits.iloc[i] else '#56616A')
        residues.text(r.delta_y+(.025*scale if r.delta_y>=0 else -.025*scale),i,'%+.3f'%r.delta_y,ha='left' if r.delta_y>=0 else 'right',va='center',fontsize=7)
    residues.text(0,-.07,'AUROC %.4f  |  Top-5 hit %.0f%%\nBrick red: geometric interaction; grey: no assigned type.'%(summary.AUROC,100*summary.top5_hit_fraction),transform=residues.transAxes,fontsize=8,va='top')
    fig.suptitle('%s · Case A candidate · local MPN + Transformer residue occlusion'%pid.upper(),fontsize=15,x=.50,y=.97)
    fig.text(.07,.025,'Affinity scale: −log10(C/M). Grey profile shading: pocket residues. Peak labels: top-3 P-query distal windows and author numbers.',fontsize=8,color='#56616A')
    pymol(pid,top)
    return save(fig,'preview_caseA_'+pid)


def molecule_svgs(pa,pb):
    from rdkit import Chem,DataStructs
    from rdkit.Chem import rdFMCS,rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    from ligand_metadata import fingerprint
    audit=read(CAUSAL/'case_input_audit.json')
    smiles={r['pdb_id']:r['model_input_smiles'] for r in audit['ligands']}
    mols=[Chem.MolFromSmiles(smiles[p]) for p in (pa,pb)]
    require(all(m is not None for m in mols),'unparseable case ligand')
    mcs=rdFMCS.FindMCS(mols,timeout=30,ringMatchesRingOnly=True,completeRingsOnly=True,matchValences=True)
    require(not mcs.canceled and mcs.numAtoms>0,'complete MCS search required')
    pattern=Chem.MolFromSmarts(mcs.smartsString)
    rdDepictor.Compute2DCoords(pattern)
    svgs=[]
    for pid,m in zip((pa,pb),mols):
        common=set(m.GetSubstructMatch(pattern))
        require(len(common)==mcs.numAtoms,'MCS ligand match failed')
        try:rdDepictor.GenerateDepictionMatching2DStructure(m,pattern)
        except ValueError:rdDepictor.Compute2DCoords(m)
        atoms=sorted(set(range(m.GetNumAtoms()))-common)
        bonds=[bond.GetIdx() for bond in m.GetBonds() if bond.GetBeginAtomIdx() not in common or bond.GetEndAtomIdx() not in common]
        drawer=rdMolDraw2D.MolDraw2DSVG(620,330)
        drawer.drawOptions().useBWAtomPalette()
        drawer.DrawMolecule(m,highlightAtoms=atoms,highlightBonds=bonds,
            highlightAtomColors={i:(.90,.65,.64) for i in atoms},highlightBondColors={i:(.72,.29,.29) for i in bonds})
        drawer.FinishDrawing();svgs.append(drawer.GetDrawingText())
    similarity=DataStructs.TanimotoSimilarity(fingerprint(smiles[pa]),fingerprint(smiles[pb]))
    return svgs,similarity,dict(pdb_A=pa,pdb_B=pb,MCS_atoms=mcs.numAtoms,MCS_smarts=mcs.smartsString,tanimoto=similarity)


def case_b(pa,pb,table):
    import matplotlib.pyplot as plt
    ra,rb=table.loc[pa],table.loc[pb]
    fig=plt.figure(figsize=(16,7))
    grid=fig.add_gridspec(2,3,left=.035,right=.97,bottom=.18,top=.83,width_ratios=[1.15,1,1.12],wspace=.65,hspace=.4)
    molecules=[fig.add_subplot(grid[i,0]) for i in range(2)]
    svgs,tanimoto,mcs=molecule_svgs(pa,pb)
    for ax,pid,row,label in zip(molecules,(pa,pb),(ra,rb),('A · stronger','B · weaker')):
        ax.axis('off');ax.set_title('%s · %s · pAffinity %.2f'%(label,pid.upper(),row.y_true),fontsize=10)
    gaps=fig.add_subplot(grid[:,1]);residues=fig.add_subplot(grid[:,2])
    names=[x[0] for x in MODELS]+['Full (mask_tmol)']
    values=[float(ra.y_true-rb.y_true) if key is None else float(ra['y_'+key]-rb['y_'+key]) for _,key in MODELS]
    perturbed=pd.read_parquet(CAUSAL/'causal_pathway_preds.parquet').set_index('pdb_id')
    values.append(float(perturbed.loc[pa,'mask_tmol_memory']-perturbed.loc[pb,'mask_tmol_memory']))
    gaps.barh(range(len(values)),values,color=[RED,BLUE]+[GREY]*5+[LIGHT],height=.62)
    gaps.set_yticks(range(len(names)));gaps.set_yticklabels(names);gaps.invert_yaxis();gaps.axvline(0,color=GREY,lw=.7)
    gaps.axvline(values[0],color=RED,lw=1,ls='--');gaps.set_xlabel('pAffinity gap: stronger − weaker')
    gaps.set_title('b  Experimental and predicted gaps',loc='left')
    span=max(values)-min(values);gaps.set_xlim(min(0,min(values))-.15*span,max(values)+.25*span)
    for i,value in enumerate(values):gaps.text(value+(.025*span if value>=0 else -.025*span),i,'%+.3f'%value,ha='left' if value>=0 else 'right',va='center',fontsize=8)
    differential=pd.read_csv(CAUSAL/'case_b_residue_differences.csv',keep_default_na=False)
    top=differential[differential.pdb_A.eq(pa)&differential.pdb_B.eq(pb)&differential.method.eq(OCCLUSIONS[1])].head(8)
    labels=[]
    for _,r in top.iterrows():
        a,b=residue_label(r,'_A'),residue_label(r,'_B')
        labels.append((a if a==b else a+'/'+b)+(' *' if r.A_only_interaction_types else ''))
    y=np.arange(len(top));residues.barh(y-.18,top.delta_y_A,.32,color=BLUE,label=pa.upper())
    residues.barh(y+.18,top.delta_y_B,.32,color=GREY,label=pb.upper())
    residues.set_yticks(y);residues.set_yticklabels(labels);residues.invert_yaxis();residues.axvline(0,color=GREY,lw=.7)
    residues.set_xlabel('ΔpAffinity: intact − occluded');residues.set_title('c  Top-8 differential causal residues',loc='left')
    residues.legend(frameon=False,fontsize=8)
    residues.text(0,-.12,'* A-only geometric interaction type\nResidue labels use PDB author numbering.',transform=residues.transAxes,fontsize=8,va='top')
    fig.suptitle('%s / %s · Case B candidate · Morgan Tanimoto %.3f'%(pa.upper(),pb.upper(),tanimoto),fontsize=15,y=.97)
    fig.text(.035,.89,'a  Ligands · red highlights atoms/bonds outside the maximum common substructure',fontsize=10)
    fig.text(.035,.035,'All models are shown at their measured values. The local residue comparison uses MPN + Transformer occlusion; signs are retained.',fontsize=8,color='#56616A')
    preview=save(fig,'preview_caseB_'+pa+'_'+pb,list(zip(molecules,svgs)))
    return preview,mcs,[dict(pdb_A=pa,pdb_B=pb,model=name,gap_pred=value,gap_true=values[0]) for name,value in zip(names,values)]


def mechanistic():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    stats=read(STAGE1/'mechanistic_stats.json')
    paths=pd.read_csv(SUPPLEMENT/'pathway_ablation_v2.csv')
    cohort=pd.read_csv(SUPPLEMENT/'cohort_occlusion_100.csv')
    summary=read(SUPPLEMENT/'cohort_occlusion_summary.json')
    require(len(cohort)==100,'N=100 cohort required for mechanistic preview')
    fig=plt.figure(figsize=(16,6.5))
    grid=fig.add_gridspec(2,3,left=.055,right=.98,bottom=.20,top=.86,width_ratios=[.9,1.3,1.05],wspace=.40,hspace=.62)
    left=fig.add_subplot(grid[:,0]);rmse=fig.add_subplot(grid[0,1]);shift=fig.add_subplot(grid[1,1])
    auc=fig.add_subplot(grid[0,2]);hits=fig.add_subplot(grid[1,2])
    bottom=np.zeros(3)
    for region,label,color in [('in_pocket','In pocket',BLUE),('distal_non_pocket','Distal protein',RED),('t_mol','$t_{mol}$',GREY)]:
        values=np.array([stats['cross_modal']['value_weighted/'+q][region]['mean'] for q in ('G','P','L')])
        left.bar(range(3),values,bottom=bottom,color=color,label=label,width=.6)
        for i,v in enumerate(values):left.text(i,bottom[i]+v/2,'%.1f%%'%(v*100),ha='center',va='center',color='white',fontsize=9)
        bottom+=values
    left.axhline(.248,color='#333333',ls='--',lw=1,label='Pocket length: 24.8%')
    left.set(xticks=range(3),xticklabels=['G','P','L'],ylim=(0,1.03),ylabel='Mean value-weighted retrieval fraction')
    left.yaxis.set_major_formatter(PercentFormatter(1));left.legend(frameon=False,fontsize=8,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.075))
    left.set_title('a  Cross-modal retrieval · N=4,291',loc='left')
    arms=['mask_distal_protein_memory','mask_in_pocket_protein_memory','mask_tmol_memory','zero_mpn_interface']
    labels=['Distal\nmemory','Pocket\nmemory','$t_{mol}$\nmemory','MPN\ninterface']
    x=np.arange(4)
    for offset,subset,color,label in [(-.18,'all_common_test',BLUE,'All test (4,291)'),(.18,'both_lt040',RED,'Double OOD (723)')]:
        f=paths[paths.subset.eq(subset)].set_index('condition').loc[arms]
        rmse.bar(x+offset,f.delta_RMSE,.33,color=color,label=label)
        shift.bar(x+offset,f.fraction_shift_gt025,.33,color=color)
        for i,value in enumerate(f.delta_RMSE):rmse.annotate('%+.3f'%value,(i+offset,value),xytext=(0,3 if value>=0 else -10),textcoords='offset points',ha='center',fontsize=7)
    rmse.axhline(0,color=GREY,lw=.8);rmse.set_ylabel('ΔRMSE');rmse.set_xticks([]);rmse.legend(frameon=False,fontsize=7,ncol=2,loc='upper center')
    rmse.margins(y=.3);rmse.set_title('b  Pathway interventions',loc='left')
    shift.set(xticks=x,xticklabels=labels,ylabel='Fraction |prediction shift| > 0.25');shift.yaxis.set_major_formatter(PercentFormatter(1));shift.set_ylim(0,min(1,max(shift.get_ylim()[1],.1)*1.15))
    violins=auc.violinplot(cohort.AUROC,positions=[1],showmedians=True,showextrema=False)
    for body in violins['bodies']:body.set_facecolor(BLUE);body.set_alpha(.45)
    auc.boxplot(cohort.AUROC,positions=[1],widths=.13,showfliers=False)
    auc.axhline(.5,color=GREY,ls='--',lw=1);auc.set(xticks=[1],xticklabels=['Residue AUROC'],ylim=(0,1.02),ylabel='AUROC')
    auc.set_title('c  Cohort residue occlusion · N=100',loc='left')
    auc.text(.02,.97,'vs 0.50: p=%.2g'%summary['p_AUROC_vs_050'],transform=auc.transAxes,va='top',fontsize=8)
    for random,observed in zip(cohort.random_expected_fraction,cohort.top5_hit_fraction):hits.plot([1,2],[random,observed],color=GREY,alpha=.18,lw=.55)
    boxes=hits.boxplot([cohort.random_expected_fraction,cohort.top5_hit_fraction],positions=[1,2],patch_artist=True,widths=.4,showfliers=False)
    for box,color in zip(boxes['boxes'],(LIGHT,BLUE)):box.set_facecolor(color);box.set_alpha(.8)
    hits.set(xticks=[1,2],xticklabels=['Own random','Top-5'],ylim=(0,1.02),ylabel='Interaction hit fraction');hits.yaxis.set_major_formatter(PercentFormatter(1))
    hits.text(.02,1.02,'Paired p=%.2g · mean EF@5=%.2f'%(summary['p_top5_vs_own_random'],summary['EF_at5']['mean']),transform=hits.transAxes,fontsize=8,va='bottom')
    fig.suptitle('Fig. 4a preview · retrieval, pathway perturbation and cohort-level local causality',fontsize=15,y=.96)
    fig.text(.055,.025,'Frozen model final predictions only. ΔRMSE = intervention − intact; negative values indicate improvement. Wilcoxon tests are two-sided and unadjusted.',fontsize=8,color='#56616A')
    return save(fig,'preview_fig4a_mechanistic')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cases-only',action='store_true');args=parser.parse_args()
    initialize();configure();PREVIEWS.mkdir(exist_ok=True)
    table=pd.read_parquet(STAGE1/'all_test_predictions.parquet').set_index('pdb_id')
    prior=read(SUPPLEMENT/'preview_manifest.json') if (SUPPLEMENT/'preview_manifest.json').exists() else {}
    valid=prior.get('plot_code_sha256')==sha(Path(__file__)) and len(prior.get('figures',[]))>=4
    candidates=[f for f in prior.get('figures',[]) if f['stem']!='preview_fig4a_mechanistic']
    if valid and len(candidates)==4:
        valid=all((ROOT/f[k]).is_file() and sha(ROOT/f[k])==f[k+'_sha256'] for f in candidates for k in ('png','pdf'))
        valid=valid and all((PREVIEWS/('pymol_'+p+'.pml')).is_file() for p in ('4gkh','3zm6'))
    if valid:
        outputs=candidates
        print('Verified and reused four completed candidate previews',flush=True)
    else:
        outputs=[case_a(pid,table) for pid in ('4gkh','3zm6')]
        mcs_rows,gaps=[],[]
        for pa,pb in CASE_B:
            output,mcs,rows=case_b(pa,pb,table);outputs.append(output);mcs_rows.append(mcs);gaps.extend(rows)
        pd.DataFrame(gaps).to_csv(SUPPLEMENT/'preview_model_gaps.csv',index=False)
        write(SUPPLEMENT/'preview_ligand_mcs.json',mcs_rows)
    if not args.cases_only:outputs.insert(0,mechanistic())
    verify_inputs()
    write(SUPPLEMENT/'preview_manifest.json',dict(status='cases_complete' if args.cases_only else 'complete',figures=outputs,plot_code_sha256=sha(Path(__file__)),
        expected_total=5,pymol_scripts=['previews/pymol_4gkh.pml','previews/pymol_3zm6.pml'],
        pymol_note='Self-contained original structure strings and validated author selections; scripts generated, PyMOL rendering not part of this task.',
        rendering='300-DPI PNG rendered from the same vector PDF; RDKit molecular SVGs embedded as vector PDF paths; no raster images in PDFs.'))


if __name__=='__main__':main()
