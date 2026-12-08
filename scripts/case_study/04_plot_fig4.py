"""Stage-1 previews and, with explicit PDB arguments, final figure panels."""
import argparse
import pickle
import sys

from common import *
from ligand_metadata import apply_resolved_smiles

BLUE, RED, GREY = '#2B5B84', '#B84A49', '#9DAAB4'


def main():
    require_inference()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from rdkit import Chem
    from rdkit.Chem import Draw, rdFMCS
    from PIL import Image
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case_a')
    parser.add_argument('--case_b')
    args = parser.parse_args()
    preview = args.case_a is None and args.case_b is None
    directory = OUT/('previews' if preview else 'figures')
    directory.mkdir(exist_ok=True)
    selection = read(OUT/'case_selection.json')
    stats = read(OUT/'mechanistic_stats.json')
    fig, axes = plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    bottom = np.zeros(3)
    for region, color in [('in_pocket',BLUE),('distal_non_pocket',RED),('t_mol',GREY)]:
        values = [stats['cross_modal']['value_weighted/'+q][region]['mean'] for q in ('G','P','L')]
        axes[0].bar(range(3),values,bottom=bottom,color=color,label=region)
        bottom += values
    axes[0].set(xticks=range(3),xticklabels=['G','P','L'],ylabel='Value-weighted attention fraction')
    axes[0].legend(frameon=False,fontsize=7)
    best = selection['selected_geometry_scorer']
    name3d = best.replace('full','3d')
    for i,(name,label,color) in enumerate([(best,'Full',BLUE),(name3d,'3D-only',GREY),('distance','1/d',RED)]):
        values = stats['interaction'].get('pair/'+name,{})
        axes[1].bar(i-.17,values.get('AUROC',{}).get('mean',np.nan),.32,color=color)
        axes[1].bar(i+.17,values.get('EF',{}).get('mean',np.nan),.32,color=color,alpha=.45)
    axes[1].set(xticks=range(3),xticklabels=['Full','3D-only','1/d'],ylabel='Mean AUROC (solid) / EF@10 (pale)')
    # Separate axes keep AUROC and enrichment scales interpretable.
    axes[1].clear()
    twin = axes[1].twinx()
    for i,(name,color) in enumerate([(best,BLUE),(name3d,GREY),('distance',RED)]):
        values = stats['interaction'].get('pair/'+name,{})
        axes[1].bar(i-.17,values.get('AUROC',{}).get('mean',np.nan),.32,color=color)
        twin.bar(i+.17,values.get('EF',{}).get('mean',np.nan),.32,color=color,alpha=.45)
    axes[1].set(xticks=range(3),xticklabels=['Full','3D-only','1/d'],ylabel='Pair AUROC',ylim=(0,1))
    twin.set_ylabel('EF@10 (pale)')
    fig.savefig(OUT/'fig4a_mechanistic_stats.pdf',dpi=350)
    plt.close(fig)
    def candidates(name):
        try:
            return pd.read_csv(OUT/name)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    ca, cb = candidates('case_a_candidates.csv'), candidates('case_b_candidates.csv')
    case_a = args.case_a or (str(ca.iloc[0].pdb_id) if len(ca) else None)
    case_b = args.case_b or (str(cb.iloc[0].pdb_A)+','+str(cb.iloc[0].pdb_B) if len(cb) else None)
    table = pd.read_parquet(OUT/'all_test_predictions.parquet').set_index('pdb_id')
    table = apply_resolved_smiles(table, OUT)
    generated = ['fig4a_mechanistic_stats.pdf']
    if case_a:
        row = table.loc[case_a]
        with np.load(OUT/'detailed_npz'/(case_a+'.npz'),allow_pickle=False) as a:
            data = {k:a[k] for k in a.files}
        fig, axes = plt.subplots(2,1,figsize=(10,6),layout='constrained')
        names = list(PATHS)
        axes[0].barh(names,[row['y_'+n] for n in names],color=[BLUE if n=='full' else GREY for n in names])
        axes[0].axvline(row.y_true,color=RED,label='Experimental')
        axes[0].set_xlabel('pAffinity')
        axes[0].legend(frameon=False)
        curve = data['cm_value_weighted'][1]
        axes[1].plot(np.arange(1,len(curve)),curve[:-1],color=BLUE,lw=.9,label='Protein-query value-weighted')
        pocket = data['memory_in_pocket'].astype(bool)
        for i in np.flatnonzero(pocket):
            axes[1].axvspan(i+.5,i+1.5,color=GREY,alpha=.12,lw=0)
        axes[1].bar(len(curve)+3,curve[-1],color=RED,width=3,label='t_mol')
        axes[1].set(xlabel='Concatenated full-chain sequence position (1-based)',ylabel='Attention mass')
        axes[1].legend(frameon=False,fontsize=7)
        fig.suptitle(('PREVIEW: ' if preview else '')+case_a.upper())
        fig.savefig(directory/'fig4b_caseA_profile.pdf',dpi=350)
        plt.close(fig)
        generated.append(str(directory.relative_to(OUT)/'fig4b_caseA_profile.pdf'))
        sys.path.insert(0,str(ROOT))
        import lmdb
        from structures import ordered_chains
        from Bio.SeqUtils import seq3
        source = lmdb.open(str(ROOT/'data/PDBbind_chain_lmdb_esm_gernabind_v2'),readonly=True,lock=False)
        try:
            with source.begin() as tx:
                record = pickle.loads(tx.get((case_a+'_protein').encode()))
        finally:
            source.close()
        chains = ordered_chains(record)
        lines,serial = [],1
        for ci,(_,chain) in enumerate(chains):
            code = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'[ci]
            for xyz,name,residue,ri,element in zip(chain['atom_coords'],chain['atom_names'],chain['atom_residue_names'],chain['atom_residue_indices'],chain['atom_element']):
                lines.append('ATOM  %5d %4s %3s %s%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s\n' %
                    (serial,str(name)[:4],seq3(str(residue),custom_map={'X':'UNK'}).upper(),code,int(ri)+1,*map(float,xyz),{0:'C',1:'N',2:'O',3:'S'}[int(element)]))
                serial += 1
            lines.append('TER\n')
        protein = directory/(case_a+'_protein.pdb')
        protein.write_text(''.join(lines)+'END\n')
        ligand = Chem.Mol(record['ligand_features']['mol'])
        ligand.RemoveAllConformers()
        conformer = Chem.Conformer(ligand.GetNumAtoms())
        for i,xyz in enumerate(record['ligand_features']['atom_coords']):
            conformer.SetAtomPosition(i,tuple(map(float,xyz)))
        ligand.AddConformer(conformer)
        sdf = directory/(case_a+'_ligand.sdf')
        writer = Chem.SDWriter(str(sdf));writer.write(ligand);writer.close()
        pml = ['reinitialize','bg_color white','load '+str(protein.resolve())+', protein','load '+str(sdf.resolve())+', ligand',
               'hide everything','show cartoon, protein','show sticks, ligand',
               'select pocket, byres (protein within 6 of ligand)','show sticks, pocket',
               'color gray80, protein','color marine, ligand','set stick_radius, 0.16','set ray_opaque_background, off']
        layer = selection['selected_geometry_scorer']
        s = data['interface_attention'].mean(0) if layer=='full_mean' else data['interface_attention'][int(layer[-1])-1]
        ij = sorted(np.argwhere(data['distance']<=6).tolist(),key=lambda x:-s[tuple(x)])[:8]
        from structures import TYPES
        for rank,(i,j) in enumerate(ij):
            ci,ri = int(data['pocket_chain_index'][i]),int(data['pocket_sequence_position'][i])
            chain = chains[ci][1]
            members = np.flatnonzero(np.asarray(chain['atom_residue_indices'])==ri)
            nearest = members[np.argmin(np.linalg.norm(np.asarray(chain['atom_coords'])[members]-data['ligand_coords'][j],axis=1))]
            atomname = str(np.asarray(chain['atom_names'])[nearest])
            code = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'[ci]
            obj = 'contact'+str(rank+1)
            pml.append('distance %s, (protein and chain %s and resi %d and name %s), (ligand and id %d)' % (obj,code,ri+1,atomname,j+1))
            pml += ['set dash_color, red, '+obj,'set dash_width, %.3f, %s' % (2+6*s[i,j]/max(s.max(),1e-12),obj),'hide labels, '+obj]
            label = '/'.join(n for n,bit in TYPES.items() if int(data['interaction_types'][i,j])&bit) or 'geometric contact'
            midpoint = (np.asarray(chain['atom_coords'])[nearest]+data['ligand_coords'][j])/2
            pml.append('pseudoatom label%d, pos=[%.3f,%.3f,%.3f], label="%s"' % (rank,*midpoint,label))
        pml += ['zoom pocket or ligand, 5','ray 2400, 1800','png '+str((directory/'fig4c_caseA.png').resolve())+', dpi=350']
        (directory/'fig4c_caseA_pymol.pml').write_text('\n'.join(pml)+'\n')
        generated.append(str(directory.relative_to(OUT)/'fig4c_caseA_pymol.pml'))
    if case_b:
        pa,pb = case_b.split(',')
        ra,rb = table.loc[pa],table.loc[pb]
        ma,mb = Chem.MolFromSmiles(ra.smiles),Chem.MolFromSmiles(rb.smiles)
        require(ma is not None and mb is not None,'Case B molecule cannot be parsed')
        mcs = rdFMCS.FindMCS([ma,mb],timeout=30,ringMatchesRingOnly=True,completeRingsOnly=True)
        pattern = Chem.MolFromSmarts(mcs.smartsString)
        common_a = set(ma.GetSubstructMatch(pattern)) if pattern else set()
        common_b = set(mb.GetSubstructMatch(pattern)) if pattern else set()
        fig,axes = plt.subplots(1,4,figsize=(14,3.8),layout='constrained')
        for ax,m,common,pid in [(axes[0],ma,common_a,pa),(axes[1],mb,common_b,pb)]:
            ax.imshow(Draw.MolToImage(m,size=(600,450),highlightAtoms=list(set(range(m.GetNumAtoms()))-common)))
            ax.set_title(pid.upper());ax.axis('off')
        axes[2].bar(['Experimental','Full','1D-only'],[ra.y_true-rb.y_true,ra.y_full-rb.y_full,ra.y_1d-rb.y_1d],color=[RED,BLUE,GREY])
        axes[2].set_ylabel('Strong − weak pAffinity')
        differences = []
        states = []
        for pid in (pa,pb):
            with np.load(OUT/'detailed_npz'/(pid+'.npz'),allow_pickle=False) as a:
                layer = selection['selected_geometry_scorer']
                s = a['interface_attention'].mean(0) if layer=='full_mean' else a['interface_attention'][int(layer[-1])-1]
                states.append(dict(zip(a['fullchain_index'].tolist(),s.sum(1).tolist())))
        for r in set(states[0])|set(states[1]):
            differences.append((r+1,states[0].get(r,0)-states[1].get(r,0)))
        differences.sort(key=lambda x:-x[1]);differences=differences[:5]
        axes[3].bar([str(r) for r,v in differences],[v for r,v in differences],color=RED)
        axes[3].set(xlabel='Full-chain residue position',ylabel='Interface attention difference')
        fig.suptitle(('PREVIEW: ' if preview else '')+pa.upper()+' / '+pb.upper())
        fig.savefig(directory/'fig4d_caseB_cliff.pdf',dpi=350)
        plt.close(fig)
        generated.append(str(directory.relative_to(OUT)/'fig4d_caseB_cliff.pdf'))
    write(directory/'figure_manifest.json',{'preview':preview,'case_a':case_a,'case_b':case_b,'outputs':generated,
          'skipped':(['Case A profile and PyMOL preview: no eligible Case A'] if case_a is None else [])+
                    (['Case B preview: no eligible Case B'] if case_b is None else []),
          'pymol_rendered':False,
          'note':('PyMOL script generated; rendering requires PyMOL. ' if case_a else 'No Case A selected; no PyMOL script generated. ')+
                 'Explicit PDB arguments are used only after manual case selection.'})


if __name__=='__main__':
    main()
