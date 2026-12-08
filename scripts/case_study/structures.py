"""Geometric interaction labels in the exact model-cache atom/residue order."""
import pickle

import numpy as np
from rdkit import Chem
from scipy.spatial.distance import cdist

from common import require

TYPES = {'hbond': 1, 'salt_bridge': 2, 'hydrophobic': 4, 'pi_stacking': 8, 'halogen_bond': 16}
RULES = {'tool': 'RDKit/BioPython-compatible heavy-atom geometry on original model-input coordinates',
         'hbond': 'cached donor/acceptor flags on N/O/F; donor-acceptor <=3.5 A; H angle >=120 degrees when explicit donor H coordinates are present',
         'salt_bridge': 'Arg/Lys/His positive sidechain N vs negative ligand; Asp/Glu sidechain O vs positive ligand; <=4.0 A',
         'hydrophobic': 'cached nonpolar protein carbon vs ligand hydrophobic carbon/halogen; <=4.0 A',
         'pi_stacking': 'aromatic ring centroids <=5.5 A; acute normal angle <=30 or >=60 degrees',
         'halogen_bond': 'ligand C-X to protein acceptor; X...acceptor <=3.5 A and C-X...acceptor >=150 degrees',
         'metal_coordination': 'not annotated: standard-protein cache omits external metal ions',
         'numbering': 'chain IDs and zero-based sequence positions from cache; original PDB author numbering is unavailable',
         'distance': 'minimum protein residue heavy-atom to ligand atom distance; atom order unchanged',
         'interpretation': 'rule-based geometric interaction candidates, not experimentally validated bonds'}
RINGS = {'F': [('CG','CD1','CE1','CZ','CE2','CD2')], 'Y': [('CG','CD1','CE1','CZ','CE2','CD2')],
         'H': [('CG','ND1','CE1','NE2','CD2')],
         'W': [('CG','CD1','NE1','CE2','CD2'), ('CD2','CE2','CZ2','CH2','CZ3','CE3')]}


def ordered_chains(source):
    # Same ordering function as the frozen model reader; import lazily.
    from data_utils.lmdb_dataset import ordered_chain_items
    return list(ordered_chain_items(source['protein_features']))


def plane(points):
    center = points.mean(0)
    _, _, vh = np.linalg.svd(points-center, full_matrices=False)
    return center, vh[-1]


def annotate(source, pocket):
    ligand = source['ligand_features']
    mol = Chem.Mol(ligand['mol'])
    lc = np.asarray(ligand['atom_coords'], float)
    require(lc.shape == (mol.GetNumAtoms(), 3), 'ligand graph/coordinate mismatch')
    require(np.allclose(lc, pocket['ligand_coords'], atol=.02, rtol=0), 'ligand atom order/coordinates differ from model')
    atomic = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    donor = np.asarray(ligand['atom_is_donor'], bool)
    acceptor = np.asarray(ligand['atom_is_acceptor'], bool)
    hydrophobe = np.asarray(ligand['atom_is_hydrophobe'], bool) & np.isin(atomic, [6, 9, 17, 35, 53])
    charge = np.asarray(ligand['atom_formal_charge'], int)
    chains = ordered_chains(source)
    pc = np.asarray(pocket['pocket_chain_index'], int)
    pp = np.asarray(pocket['pocket_sequence_position'], int)
    d = np.empty((len(pc), len(lc)), float)
    types = np.zeros(d.shape, np.uint8)
    names, chain_ids, full_indices = [], [], []
    lengths = [len(c['sequence']) for _, c in chains]
    offsets = np.cumsum([0]+lengths[:-1])
    lrings = [list(r) for r in mol.GetRingInfo().AtomRings() if all(mol.GetAtomWithIdx(int(a)).GetIsAromatic() for a in r)]
    for i, (ci, ri) in enumerate(zip(pc, pp)):
        chain_id, chain = chains[ci]
        residue = str(np.asarray(chain['sequence'])[ri])
        names.append(residue)
        chain_ids.append(str(chain_id))
        full_indices.append(int(offsets[ci]+ri))
        sel = np.flatnonzero(np.asarray(chain['atom_residue_indices'])==ri)
        require(len(sel)>0, 'pocket residue has no heavy atoms')
        xyz = np.asarray(chain['atom_coords'], float)[sel]
        atomnames = np.asarray(chain['atom_names']).astype(str)[sel]
        # Cache element convention: 0=C, 1=N, 2=O, 3=S.
        element = np.asarray(chain['atom_element'], int)[sel]
        delta = cdist(xyz, lc)
        d[i] = delta.min(0)
        pd = np.asarray(chain['atom_is_donor'], bool)[sel] & np.isin(element, [1, 2])
        pa = np.asarray(chain['atom_is_acceptor'], bool)[sel] & np.isin(element, [1, 2])
        hbond = ((pd[:, None] & acceptor[None, :]) | (pa[:, None] & donor[None, :]))
        hbond &= np.isin(atomic, [7, 8, 9])[None, :] & (delta<=3.5)
        # Check explicit ligand donor H angles when available; no H is invented.
        for j in np.flatnonzero(donor):
            hs = [a.GetIdx() for a in mol.GetAtomWithIdx(int(j)).GetNeighbors() if a.GetAtomicNum()==1]
            if hs:
                valid = np.zeros(len(sel), bool)
                for h in hs:
                    u, v = lc[j]-lc[h], xyz-lc[h]
                    cos = (v@u)/(np.linalg.norm(v, axis=1)*np.linalg.norm(u)+1e-30)
                    valid |= np.degrees(np.arccos(np.clip(cos, -1, 1)))>=120
                hbond[:, j] &= valid
        types[i, hbond.any(0)] |= TYPES['hbond']
        positive = ((residue in ('R','K','H')) & np.isin(atomnames, ['NE','NH1','NH2','NZ','ND1','NE2']))
        negative = ((residue in ('D','E')) & np.isin(atomnames, ['OD1','OD2','OE1','OE2']))
        salt = ((positive[:, None] & (charge<0)[None, :]) | (negative[:, None] & (charge>0)[None, :])) & (delta<=4.)
        types[i, salt.any(0)] |= TYPES['salt_bridge']
        ph = np.asarray(chain['atom_is_hydrophobic'], bool)[sel] & (element==0)
        types[i, ((ph[:, None] & hydrophobe[None, :]) & (delta<=4.)).any(0)] |= TYPES['hydrophobic']
        for ring in RINGS.get(residue, []):
            ix = [np.flatnonzero(atomnames==n) for n in ring]
            if not all(len(v)==1 for v in ix):
                continue
            center, normal = plane(xyz[[v[0] for v in ix]])
            for lring in lrings:
                c2, n2 = plane(lc[lring])
                angle = np.degrees(np.arccos(np.clip(abs(normal@n2), 0, 1)))
                if np.linalg.norm(center-c2)<=5.5 and (angle<=30 or angle>=60):
                    types[i, lring] |= TYPES['pi_stacking']
        for j in np.flatnonzero(np.isin(atomic, [9,17,35,53])):
            carbons = [a.GetIdx() for a in mol.GetAtomWithIdx(int(j)).GetNeighbors() if a.GetAtomicNum()==6]
            if len(carbons)!=1:
                continue
            u, v = lc[carbons[0]]-lc[j], xyz-lc[j]
            cos = (v@u)/(np.linalg.norm(v, axis=1)*np.linalg.norm(u)+1e-30)
            if np.any(pa & (delta[:,j]<=3.5) & (cos<=np.cos(np.radians(150)))):
                types[i,j] |= TYPES['halogen_bond']
    require(np.allclose(np.clip(d, 0, 32), pocket['residue_ligand_distance'], atol=.025, rtol=0), 'residue-atom distance mapping differs from model cache')
    return {'distance': d.astype(np.float32), 'interaction_types': types,
            'pocket_chain_index': pc, 'pocket_sequence_position': pp,
            'fullchain_index': np.asarray(full_indices), 'residue_name': np.asarray(names),
            'chain_id': np.asarray(chain_ids), 'ligand_atomic_number': atomic,
            'ligand_coords': lc.astype(np.float32), 'pocket_coords': np.asarray(pocket['pocket_coords'], np.float32),
            'fullchain_sequence': np.asarray(''.join(''.join(np.asarray(c['sequence']).astype(str)) for _,c in chains))}
