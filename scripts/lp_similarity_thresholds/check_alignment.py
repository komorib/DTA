"""Validate the optimized classifier against the official Bio.Align oracle."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import parasail
from Bio import Align, __version__ as bio_version
from Bio.Align import substitution_matrices

from alignment import *

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/lp_pdbbind_similarity_thresholds_20261213'


def oracle(a,b):
    aligner=Align.PairwiseAligner(mode='global',open_gap_score=-10,extend_gap_score=-.5)
    aligner.substitution_matrix=substitution_matrices.load('BLOSUM62')
    result=aligner.align(a,b)[0]
    matches,length=0,0
    for (i,j),(k,l) in zip(result.path,result.path[1:]):
        length += max(k-i,l-j)
        if k>i and l>j:
            assert k-i==l-j
            matches += sum(x==y for x,y in zip(a[i:k],b[j:l]))
    return dict(score=float(result.score),matches=matches,length=length)


def linear_oracle(a,b):
    previous=np.arange(len(b)+1,dtype=np.int32)*-3
    for i,c in enumerate(a,1):
        row=np.zeros(len(b)+1,dtype=np.int32);row[0]=-3*i
        for j,d in enumerate(b,1):
            row[j]=max(int(previous[j-1])+(7 if c==d else -3),int(previous[j])-3,int(row[j-1])-3)
        previous=row
    return int(previous[-1])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    engine=AlignmentEngine(compile_kernel(OUT/'runtime'))
    rng=np.random.default_rng(20261213)
    pairs=[('A','A'),('A','C'),('AC','CA'),('AAAA','AA'),('XAX','XXX'),
           ('ACD','TTACDTT'),('ACACAC','CACACA')]
    for i in range(80):
        aa='ACDX' if i<40 else ALPHABET
        pairs.append((''.join(rng.choice(list(aa),int(rng.integers(1,60)))),
                      ''.join(rng.choice(list(aa),int(rng.integers(1,60))))))
    source=pd.read_csv(ROOT/'data/LP_PDBBind.csv')
    seqs=sorted(set(sanitize(s) for s in source.seq if isinstance(s,str)))
    short=[s for s in seqs if len(s)<=1200]
    for i in range(60):
        a,b=rng.choice(short,2,replace=False)
        pairs.append((str(a),str(b)))
    pairs += [(max(seqs,key=len),min(seqs,key=len)),
              (max(seqs,key=len),max(seqs,key=len)),
              (seqs[10],seqs[20]),(seqs[20],seqs[10])]
    for a,b in pairs:
        exact=engine.exact(a,b)
        assert exact==oracle(a,b),(len(a),len(b),exact,oracle(a,b))
        profile=engine.profile(a)
        bound=engine.bound_score(profile,a,b)
        assert bound>=10*exact['matches']-3*exact['length']
        expected=parasail.nw_scan_32(a,b,3,3,engine.bound_matrix)
        assert not expected.saturated and bound==expected.score
        if bound<=0:assert exact['matches']*100<=30*exact['length']
    for a,b in pairs[:87]:
        assert engine.bound_score(engine.profile(a),a,b)==linear_oracle(a,b)
    entries=[('train_%02d'%i,pairs[i][1]) for i in range(18)]
    entries=list({s:(p,s) for p,s in entries}.values())
    reference=TrainingReference(entries,engine)
    for a,b in pairs[:36]:
        values=[oracle(a,s) for p,s in entries]
        best=max(values,key=lambda r:r['matches']/r['length'])
        expected=flags(best['matches'],best['length'])
        result=classify(a,reference,engine)
        assert all(result[k]==v for k,v in expected.items())
        true_max=best['matches']/best['length']
        assert result['identity_lower_bound']<=true_max+1e-15
        assert result['identity_upper_bound']>=true_max-1e-15
        if result['max_identity_exact'] is not None:
            assert abs(result['max_identity_exact']-true_max)<1e-15
    assert flags(30,100)['le_30'] and not flags(31,100)['le_30']
    assert flags(35,100)['le_35'] and not flags(36,100)['le_35']
    assert flags(40,100)['le_40'] and not flags(41,100)['le_40']
    assert flags(45,100)['le_45'] and not flags(46,100)['le_45']
    record=dict(status='passed',official_first_path_pairs=len(pairs),
        independent_linear_DP_pairs=87,exhaustive_small_reference_queries=36,
        exact_boundary_tests=8,input_order='test first, train second',
        biopython=bio_version,parasail=parasail.__version__,
        code_sha256={n:digest(HERE/n) for n in ['alignment.py','firstpath.c','check_alignment.py']},
        note='CPU software correctness diagnostic; no model inference or scientific test results.')
    (OUT/'alignment_check.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
