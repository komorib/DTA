"""Exact LP global identities and safe certificates for four threshold labels.

All calls keep test as sequence 1 and train as sequence 2. Optimal-score
alignment ties can change identity when these inputs are exchanged.
"""
import ctypes
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import parasail
from Bio.Align import substitution_matrices

ALPHABET = 'ARNDCQEGHILKMFPSTWYVBZX*'
THRESHOLDS = (30, 35, 40, 45)
HERE = Path(__file__).resolve().parent


def sanitize(sequence):
    # Same normalization as the official cross-category global-identity code.
    return ''.join(c if c in ALPHABET else 'X' for c in str(sequence).replace(':', ''))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def compile_kernel(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = HERE/'firstpath.c'
    target = directory/('firstpath_'+digest(source)[:20]+'.so')
    if not target.exists():
        partial = target.with_suffix('.so.partial')
        subprocess.run(['gcc', '-std=c99', '-O3', '-shared', '-fPIC',
                        str(source), '-o', str(partial)], check=True)
        partial.replace(target)
    return target


class AlignmentEngine:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        self.kernel = self.library.firstpath
        self.kernel.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        self.kernel.restype = ctypes.c_int
        matrix = substitution_matrices.load('BLOSUM62')
        self.matrix = np.asarray([[int(2*matrix[a,b]) for b in ALPHABET]
                                 for a in ALPHABET], dtype=np.int32)
        self.translation = bytes([ALPHABET.index(chr(i)) if chr(i) in ALPHABET else 255
                                  for i in range(256)])
        # max_A(10*matches(A)-3*length(A)) over every global alignment A.
        # A nonpositive optimum proves identity(A)<=.30 for EVERY alignment,
        # including the official BLOSUM62 first optimal path.
        self.bound_matrix = parasail.matrix_create(ALPHABET, 7, -3)

    def encode(self, sequence):
        encoded = sequence.encode('ascii').translate(self.translation)
        if not encoded or 255 in encoded:
            raise ValueError('Empty or unnormalized sequence')
        return encoded

    def exact(self, query, target, encoded_query=None, encoded_target=None):
        if len(query)+len(target) >= 65536:
            raise ValueError('Sequence pair exceeds the packed-statistics kernel limit')
        a = encoded_query if encoded_query is not None else self.encode(query)
        b = encoded_target if encoded_target is not None else self.encode(target)
        output = np.zeros(3, dtype=np.int32)
        result = self.kernel(ctypes.c_char_p(a), len(a), ctypes.c_char_p(b), len(b),
            self.matrix.ctypes.data, len(ALPHABET), output.ctypes.data)
        if result != 0:
            raise MemoryError('Global alignment kernel allocation failed')
        return dict(score=float(output[0])/2, matches=int(output[1]), length=int(output[2]))

    def profile(self, query):
        return parasail.profile_create_16(query, self.bound_matrix)

    def bound_score(self, profile, query, target):
        result = parasail.nw_scan_profile_16(profile, target, 3, 3)
        if result.saturated:
            result = parasail.nw_scan_32(query, target, 3, 3, self.bound_matrix)
        if result.saturated:
            raise ValueError('Threshold-certificate alignment saturated')
        return int(result.score)


def counts(sequence):
    return np.fromiter((sequence.count(c) for c in ALPHABET), dtype=np.int32)


def flags(matches, length):
    return {'le_'+str(t): int(matches)*100 <= t*int(length) for t in THRESHOLDS}


class TrainingReference:
    def __init__(self, entries, engine):
        # entries: sorted representatives of unique normalized train sequences.
        self.ids = [p for p,s in entries]
        self.sequences = [s for p,s in entries]
        self.index = {s:i for i,s in enumerate(self.sequences)}
        self.by_id = {p:i for i,p in enumerate(self.ids)}
        self.lengths = np.array([len(s) for s in self.sequences], dtype=np.int32)
        self.counts = np.stack([counts(s) for s in self.sequences])
        self.encoded = [engine.encode(s) for s in self.sequences]


def classify(query, reference, engine, preferred=()):
    """Certify all four labels; never report a bound as an exact maximum.

    Pairs whose unrestricted maximum identity is <=.30 need no BLOSUM62
    traceback. A BLOSUM62 witness >.45 excludes all four subsets immediately.
    Neither optimization changes any of the four requested labels.
    """
    exact_index = reference.index.get(query)
    if exact_index is not None:
        return dict(identity_lower_bound=1., identity_upper_bound=1.,
            max_identity_exact=1., similarity_status='exact_identical_training_sequence',
            witness_train_pdb_id=reference.ids[exact_index], witness_matches=len(query),
            witness_alignment_length=len(query), official_alignments=0,
            threshold_bound_alignments=0, length_composition_pruned=0,
            threshold_bound_pruned=0, **flags(1,1))
    common = np.minimum(reference.counts, counts(query)).sum(axis=1)
    max_lengths = np.maximum(reference.lengths, len(query))
    order = np.argsort(-common/max_lengths, kind='stable').tolist()
    first = list(dict.fromkeys(reference.by_id[p] for p in preferred if p in reference.by_id))
    if first:
        first_set=set(first)
        order=first+[i for i in order if i not in first_set]
    encoded_query = engine.encode(query)
    profile = engine.profile(query)
    bm, bl, witness = 0, 1, ''
    n_exact, n_bound, n_composition, n_bound_pruned = 0, 0, 0, 0
    for index in order:
        # Every alignment identity <= AA multiset intersection / max length.
        # Prune only <=max(observed identity,.30), with integer arithmetic.
        if bm*100 >= 30*bl:
            pruned = int(common[index])*bl <= bm*int(max_lengths[index])
        else:
            pruned = int(common[index])*100 <= 30*int(max_lengths[index])
        if pruned:
            n_composition += 1
            continue
        target=reference.sequences[index]
        # Preferred existing witnesses affect ordering only, never the labels.
        if index not in first:
            n_bound += 1
            if engine.bound_score(profile, query, target) <= 0:
                n_bound_pruned += 1
                continue
        value=engine.exact(query,target,encoded_query,reference.encoded[index])
        n_exact += 1
        if value['matches']*bl > bm*value['length']:
            bm,bl,witness=value['matches'],value['length'],reference.ids[index]
        if bm*100 > 45*bl:
            return dict(identity_lower_bound=bm/bl, identity_upper_bound=1.,
                max_identity_exact=None, similarity_status='certified_above_45',
                witness_train_pdb_id=witness, witness_matches=bm,
                witness_alignment_length=bl, official_alignments=n_exact,
                threshold_bound_alignments=n_bound, length_composition_pruned=n_composition,
                threshold_bound_pruned=n_bound_pruned, **flags(bm,bl))
    # Skipped pairs are <=.30 or <=the current best. Thus a best >=.30 is
    # the exact maximum; otherwise .30 is a proven upper bound on the maximum.
    is_exact = bm*100 >= 30*bl
    result_flags=flags(bm,bl) if is_exact else {f'le_{t}':True for t in THRESHOLDS}
    return dict(identity_lower_bound=bm/bl, identity_upper_bound=bm/bl if is_exact else .30,
        max_identity_exact=bm/bl if is_exact else None,
        similarity_status='exact_maximum' if is_exact else 'certified_at_most_30',
        witness_train_pdb_id=witness, witness_matches=bm,
        witness_alignment_length=bl, official_alignments=n_exact,
        threshold_bound_alignments=n_bound, length_composition_pruned=n_composition,
        threshold_bound_pruned=n_bound_pruned, **result_flags)
