#!/usr/bin/env python3
"""Small CPU correctness check of the added 20/25% classification only."""

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import parasail
from Bio import Align, __version__ as BIO_VERSION
from Bio.Align import substitution_matrices

from alignment import TrainingReference, compile_kernel, digest, sanitize
from extend_lower_thresholds import LowerThresholdEngine, classify_lower, lower_flags


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results/lp_pdbbind_similarity_thresholds_20_45_20261214"


def oracle(aligner, query, target):
    value = aligner.align(query, target)[0]
    matches = length = 0
    for (a, b), (c, d) in zip(value.path, value.path[1:]):
        length += max(c - a, d - b)
        if c > a and d > b:
            assert c - a == d - b
            matches += sum(x == y for x, y in zip(query[a:c], target[b:d]))
    return dict(score=float(value.score), matches=matches, length=length)


def linear_oracle(query, target):
    # Independent O(n*m) reference: every gap column costs exactly one.
    previous = [-j for j in range(len(target) + 1)]
    for index, a in enumerate(query, 1):
        current = [-index]
        for j, b in enumerate(target, 1):
            current.append(max(previous[j - 1] + (4 if a == b else -1),
                               previous[j] - 1, current[-1] - 1))
        previous = current
    return previous[-1]


def check_classification(query, entries, reference, engine, aligner, preferred=()):
    values = [oracle(aligner, query, target) for _, target in entries]
    best = max(values, key=lambda row: row["matches"] / row["length"])
    true_max = best["matches"] / best["length"]
    actual = classify_lower(query, reference, engine, preferred)
    expected = lower_flags(best["matches"], best["length"])
    assert all(actual[name] == flag for name, flag in expected.items()), (query, actual, expected)
    assert actual["identity_lower_bound"] <= true_max + 1e-15
    assert actual["identity_upper_bound"] >= true_max - 1e-15
    if actual["max_identity_exact"] is not None:
        assert math.isclose(actual["max_identity_exact"], true_max, rel_tol=0, abs_tol=1e-15)
    witness = actual["witness_train_pdb_id"]
    if witness:
        index = next(i for i, (name, _) in enumerate(entries) if name == witness)
        assert actual["witness_matches"] == values[index]["matches"]
        assert actual["witness_alignment_length"] == values[index]["length"]
    else:
        assert actual["identity_lower_bound"] == 0 and all(expected.values())
    return actual


def main():
    try:
        os.nice(5)
    except OSError:
        pass
    assert BIO_VERSION == "1.79", "Use the pinned first-optimal-path oracle version"
    OUT.mkdir(parents=True, exist_ok=True)
    engine = LowerThresholdEngine(compile_kernel(OUT / "runtime"))
    aligner = Align.PairwiseAligner(mode="global", open_gap_score=-10.0, extend_gap_score=-0.5)
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    pairs = [("A", "A"), ("A", "C"), ("AC", "CA"), ("A", "AAA"), ("AAA", "A"),
             ("XAX", "XXX"), ("ACD", "TTACDTT"), ("ACACAC", "CACACA"),
             ("NTYYNNPEFHHTYVLWVEMMKNWEAE", "YKGLCNRKYMSEQGDPIIFLEIWVNQDISP")]
    rng = np.random.default_rng(20261214)
    alphabet = "ARNDCQEGHILKMFPSTWYVBZX*"
    for index in range(40):
        letters = "ACDX" if index < 20 else alphabet
        pairs.append(("".join(rng.choice(list(letters), int(rng.integers(1,65)))),
                      "".join(rng.choice(list(letters), int(rng.integers(1,65))))))
    short_count = len(pairs)
    source = pd.read_csv(ROOT / "data/LP_PDBBind.csv", usecols=["seq"])
    sequences = sorted({sanitize(sequence) for sequence in source.seq if isinstance(sequence, str)})
    short = [sequence for sequence in sequences if len(sequence) <= 900]
    for _ in range(16):
        a, b = rng.choice(short, 2, replace=False)
        pairs.append((str(a), str(b)))
    for query, target in pairs:
        expected = oracle(aligner, query, target)
        assert engine.exact(query, target) == expected
        bound = engine.bound_score(engine.profile(query), query, target)
        independent = parasail.nw_scan_32(query, target, 1, 1, engine.bound_matrix)
        assert not independent.saturated and bound == independent.score
        assert bound >= 5 * expected["matches"] - expected["length"]
        if bound <= 0:
            assert 100 * expected["matches"] <= 20 * expected["length"]
    for query, target in pairs[:short_count]:
        assert engine.bound_score(engine.profile(query), query, target) == linear_oracle(query, target)
    # A/C has zero BLOSUM62 substitution score: these full-length alignments
    # have exactly m/20 identity, including the equality boundaries.
    boundary_entries = [("train_A20", "A" * 20)]
    boundary_reference = TrainingReference(boundary_entries, engine)
    statuses = set()
    for matches in (0, 3, 4, 5, 6, 20):
        query = "A" * matches + "C" * (20 - matches)
        expected = oracle(aligner, query, "A" * 20)
        assert expected["matches"] == matches and expected["length"] == 20
        actual = check_classification(query, boundary_entries, boundary_reference, engine, aligner)
        assert actual["le_20"] == (matches <= 4)
        assert actual["le_25"] == (matches <= 5)
        statuses.add(actual["similarity_status"])
    entries = list({target: ("train_%02d" % index, target)
                    for index, (_, target) in enumerate(pairs[:15])}.values())
    reference = TrainingReference(entries, engine)
    for query, _ in pairs[:24]:
        check_classification(query, entries, reference, engine, aligner)
        check_classification(query, entries, reference, engine, aligner,
                             preferred=[name for name, _ in reversed(entries[:3])])
    for cutoff in (20, 25):
        assert lower_flags(cutoff, 100)["le_%d" % cutoff]
        assert not lower_flags(cutoff + 1, 100)["le_%d" % cutoff]
        assert lower_flags(cutoff * 3, 300)["le_%d" % cutoff]
    record = dict(
        status="passed", diagnostic="CPU software correctness only; no model inference or scientific experiment",
        official_first_path_pairs=len(pairs), independent_linear_DP_pairs=short_count,
        boundary_classification_queries=6, exact_integer_boundary_checks=6,
        exhaustive_small_reference_queries=48, small_reference_unique_sequences=len(entries),
        observed_boundary_statuses=sorted(statuses), biopython=BIO_VERSION, parasail=parasail.__version__,
        certificate="global max_A(5*matches-aligned_length)<=0 proves every identity<=20%; equality retained",
        input_order="test first, train second",
        code_sha256={name: digest(HERE / name) for name in
                     ("extend_lower_thresholds.py", "alignment.py", "firstpath.c", "check_lower_alignment.py")},
    )
    temporary = OUT / "lower_alignment_check.json.partial"
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(OUT / "lower_alignment_check.json")
    print(json.dumps(record, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return record


if __name__ == "__main__":
    main()
