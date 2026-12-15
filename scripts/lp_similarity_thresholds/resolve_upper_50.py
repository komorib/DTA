"""Complete the >45% test labels up to and including 50% using the frozen LP reference."""
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import tempfile
from pathlib import Path

import numpy as np
import psutil
from Bio import Align, __version__ as bio_version
from Bio.Align import substitution_matrices

from alignment import AlignmentEngine, TrainingReference, compile_kernel, counts, digest, sanitize
from check_results import official_path, require
from resolve_interval_boundary import ROOT, verified

DEST = ROOT / "results/lp_pdbbind_disjoint_intervals_to_50_20261215"


def resolve(item):
    query, (witness, matches, length) = item
    # The archived alignment is a genuine lower bound, not necessarily the maximum.
    common = np.minimum(reference.counts, counts(query)).sum(axis=1)
    lengths = np.maximum(reference.lengths, len(query))
    candidates = np.flatnonzero(common * length > matches * lengths)
    encoded = engine.encode(query)
    profile = engine.profile(query)
    examined = 0
    for i in candidates:
        if common[i] * length <= matches * lengths[i]:
            continue
        target = reference.sequences[i]
        # The original SIMD certificate proves every alignment is <=30%,
        # so a pruned pair cannot improve the existing >45% witness.
        if engine.bound_score(profile, query, target) <= 0:
            continue
        pair = engine.exact(query, target, encoded, reference.encoded[i])
        examined += 1
        if pair["matches"] * length > matches * pair["length"]:
            witness, matches, length = reference.ids[i], pair["matches"], pair["length"]
        if 2 * matches > length:
            break
    # A strict >50% witness ends the search. Otherwise the maximum is exact.
    included = 2 * matches <= length
    _, m, n = official_path(aligner, matrix, query, train_sequences[witness])
    require((m, n) == (matches, length), "Bio.Align first path differs")
    return dict(sequence_sha256=hashlib.sha256(query.encode("ascii")).hexdigest(),
                le_50=included, max_identity_exact=matches/length if included else None,
                witness_train_pdb_id=witness, witness_matches=matches,
                witness_alignment_length=length, official_pairs_checked=examined)


def main():
    global engine, reference, matrix, aligner, train_sequences
    protocol = json.loads(verified("protocol.json").read_bytes())
    require(bio_version == protocol["biopython"], "Bio.Align version changed")
    for name in ("alignment.py", "firstpath.c"):
        require(digest(Path(__file__).with_name(name)) == protocol["code_sha256"][name],
                "alignment implementation changed")
    source = ROOT / "data/LP_PDBBind.csv"
    train = ROOT / "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/train_manifest.json"
    for path in (source, train):
        require(digest(path) == protocol["inputs"][str(path.relative_to(ROOT))], "LP source changed")
    with source.open(encoding="utf-8", newline="") as handle:
        sequences = {row["Unnamed: 0"]: sanitize(row["seq"]) for row in csv.DictReader(handle)}
    train_ids = sorted(row["lmdb_key"][:-8] for row in json.loads(train.read_bytes())["samples"])
    train_sequences = {pid: sequences[pid] for pid in train_ids}
    reps = {}
    for pid, sequence in train_sequences.items():
        reps.setdefault(sequence, pid)
    require(len(train_sequences) == 11037 and len(reps) == 7493, "actual train population changed")
    pending = {}
    with verified("test_similarity_labels.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["le_45"] == "True":
                require(float(row["identity_upper_bound"]) < .45, "unexpected exact 45% boundary")
                continue
            matches, length = int(row["witness_matches"]), int(row["witness_alignment_length"])
            require(100 * matches > 45 * length, "expected an above-45% witness")
            if 2 * matches > length:
                continue
            query = sequences[row["pdb_id"]]
            require(hashlib.sha256(query.encode("ascii")).hexdigest() == row["sequence_sha256"],
                    "archived sequence differs")
            initial = (row["witness_train_pdb_id"], matches, length)
            require(pending.setdefault(query, initial) == initial, "inconsistent witness")
    require(len(pending) == 155, "unexpected unresolved query set")
    matrix = substitution_matrices.load("BLOSUM62")
    aligner = Align.PairwiseAligner(mode="global", open_gap_score=-10., extend_gap_score=-.5)
    aligner.substitution_matrix = matrix
    DEST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lp_upper_50_") as runtime:
        engine = AlignmentEngine(compile_kernel(runtime))
        reference = TrainingReference(sorted((pid, s) for s, pid in reps.items()), engine)
        cores = len(os.sched_getaffinity(0))
        workers = max(1, math.floor(cores * (1 - psutil.cpu_percent(interval=.5)/100)))
        os.nice(5)
        print("Checking %d queries with %d CPU workers" % (len(pending), workers), flush=True)
        todo = sorted(pending.items(), key=lambda x: (-len(x[0]), x[0]))
        results = []
        with mp.get_context("fork").Pool(workers) as pool:
            for row in pool.imap_unordered(resolve, todo):
                results.append(row)
                if len(results) % 25 == 0:
                    print("Checked %d/%d" % (len(results), len(todo)), flush=True)
    results.sort(key=lambda r: r["sequence_sha256"])
    path = DEST / "boundary_50.csv"
    with path.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    path.with_suffix(".tmp").replace(path)
    print("Unique queries included:", sum(r["le_50"] for r in results), "SHA256:", digest(path))


if __name__ == "__main__":
    main()
