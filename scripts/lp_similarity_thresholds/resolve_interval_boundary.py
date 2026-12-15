"""Resolve strict <30% vs exact 30% for the archived, inclusive LP labels."""
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil
from Bio import __version__ as bio_version

from alignment import AlignmentEngine, TrainingReference, compile_kernel, counts, digest, sanitize

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/lp_pdbbind_similarity_thresholds_20_45_20261214"
OUT = ROOT / "results/lp_pdbbind_disjoint_intervals_20261215"
MANIFEST_SHA = "2d2395064ffd77aa0915bb91fb757f4d95e75f89686119c6ecebdf5cacdce6dc"


def verified(name):
    path = SOURCE / name
    manifest = SOURCE / "MANIFEST.json"
    if digest(manifest) != MANIFEST_SHA or digest(path) != json.loads(
            manifest.read_bytes())["files"][name]["sha256"]:
        raise ValueError("Archived input changed: " + name)
    return path


def resolve(query):
    # A 30% match requires both a composition bound >=.30 and a maximum
    # global score max_A(10*M - 3*L) >= 0. Equality must survive BOTH filters.
    common = np.minimum(reference.counts, counts(query)).sum(axis=1)
    indices = np.flatnonzero(10 * common >= 3 * np.maximum(len(query), reference.lengths))
    encoded, profile = engine.encode(query), engine.profile(query)
    exact = 0
    witness, matches, length = "", "", ""
    for i in indices:
        target = reference.sequences[i]
        if engine.bound_score(profile, query, target) < 0:
            continue
        value = engine.exact(query, target, encoded, reference.encoded[i])
        exact += 1
        score = 10 * value["matches"] - 3 * value["length"]
        if score > 0:
            raise ValueError("Original <=30% certificate contradicted")
        if score == 0:
            witness, matches, length = reference.ids[i], value["matches"], value["length"]
            break
    return dict(sequence_sha256=hashlib.sha256(query.encode("ascii")).hexdigest(),
                equals_30=bool(witness), witness_train_pdb_id=witness, witness_matches=matches,
                witness_alignment_length=length, official_pairs_checked=exact)


def main():
    global reference, engine
    protocol = json.loads(verified("protocol.json").read_bytes())
    for name in ("alignment.py", "firstpath.c"):
        if digest(Path(__file__).with_name(name)) != protocol["code_sha256"][name]:
            raise ValueError("Prior alignment implementation changed")
    source = ROOT / "data/LP_PDBBind.csv"
    train = ROOT / "data/PDBbind_chain_esm_residue_DTA/lp_pdbbind/train_manifest.json"
    for path in (source, train):
        if digest(path) != protocol["inputs"][str(path.relative_to(ROOT))]:
            raise ValueError("Training reference changed")
    if bio_version != protocol["biopython"]:
        raise ValueError("Use the archived Bio.Align convention")
    with source.open(encoding="utf-8", newline="") as f:
        sequences = {row["Unnamed: 0"]: sanitize(row["seq"]) for row in csv.DictReader(f)}
    train_ids = sorted(row["lmdb_key"][:-8] for row in json.loads(train.read_bytes())["samples"])
    reps = {}
    for pid in train_ids:
        reps.setdefault(sequences[pid], pid)
    if len(train_ids) != 11037 or len(reps) != 7493:
        raise ValueError("Training coverage differs")
    with verified("test_similarity_labels.csv").open(encoding="utf-8", newline="") as f:
        uncertain = [r for r in csv.DictReader(f) if not r["max_identity_exact"]
                     and float(r["identity_upper_bound"]) == .30 and float(r["identity_lower_bound"]) < .30]
    queries = {sequences[row["pdb_id"]] for row in uncertain}
    if len(uncertain) != 250 or len(queries) != 151:
        raise ValueError("Unexpected unresolved set")
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="lp_interval_") as runtime:
        engine = AlignmentEngine(compile_kernel(runtime))
        reference = TrainingReference(sorted((pid, seq) for seq, pid in reps.items()), engine)
        cores = len(os.sched_getaffinity(0))
        workers = max(1, min(cores, math.floor(cores * (1 - psutil.cpu_percent(interval=.5) / 100))))
        os.nice(5)
        print("Resolving %d queries (%d PDBs), %d CPU workers" % (len(queries), len(uncertain), workers), flush=True)
        results = []
        with mp.get_context("fork").Pool(workers) as pool:
            for row in pool.imap_unordered(resolve, sorted(queries, key=lambda q: (-len(q), q))):
                results.append(row)
                if len(results) % 25 == 0 or len(results) == len(queries):
                    print("%d/%d queries, elapsed %.1fs" % (len(results), len(queries), time.monotonic()-started), flush=True)
    results.sort(key=lambda r: r["sequence_sha256"])
    if {r["sequence_sha256"] for r in results} != {r["sequence_sha256"] for r in uncertain}:
        raise ValueError("Boundary query set mismatch")
    with (OUT / "boundary_30.csv.tmp").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    (OUT / "boundary_30.csv.tmp").replace(OUT / "boundary_30.csv")
    print("New equality witnesses:", sum(r["equals_30"] for r in results), flush=True)


if __name__ == "__main__":
    main()
