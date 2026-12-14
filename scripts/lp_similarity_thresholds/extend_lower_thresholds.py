#!/usr/bin/env python3
"""Add certified <=20/25 labels without changing the sealed four old labels."""

import concurrent.futures
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import parasail
import psutil

from alignment import (
    ALPHABET, HERE, AlignmentEngine, TrainingReference, compile_kernel, counts,
    digest, sanitize,
)
from build_results import (
    LABEL_COLUMNS, OUT as ORIGINAL, ROOT, file_identity, load_fixed_inputs,
    read_json, require, validate_labels,
)


OUT = ROOT / "results/lp_pdbbind_similarity_thresholds_20_45_20261214"
THRESHOLDS = (20, 25, 30, 35, 40, 45)
LOWER_THRESHOLDS = (20, 25)
COLUMNS = LABEL_COLUMNS[:10] + ("le_20", "le_25") + LABEL_COLUMNS[10:]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class LowerThresholdEngine(AlignmentEngine):
    """Same official affine kernel; safe SIMD certificate for identity <=.20."""

    def __init__(self, library):
        super().__init__(library)
        # An alignment scores 4*M - (L-M) = 5*M-L. If its maximum is <=0,
        # every alignment has M/L<=.20, including the official BLOSUM62 path.
        self.bound_matrix = parasail.matrix_create(ALPHABET, 4, -1)

    def bound_score(self, profile, query, target):
        result = parasail.nw_scan_profile_16(profile, target, 1, 1)
        if result.saturated:
            result = parasail.nw_scan_32(query, target, 1, 1, self.bound_matrix)
        require(not result.saturated, "20 percent certificate saturated")
        return int(result.score)


def lower_flags(matches, length):
    return {"le_%d" % t: int(matches) * 100 <= t * int(length) for t in LOWER_THRESHOLDS}


def classify_lower(query, reference, engine, preferred=()):
    """Determine the two new labels exactly; bounds need not be exact maxima."""
    exact_index = reference.index.get(query)
    if exact_index is not None:
        return dict(identity_lower_bound=1., identity_upper_bound=1., max_identity_exact=1.,
                    similarity_status="exact_identical_training_sequence",
                    witness_train_pdb_id=reference.ids[exact_index], witness_matches=len(query),
                    witness_alignment_length=len(query), official_alignments=0,
                    threshold_bound_alignments=0, length_composition_pruned=0,
                    threshold_bound_pruned=0, **lower_flags(1, 1))
    common = np.minimum(reference.counts, counts(query)).sum(axis=1)
    max_lengths = np.maximum(reference.lengths, len(query))
    order = np.argsort(-common / max_lengths, kind="stable").tolist()
    first = list(dict.fromkeys(reference.by_id[p] for p in preferred if p in reference.by_id))
    first_set = set(first)
    order = first + [i for i in order if i not in first_set]
    encoded_query = engine.encode(query)
    profile = engine.profile(query)
    bm, bl, witness = 0, 1, ""
    n_exact, n_bound, n_composition, n_bound_pruned = 0, 0, 0, 0
    for index in order:
        if bm * 100 >= 20 * bl:
            pruned = int(common[index]) * bl <= bm * int(max_lengths[index])
        else:
            pruned = int(common[index]) * 100 <= 20 * int(max_lengths[index])
        if pruned:
            n_composition += 1
            continue
        target = reference.sequences[index]
        if index not in first_set:
            n_bound += 1
            if engine.bound_score(profile, query, target) <= 0:
                n_bound_pruned += 1
                continue
        value = engine.exact(query, target, encoded_query, reference.encoded[index])
        n_exact += 1
        if value["matches"] * bl > bm * value["length"]:
            bm, bl, witness = value["matches"], value["length"], reference.ids[index]
        if bm * 100 > 25 * bl:
            return dict(identity_lower_bound=bm / bl, identity_upper_bound=1., max_identity_exact=None,
                        similarity_status="certified_above_25", witness_train_pdb_id=witness,
                        witness_matches=bm, witness_alignment_length=bl, official_alignments=n_exact,
                        threshold_bound_alignments=n_bound, length_composition_pruned=n_composition,
                        threshold_bound_pruned=n_bound_pruned, **lower_flags(bm, bl))
    is_exact = bm * 100 >= 20 * bl
    return dict(identity_lower_bound=bm / bl, identity_upper_bound=bm / bl if is_exact else .20,
                max_identity_exact=bm / bl if is_exact else None,
                similarity_status="extended_exact_maximum" if is_exact else "certified_at_most_20",
                witness_train_pdb_id=witness, witness_matches=bm, witness_alignment_length=bl,
                official_alignments=n_exact, threshold_bound_alignments=n_bound,
                length_composition_pruned=n_composition, threshold_bound_pruned=n_bound_pruned,
                **(lower_flags(bm, bl) if is_exact else {"le_20": True, "le_25": True}))


def reusable_flags(row):
    result = {}
    for threshold in LOWER_THRESHOLDS:
        if row["identity_upper_bound"] <= threshold / 100:
            result["le_%d" % threshold] = True
        elif row["identity_lower_bound"] > threshold / 100:
            result["le_%d" % threshold] = False
        else:
            return None
    return result


def merge_result(old, result):
    """Intersect new certificates with the old ones; keep an attaining witness."""
    row = dict(old)
    lower = max(old["identity_lower_bound"], result["identity_lower_bound"])
    upper = min(old["identity_upper_bound"], result["identity_upper_bound"])
    require(lower <= upper, "new and old similarity certificates contradict")
    if result["identity_lower_bound"] >= old["identity_lower_bound"]:
        for name in ("witness_train_pdb_id", "witness_matches", "witness_alignment_length"):
            row[name] = result[name]
    exact = result["max_identity_exact"]
    if exact is not None:
        require(lower <= exact <= upper, "new exact identity outside old interval")
        lower = upper = exact
        row["max_identity_exact"] = exact
    row.update(identity_lower_bound=lower, identity_upper_bound=upper,
               similarity_status=result["similarity_status"],
               **{name: result[name] for name in ("le_20", "le_25")})
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    check = read_json(OUT / "lower_alignment_check.json")
    require(check["status"] == "passed", "lower-threshold alignment validation has not passed")
    for filename, expected in check["code_sha256"].items():
        require(digest(HERE / filename) == expected, "validated code changed: " + filename)
    inputs = load_fixed_inputs()
    labels, old_metadata = validate_labels(inputs)
    require(read_json(ORIGINAL / "final_validation.json")["status"] == "passed", "original audit incomplete")
    source_identities = {name: file_identity(ORIGINAL / name) for name in
                         ("test_similarity_labels.csv", "protocol.json", "label_complete.json", "final_validation.json")}
    signature = dict(thresholds_pct=list(THRESHOLDS), source_labels=source_identities,
                     frozen_inputs=inputs["identities"],
                     code_sha256={name: digest(HERE / name) for name in
                                  ("alignment.py", "firstpath.c", "extend_lower_thresholds.py")},
                     lower_alignment_check=file_identity(OUT / "lower_alignment_check.json"))
    signature_hash = hashlib.sha256(json.dumps(signature, sort_keys=True).encode("utf-8")).hexdigest()
    identity_path = OUT / "label_run_identity.json"
    if identity_path.exists():
        require(read_json(identity_path) == signature, "resume input/code identity changed")
    else:
        write(identity_path, signature)
    protocol = dict(old_metadata["protocol.json"])
    protocol.update(threshold_percent=list(THRESHOLDS), labels="Six cumulative exact membership labels relative to the same Full actual train 11037.",
                    exact_computation="Reuse sealed 30/35/40/45 labels and existing bounds. For unresolved 20/25 labels, AA-composition upper bounds and SIMD max_A(5*matches-aligned_length)<=0 certify <=20%; other pairs use the unchanged official first-path C kernel. A witness >25% can exclude both new subsets. No bound is reported as an exact continuous maximum.",
                    bound_output="Continuous exact max only when proven exact; bounds may remain open. All six membership flags are exact.",
                    code_sha256=signature["code_sha256"], original_four_threshold_sources=source_identities,
                    lower_alignment_check=signature["lower_alignment_check"], added_threshold_percent=[20, 25])
    write(OUT / "protocol.json", protocol)
    audit = dict(old_metadata["input_audit.json"], added_threshold_percent=[20, 25],
                 original_four_threshold_sources=source_identities, lower_signature_sha256=signature_hash,
                 inputs=inputs["identities"], original_four_threshold_labels_unchanged=True)
    write(OUT / "input_audit.json", audit)
    query_groups = defaultdict(list)
    for pid in sorted(labels):
        sequence = sanitize(inputs["source"][pid]["seq"])
        require(hashlib.sha256(sequence.encode("ascii")).hexdigest() == labels[pid]["sequence_sha256"],
                "old query sequence differs")
        query_groups[sequence].append(pid)
    representatives, train_sequences = {}, {}
    for pid in sorted(inputs["train_ids"]):
        sequence = sanitize(inputs["source"][pid]["seq"])
        train_sequences[pid] = sequence
        representatives.setdefault(sequence, pid)
    entries = sorted((pid, sequence) for sequence, pid in representatives.items())
    require(len(entries) == 7493 and len(query_groups) == 2633, "sequence reference count differs")
    results, todo = {}, []
    shared_fields = COLUMNS[1:10] + ("le_30", "le_35", "le_40", "le_45")
    for query, ids in query_groups.items():
        old = labels[ids[0]]
        require(all(all(labels[pid][field] == old[field] for field in shared_fields) for pid in ids),
                "same-sequence old certificates differ")
        flags = reusable_flags(old)
        if flags is not None:
            results[query] = dict(origin="old_certificate", row=dict(old, **flags))
        else:
            require(old["le_30"], "a new lower label is unresolved outside the old <=30 subset")
            todo.append(query)
    engine = LowerThresholdEngine(compile_kernel(OUT / "runtime"))
    reference = TrainingReference(entries, engine)
    shards = OUT / "label_shards"
    shards.mkdir(exist_ok=True)
    started = time.monotonic()
    reused = len(results)
    print(json.dumps(dict(reused_unique_queries=reused, unresolved_unique_queries=len(todo),
                          total_unique_queries=len(query_groups))), flush=True)
    try:
        os.nice(5)
    except OSError:
        pass

    def one(query):
        qhash = hashlib.sha256(query.encode("ascii")).hexdigest()
        path = shards / (qhash + ".json")
        if path.exists():
            result = read_json(path)
            require(result["signature_sha256"] == signature_hash and result["query_sha256"] == qhash,
                    "cached lower-label signature differs")
        else:
            old = labels[query_groups[query][0]]
            witness = old["witness_train_pdb_id"]
            preferred = [representatives[train_sequences[witness]]] if witness else []
            result = classify_lower(query, reference, engine, preferred)
            result.update(signature_sha256=signature_hash, query_sha256=qhash)
            write(path, result)
        return query, result

    cores = len(os.sched_getaffinity(0))
    process = psutil.Process()
    host = psutil.cpu_percent(interval=.3)
    process.cpu_percent(None)
    capacity = max(1, min(cores, int(math.floor(cores * (1 - host / 100)))))
    last_probe = time.monotonic()
    last_log, worker_max = 0., 1
    iterator = iter(sorted(todo, key=lambda query: (len(query), query)))
    exhausted, pending = False, {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=cores) as pool:
        while pending or not exhausted:
            if time.monotonic() - last_probe >= 2:
                host = psutil.cpu_percent(None)
                own = process.cpu_percent(None) / 100
                capacity = max(1, min(cores, int(math.floor(cores * (1 - host / 100) + own))))
                last_probe = time.monotonic()
            worker_max = max(worker_max, capacity)
            while len(pending) < capacity and not exhausted:
                query = next(iterator, None)
                if query is None:
                    exhausted = True
                    break
                pending[pool.submit(one, query)] = query
            if pending:
                done, _ = concurrent.futures.wait(pending, timeout=2, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    pending.pop(future)
                    query, result = future.result()
                    row = merge_result(labels[query_groups[query][0]], result)
                    results[query] = dict(origin="lower_threshold_computation", row=row, computation=result)
            now = time.monotonic()
            if now - last_log >= 30 or len(results) == len(query_groups):
                progress = dict(completed_unique_queries=len(results), total_unique_queries=len(query_groups),
                                reused_unique_queries=reused, completed_new_queries=len(results) - reused,
                                active=len(pending), adaptive_worker_capacity=capacity,
                                host_cpu_percent=host, elapsed_seconds=now - started)
                write(OUT / "progress.json", progress)
                print(json.dumps(progress), flush=True)
                last_log = now
    rows = []
    for query, ids in query_groups.items():
        certificate = results[query]["row"]
        for pid in ids:
            row = dict(certificate, pdb_id=pid, prediction_available=labels[pid]["prediction_available"],
                       prediction_exclusion_reason=labels[pid]["prediction_exclusion_reason"])
            flags = [row["le_%d" % t] for t in THRESHOLDS]
            require(flags == sorted(flags), "six labels are not nested: " + pid)
            for threshold, flag in zip(THRESHOLDS, flags):
                require(row["identity_upper_bound"] <= threshold / 100 if flag
                        else row["identity_lower_bound"] > threshold / 100, "uncertified label: " + pid)
                if not flag:
                    require(row["witness_matches"] * 100 > threshold * row["witness_alignment_length"],
                            "false label has no strict integer witness: " + pid)
            require(all(row["le_%d" % t] == labels[pid]["le_%d" % t] for t in (30, 35, 40, 45)),
                    "old threshold changed: " + pid)
            rows.append(row)
    frame = pd.DataFrame(rows).sort_values("pdb_id")
    for field in ("witness_matches", "witness_alignment_length"):
        frame[field] = pd.array(frame[field], dtype="Int64")
    label_path = OUT / "test_similarity_labels.csv"
    partial = OUT / "test_similarity_labels.csv.partial"
    # Use shortest round-trip decimals: formatting .20 with 17 digits would
    # serialize it above the exact decimal threshold (0.20000000000000001).
    frame[list(COLUMNS)].to_csv(partial, index=False)
    partial.replace(label_path)
    for name, identity in inputs["identities"].items():
        require(digest(Path(identity["path"])) == identity["sha256"], "frozen input changed: " + name)
    for name, identity in source_identities.items():
        require(digest(ORIGINAL / name) == identity["sha256"], "old output changed: " + name)
    computed = [value["computation"] for value in results.values() if value["origin"] == "lower_threshold_computation"]
    complete = dict(status="passed", thresholds_pct=list(THRESHOLDS), labels_sha256=digest(label_path),
                    raw_test=4860, model_test=4751, unique_query_sequences=2633, unique_train_sequences=7493,
                    reused_unique_queries=reused, computed_unique_queries=len(computed),
                    signature_sha256=signature_hash, wall_seconds=time.monotonic() - started,
                    maximum_adaptive_worker_capacity=worker_max, membership_certificates_exact=True,
                    original_four_threshold_labels_unchanged=True, inputs_unchanged=True,
                    threshold_counts={str(t): int(frame["le_%d" % t].sum()) for t in THRESHOLDS},
                    origins=dict(Counter(value["origin"] for value in results.values())),
                    **{name: sum(value[name] for value in computed) for name in
                       ("official_alignments", "threshold_bound_alignments", "threshold_bound_pruned", "length_composition_pruned")})
    write(OUT / "label_complete.json", complete)
    print(json.dumps(complete, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
