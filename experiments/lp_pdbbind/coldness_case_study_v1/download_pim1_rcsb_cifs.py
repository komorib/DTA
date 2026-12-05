#!/usr/bin/env python3
"""Download the 19 public PIM1 coordinate entries from the RCSB PDB archive."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

PIM1_IDS = (
    "1xws", "3c4e", "4dtk", "4k1b", "4rpv", "4ty1", "4wrs", "4wsy",
    "4wt6", "4xh6", "5dgz", "5dhj", "5dia", "5eol", "5ipj", "5kzi",
    "6bsk", "6mt0", "6no9",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=".codex_runtime/pim1_docking/rcsb_cif",
        help="private output directory for downloaded coordinate files",
    )
    parser.add_argument("--force", action="store_true", help="replace existing files")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    for pdb_id in PIM1_IDS:
        path = output / (pdb_id + ".cif")
        if path.exists() and not args.force:
            body = path.read_bytes()
        else:
            url = "https://files.rcsb.org/download/%s.cif" % pdb_id.upper()
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "GerNA-Bind-PIM1-pose-calibration/1.0"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 200:
                    raise RuntimeError("RCSB returned HTTP %s for %s" % (response.status, pdb_id))
                body = response.read()
            if len(body) < 1024 or not body.lstrip().startswith(b"data_"):
                raise RuntimeError("RCSB returned an invalid CIF for %s" % pdb_id)
            path.write_bytes(body)
        if len(body) < 1024 or not body.lstrip().startswith(b"data_"):
            raise RuntimeError("invalid cached CIF for %s" % pdb_id)
        entries.append({
            "pdb_id": pdb_id,
            "url": "https://files.rcsb.org/download/%s.cif" % pdb_id.upper(),
            "path": str(path),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        })
        print("%s %d %s" % (pdb_id, len(body), entries[-1]["sha256"]))
    provenance = {
        "source": "RCSB PDB public coordinate archive",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output),
        "entries": entries,
    }
    (output / "download_manifest.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("manifest=%s" % (output / "download_manifest.json"))


if __name__ == "__main__":
    main()
