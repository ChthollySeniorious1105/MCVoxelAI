"""
Deterministic Pure-CPU Baseline Self-Check (`scripts/verify_baseline.py`).

Re-compiles all 8 ArchDSL 96^3 blueprints + all 8 ArchSynth 64^3 archetypes from scratch on pure CPU
(0 MB GPU VRAM, ~2s), checks Sponge v3 `.schem` export/parse round-trip fidelity, verifies Studio
path-traversal hardening, and asserts bit-exact SHA-256 & structural metric equality against
`expected/archdsl_96_baseline.json` and `expected/archsynth_64_baseline.json`.

Usage:
  python scripts/verify_baseline.py           # Verify against expected/ golden baselines
  python scripts/verify_baseline.py --update  # Regenerate expected/ golden baselines
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mcvoxel.arch_dsl import compile_arch_dsl
from mcvoxel.arch_synth import ARCHETYPE_GENERATORS, sample_synthetic_building
from mcvoxel.exporter import export_sponge_schem_v3
from mcvoxel.parsers import parse_schem_bytes
from mcvoxel.vocab import DEFAULT_VOCAB
from scripts.benchmark_ouranos_archdsl import BLUEPRINTS

EXPECTED_DIR = ROOT / "expected"
ARCHDSL_BASELINE = EXPECTED_DIR / "archdsl_96_baseline.json"
ARCHSYNTH_BASELINE = EXPECTED_DIR / "archsynth_64_baseline.json"

ARCHSYNTH_SHOWCASE_NAMES = [
    "tang_pagoda",
    "suzhou_courtyard",
    "gothic_cathedral",
    "santorini_villa",
    "alpine_chalet",
    "sakura_castle",
    "mayan_pyramid",
    "artdeco_grand_hall",
]


def _arr_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def compute_archdsl_records() -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for bp in BLUEPRINTS:
        slug = bp["slug"]
        bg, sg, audit = compile_arch_dsl(bp, vocab=DEFAULT_VOCAB, seed=2026)
        assert audit["clipped_voxels"] == 0, f"{slug}: clipped_voxels={audit['clipped_voxels']}"
        assert len(audit["warnings"]) == 0, f"{slug}: warnings={audit['warnings']}"
        records.append({
            "slug": slug,
            "shape": [int(x) for x in bg.shape],
            "total_solid": int(audit["total_solid"]),
            "unique_blocks": int(audit["unique_blocks"]),
            "stairs_slabs_count": int(audit["stairs_slabs_count"]),
            "bbox": [int(x) for x in audit["bbox"]],
            "clipped_voxels": int(audit["clipped_voxels"]),
            "warnings_count": int(len(audit["warnings"])),
            "blocks_sha256": _arr_sha256(bg.astype(np.uint16, copy=False)),
            "states_sha256": _arr_sha256(sg.astype(np.uint8, copy=False)),
        })
    return records


def compute_archsynth_records() -> List[Dict[str, Any]]:
    name_to_idx = {name: i for i, (name, _) in enumerate(ARCHETYPE_GENERATORS)}
    records: List[Dict[str, Any]] = []
    for k, name in enumerate(ARCHSYNTH_SHOWCASE_NAMES, 1):
        idx = name_to_idx[name]
        bg, sg, parts, arch_name, _ = sample_synthetic_building(idx, seed=1000 + k, vocab=DEFAULT_VOCAB)
        assert arch_name == name
        occ = bg > 0
        records.append({
            "name": name,
            "seed": 1000 + k,
            "shape": [int(x) for x in bg.shape],
            "total_solid": int(occ.sum()),
            "unique_blocks": int(len(np.unique(bg[occ]))),
            "non_default_states": int(((sg > 0) & occ).sum()),
            "part_classes": [int(c) for c in np.unique(parts[occ])],
            "blocks_sha256": _arr_sha256(bg.astype(np.uint16, copy=False)),
            "states_sha256": _arr_sha256(sg.astype(np.uint8, copy=False)),
            "parts_sha256": _arr_sha256(parts.astype(np.uint8, copy=False)),
        })
    return records


def verify_schem_roundtrip() -> None:
    """Verify Sponge v3 `.schem` export -> parse round-trip preserves exact voxel occupancy & blocks."""
    bp = BLUEPRINTS[0]
    bg, sg, _ = compile_arch_dsl(bp, vocab=DEFAULT_VOCAB, seed=2026)
    with tempfile.TemporaryDirectory(prefix="mcvoxel_rt_") as tmpd:
        p = os.path.join(tmpd, "roundtrip.schem")
        export_sponge_schem_v3(bg, sg, p, vocab=DEFAULT_VOCAB, postprocess=False, trim_air=False)
        raw = Path(p).read_bytes()
    parsed = parse_schem_bytes(raw, DEFAULT_VOCAB)
    assert parsed is not None, "parse_schem_bytes returned None on freshly exported Sponge v3 .schem"
    pb, _ = parsed
    assert pb.shape == bg.shape, f"Round-trip shape mismatch: {pb.shape} vs {bg.shape}"
    assert np.array_equal(pb, bg), "Round-trip block_id mismatch after Sponge v3 .schem export/parse"


def verify_studio_security() -> None:
    """Verify Studio server path-traversal guard blocks files outside showcase/studio_outputs/runs."""
    import studio.server as srv

    allowed_sample = ROOT / "showcase" / "archdsl_96" / "archdsl_01_Lighthouse.schem"
    if allowed_sample.is_file():
        assert srv._resolve_safe_asset_path(str(allowed_sample)) is not None, "Expected showcase .schem to be allowed"
    for forbidden in (
        str(ROOT / "studio" / "server.py"),
        str(ROOT / "README.md"),
        str(ROOT / "showcase" / ".." / "README.md"),
    ):
        assert srv._resolve_safe_asset_path(forbidden) is None, f"Path traversal guard failed on {forbidden}"


def _compare_records(label: str, actual: List[Dict[str, Any]], expected: List[Dict[str, Any]], key: str) -> List[str]:
    errs: List[str] = []
    if len(actual) != len(expected):
        errs.append(f"[{label}] count mismatch: got {len(actual)}, expected {len(expected)}")
        return errs
    for a, e in zip(actual, expected):
        name = a.get(key, "?")
        for field, exp_val in e.items():
            act_val = a.get(field)
            if act_val != exp_val:
                errs.append(f"[{label}:{name}] field '{field}' mismatch: got {act_val!r}, expected {exp_val!r}")
    return errs


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify deterministic ArchDSL & ArchSynth baselines.")
    parser.add_argument("--update", action="store_true", help="Write/update expected/*.json golden baselines")
    args = parser.parse_args()

    t0 = time.time()
    dsl_actual = compute_archdsl_records()
    t_dsl = time.time() - t0

    t1 = time.time()
    synth_actual = compute_archsynth_records()
    t_synth = time.time() - t1

    if args.update:
        EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
        ARCHDSL_BASELINE.write_text(json.dumps(dsl_actual, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        ARCHSYNTH_BASELINE.write_text(json.dumps(synth_actual, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Updated golden baselines in {EXPECTED_DIR}:")
        print(f"  - {ARCHDSL_BASELINE.name} ({len(dsl_actual)} ArchDSL 96^3 builds in {t_dsl:.2f}s)")
        print(f"  - {ARCHSYNTH_BASELINE.name} ({len(synth_actual)} ArchSynth 64^3 builds in {t_synth:.2f}s)")
        return

    if not ARCHDSL_BASELINE.is_file() or not ARCHSYNTH_BASELINE.is_file():
        raise SystemExit("Missing expected/*.json baseline files. Run with --update first.")

    dsl_expected = json.loads(ARCHDSL_BASELINE.read_text(encoding="utf-8"))
    synth_expected = json.loads(ARCHSYNTH_BASELINE.read_text(encoding="utf-8"))

    errors: List[str] = []
    errors.extend(_compare_records("ArchDSL-96", dsl_actual, dsl_expected, "slug"))
    errors.extend(_compare_records("ArchSynth-64", synth_actual, synth_expected, "name"))

    verify_schem_roundtrip()
    verify_studio_security()

    if errors:
        print("BASELINE VERIFICATION FAILED:")
        for err in errors:
            print("  ERROR:", err)
        raise SystemExit(1)

    total_s = time.time() - t0
    print(f"[PASS] ArchDSL 96^3  : {len(dsl_actual)}/8 bit-exact SHA-256 & 0-clipping verified ({t_dsl:.2f}s CPU)")
    print(f"[PASS] ArchSynth 64^3: {len(synth_actual)}/8 bit-exact SHA-256 & 9-part masks verified ({t_synth:.2f}s CPU)")
    print("[PASS] Sponge v3 .schem round-trip export/parse: bit-exact block match")
    print("[PASS] Studio server path-traversal guard: verified")
    print(f"\nALL BASELINE CHECKS PASSED in {total_s:.2f}s (pure CPU, 0 MB VRAM)!")


if __name__ == "__main__":
    main()
