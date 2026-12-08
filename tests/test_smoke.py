"""
Pure-CPU smoke & reproducibility tests (`tests/test_smoke.py`).

Run with either:
  pytest -v
  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcvoxel.arch_dsl import compile_arch_dsl
from mcvoxel.arch_synth import ARCHETYPE_GENERATORS, sample_synthetic_building
from mcvoxel.exporter import export_sponge_schem_v3
from mcvoxel.parsers import parse_schem_bytes
from mcvoxel.vocab import DEFAULT_VOCAB

EXPECTED_DIR = ROOT / "expected"
SHOWCASE_DSL_DIR = ROOT / "showcase" / "archdsl_96"
SHOWCASE_SYNTH_DIR = ROOT / "showcase" / "archsynth_64"


def _arr_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


class TestMCVoxelSmoke(unittest.TestCase):
    def test_all_8_archdsl_blueprints_compile_and_parse_schem(self) -> None:
        """Compile all 8 ArchDSL 96^3 blueprints, assert block counts & hashes, and verify Sponge v3 .schem round-trip."""
        baseline = json.loads((EXPECTED_DIR / "archdsl_96_baseline.json").read_text(encoding="utf-8"))
        bp_files = sorted(SHOWCASE_DSL_DIR.glob("archdsl_*.blueprint.json"))
        self.assertEqual(len(bp_files), 8, f"Expected 8 ArchDSL blueprints, found {len(bp_files)}")
        self.assertEqual(len(baseline), 8)

        with tempfile.TemporaryDirectory(prefix="mcvoxel_smoke_") as tmpd:
            for bp_path, exp in zip(bp_files, baseline):
                bp = json.loads(bp_path.read_text(encoding="utf-8"))
                slug = bp["slug"]
                self.assertEqual(slug, exp["slug"])

                bg, sg, audit = compile_arch_dsl(bp, vocab=DEFAULT_VOCAB, seed=2026)

                # Structural quality & exact baseline block count assertions
                self.assertEqual(audit["clipped_voxels"], 0, f"{slug}: clipped voxels > 0")
                self.assertEqual(len(audit["warnings"]), 0, f"{slug}: audit warnings={audit['warnings']}")
                self.assertEqual(int(audit["total_solid"]), exp["total_solid"], f"{slug}: solid block count drift")
                self.assertEqual(int(audit["unique_blocks"]), exp["unique_blocks"], f"{slug}: unique block count drift")
                self.assertEqual(int(audit["stairs_slabs_count"]), exp["stairs_slabs_count"], f"{slug}: stairs/slabs drift")
                self.assertEqual(_arr_sha256(bg.astype(np.uint16, copy=False)), exp["blocks_sha256"], f"{slug}: voxel hash drift")

                # Export valid Sponge v3 .schem and verify round-trip parsing
                schem_out = os.path.join(tmpd, f"{slug}.schem")
                export_sponge_schem_v3(bg, sg, schem_out, vocab=DEFAULT_VOCAB, postprocess=False, trim_air=False)
                raw = Path(schem_out).read_bytes()
                parsed = parse_schem_bytes(raw, DEFAULT_VOCAB)
                self.assertIsNotNone(parsed, f"{slug}: failed to parse exported Sponge v3 .schem")
                pb, _ = parsed
                self.assertEqual(pb.shape, bg.shape, f"{slug}: parsed .schem shape mismatch")
                self.assertTrue(np.array_equal(pb, bg), f"{slug}: parsed .schem blocks differ from compiled grid")

    def test_shipped_16_showcase_schems_are_parseable(self) -> None:
        """Assert all 16 pre-compiled showcase .schem files parse cleanly with rich block counts."""
        schems = sorted(SHOWCASE_DSL_DIR.glob("*.schem")) + sorted(SHOWCASE_SYNTH_DIR.glob("*.schem"))
        self.assertEqual(len(schems), 16, f"Expected 16 showcase .schem files, found {len(schems)}")
        for sp in schems:
            parsed = parse_schem_bytes(sp.read_bytes(), DEFAULT_VOCAB)
            self.assertIsNotNone(parsed, f"Failed to parse {sp.name}")
            pb, _ = parsed
            solid = int((pb > 0).sum())
            uniq = int(len(np.unique(pb[pb > 0])))
            self.assertGreater(solid, 5000, f"{sp.name}: unexpectedly low solid count ({solid})")
            self.assertGreaterEqual(uniq, 10, f"{sp.name}: unexpectedly low unique block count ({uniq})")

    def test_all_8_archsynth_archetypes_match_baseline(self) -> None:
        """Assert all 8 ArchSynth 64^3 showcase archetypes reproduce bit-exact blocks and 9-part masks."""
        baseline = json.loads((EXPECTED_DIR / "archsynth_64_baseline.json").read_text(encoding="utf-8"))
        name_to_idx = {name: i for i, (name, _) in enumerate(ARCHETYPE_GENERATORS)}
        self.assertEqual(len(baseline), 8)
        for exp in baseline:
            idx = name_to_idx[exp["name"]]
            bg, sg, parts, arch_name, _ = sample_synthetic_building(idx, seed=exp["seed"], vocab=DEFAULT_VOCAB)
            self.assertEqual(arch_name, exp["name"])
            self.assertEqual(int((bg > 0).sum()), exp["total_solid"])
            self.assertEqual(_arr_sha256(bg.astype(np.uint16, copy=False)), exp["blocks_sha256"])
            self.assertEqual(_arr_sha256(parts.astype(np.uint8, copy=False)), exp["parts_sha256"])

    def test_studio_path_traversal_guard(self) -> None:
        """Assert Studio /api/inspect and /api/download path resolver blocks outside files."""
        import studio.server as srv

        allowed = SHOWCASE_DSL_DIR / "archdsl_01_Lighthouse.schem"
        self.assertIsNotNone(srv._resolve_safe_asset_path(str(allowed)))
        for blocked in (
            str(ROOT / "README.md"),
            str(ROOT / "studio" / "server.py"),
            str(SHOWCASE_DSL_DIR / ".." / ".." / "LICENSE"),
        ):
            self.assertIsNone(srv._resolve_safe_asset_path(blocked))

    def test_megaworld_unverified_compat_warning(self) -> None:
        """Assert megaworld_dsl emits RuntimeWarning when falling back to reconstructed wonders_core_compat."""
        import mcvoxel.megaworld_dsl as mwd

        if mwd.USING_RECONSTRUCTED_COMPAT:
            with warnings.catch_warnings(record=True) as wrec:
                warnings.simplefilter("always")
                _ = mwd.MegaWorldBuilder(w=128, d=128, max_y=319, grid_y1=127)
            self.assertTrue(
                any(issubclass(w.category, RuntimeWarning) and "wonders_core_compat.py" in str(w.message) for w in wrec)
            )


if __name__ == "__main__":
    unittest.main()
