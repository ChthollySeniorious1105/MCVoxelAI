"""
Multi-process Minecraft 64^3 Architectural Dataset Extractor.

Streams directly from:
  - .zip archives (reads internal .mca / .schem / .litematic / .nbt without unpacking to disk!)
  - .7z archives (via py7zr)
  - Loose .mca / .schem / .litematic / .nbt files and folders

Outputs compact WebDataset-style .tar shards (ready to upload straight to Google Drive / Colab
local NVMe `/content/`!) plus `manifest.jsonl`, `vocab.json`, and a 4-view visual QA contact sheet.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import sys
import tarfile
import time
import zipfile
from typing import Dict, List, Optional, Tuple
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import DEFAULT_VOCAB
from mcvoxel.parsers import (
    VoxelCrop,
    extract_crops_from_mca_bytes,
    parse_litematic_bytes,
    parse_schem_bytes,
    parse_vanilla_nbt_bytes,
    slice_volume_to_crops,
)
from mcvoxel.dataset import inflate_sparse_to_dense
from mcvoxel.exporter import render_4view_preview


def _is_valid_region_mca(path_in_archive: str) -> bool:
    p = path_in_archive.replace("\\", "/").lower()
    if not p.endswith(".mca"):
        return False
    # Skip entities/ and poi/ region files (no blocks!)
    if "/entities/" in p or "/poi/" in p or p.startswith("entities/") or p.startswith("poi/"):
        return False
    base = os.path.basename(p)
    return base.startswith("r.")


def _serialize_crop(crop: VoxelCrop) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        coords=crop.coords,
        block_ids=crop.block_ids,
        geom_states=crop.geom_states,
    )
    return buf.getvalue()


def _process_single_source(
    args: Tuple[str, int, int, int]
) -> Tuple[str, List[Tuple[bytes, Dict[str, object]]], Optional[str]]:
    """Worker function: parse one archive or loose MC file into serialized sparse 64^3 crops."""
    src_path, max_crops_per_mca, max_crops_per_archive, chunk_stride = args
    ext = os.path.splitext(src_path)[1].lower()
    base = os.path.basename(src_path)
    vocab = DEFAULT_VOCAB
    out: List[Tuple[bytes, Dict[str, object]]] = []

    try:
        if ext == ".zip":
            with zipfile.ZipFile(src_path, "r") as zf:
                infos = zf.infolist()
                # Prioritize schematics first, then region .mca files sorted by size (rich regions first)
                schem_infos = []
                mca_infos = []
                for info in infos:
                    if info.is_dir() or info.file_size < 100:
                        continue
                    le = os.path.splitext(info.filename)[1].lower()
                    if le in (".schem", ".litematic", ".nbt"):
                        schem_infos.append(info)
                    elif _is_valid_region_mca(info.filename):
                        mca_infos.append(info)

                # Prefer medium-to-large region files (typically contain built areas); cap scan at 50 richest regions per mega-world
                mca_infos.sort(key=lambda x: x.file_size, reverse=True)
                mca_infos = mca_infos[:50]

                for info in schem_infos:
                    if len(out) >= max_crops_per_archive:
                        break
                    le = os.path.splitext(info.filename)[1].lower()
                    raw = zf.read(info)
                    src_label = f"{base}::{info.filename}"
                    crops = _parse_schematic_payload(raw, le, src_label, vocab)
                    for c in crops:
                        out.append((_serialize_crop(c), c.meta))
                        if len(out) >= max_crops_per_archive:
                            break

                for info in mca_infos:
                    if len(out) >= max_crops_per_archive:
                        break
                    if info.file_size > 80 * 1024 * 1024:
                        continue  # skip pathological corrupt huge mca
                    raw = zf.read(info)
                    src_label = f"{base}::{info.filename}"
                    crops = extract_crops_from_mca_bytes(
                        raw, vocab, source_name=src_label,
                        max_crops_per_mca=max_crops_per_mca,
                        chunk_stride=chunk_stride,
                    )
                    for c in crops:
                        out.append((_serialize_crop(c), c.meta))
                        if len(out) >= max_crops_per_archive:
                            break

        elif ext == ".7z":
            # Skip multi-hundred-MB solid .7z in pure-Python py7zr so it never stalls workers
            if os.path.getsize(src_path) > 300 * 1024 * 1024:
                return base, out, "Skipped >300MB solid .7z (extract manually if needed)"
            import py7zr
            with py7zr.SevenZipFile(src_path, mode="r") as sz:
                names = sz.getnames()
                targets = [
                    n for n in names
                    if _is_valid_region_mca(n) or os.path.splitext(n)[1].lower() in (".schem", ".litematic", ".nbt")
                ][:80]
                if targets:
                    extracted = sz.read(targets)
                    for name, bio in extracted.items():
                        if len(out) >= max_crops_per_archive:
                            break
                        raw = bio.read()
                        le = os.path.splitext(name)[1].lower()
                        src_label = f"{base}::{name}"
                        if le == ".mca":
                            crops = extract_crops_from_mca_bytes(
                                raw, vocab, source_name=src_label,
                                max_crops_per_mca=max_crops_per_mca,
                                chunk_stride=chunk_stride,
                            )
                        else:
                            crops = _parse_schematic_payload(raw, le, src_label, vocab)
                        for c in crops:
                            out.append((_serialize_crop(c), c.meta))
                            if len(out) >= max_crops_per_archive:
                                break

        elif ext in (".schem", ".litematic", ".nbt"):
            with open(src_path, "rb") as f:
                raw = f.read()
            for c in _parse_schematic_payload(raw, ext, base, vocab):
                out.append((_serialize_crop(c), c.meta))

        elif ext == ".mca" and _is_valid_region_mca(src_path):
            with open(src_path, "rb") as f:
                raw = f.read()
            for c in extract_crops_from_mca_bytes(
                raw, vocab, source_name=base,
                max_crops_per_mca=max_crops_per_mca,
                chunk_stride=chunk_stride,
            ):
                out.append((_serialize_crop(c), c.meta))

        return base, out, None
    except Exception as e:
        return base, out, f"{type(e).__name__}: {e}"


def _parse_schematic_payload(raw: bytes, ext: str, src_label: str, vocab) -> List[VoxelCrop]:
    crops: List[VoxelCrop] = []
    if ext == ".schem":
        parsed = parse_schem_bytes(raw, vocab)
        if parsed is not None:
            crops.extend(slice_volume_to_crops(parsed[0], parsed[1], vocab, src_label))
    elif ext == ".litematic":
        for rname, bg, sg in parse_litematic_bytes(raw, vocab):
            crops.extend(slice_volume_to_crops(bg, sg, vocab, f"{src_label}#{rname}"))
    elif ext == ".nbt":
        parsed = parse_vanilla_nbt_bytes(raw, vocab)
        if parsed is not None:
            crops.extend(slice_volume_to_crops(parsed[0], parsed[1], vocab, src_label))
    return crops


def discover_sources(input_dirs: List[str], max_sources: Optional[int] = None) -> List[str]:
    supported = {".zip", ".7z", ".schem", ".litematic", ".nbt", ".mca"}
    sources: List[str] = []
    for root_dir in input_dirs:
        if os.path.isfile(root_dir):
            sources.append(root_dir)
            continue
        for dirpath, _, filenames in os.walk(root_dir):
            for fn in sorted(filenames):
                ext = os.path.splitext(fn)[1].lower()
                if ext not in supported:
                    continue
                full = os.path.join(dirpath, fn)
                if ext == ".mca" and not _is_valid_region_mca(full):
                    continue
                try:
                    # Skip 0-byte or actively locked files gracefully
                    if os.path.getsize(full) > 64:
                        sources.append(full)
                except OSError:
                    continue
    # Sort smallest->largest so fast archives finish immediately and mega-worlds don't stall early progress
    sources.sort(key=lambda p: os.path.getsize(p))
    if max_sources is not None:
        sources = sources[:max_sources]
    return sources


class ShardWriter:
    """Writes compact WebDataset-style .tar shards (e.g., 1,000 samples per shard)."""

    def __init__(self, out_dir: str, shard_size: int = 1000):
        self.out_dir = out_dir
        self.shard_size = shard_size
        os.makedirs(out_dir, exist_ok=True)
        self.shard_idx = 0
        self.in_shard = 0
        self.total = 0
        self.tf: Optional[tarfile.TarFile] = None
        self.manifest = open(os.path.join(out_dir, "manifest.jsonl"), "w", encoding="utf-8")

    def _open_next(self) -> None:
        if self.tf is not None:
            self.tf.close()
        path = os.path.join(self.out_dir, f"shard_{self.shard_idx:04d}.tar")
        self.tf = tarfile.open(path, "w")
        self.shard_idx += 1
        self.in_shard = 0

    def add(self, npz_bytes: bytes, meta: Dict[str, object]) -> int:
        if self.tf is None or self.in_shard >= self.shard_size:
            self._open_next()
        assert self.tf is not None
        sample_id = self.total
        name = f"sample_{sample_id:07d}.npz"
        info = tarfile.TarInfo(name=name)
        info.size = len(npz_bytes)
        self.tf.addfile(info, io.BytesIO(npz_bytes))
        rec = {"id": sample_id, "shard": self.shard_idx - 1, **meta}
        self.manifest.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.in_shard += 1
        self.total += 1
        return sample_id

    def close(self) -> None:
        if self.tf is not None:
            self.tf.close()
            self.tf = None
        self.manifest.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 64^3 sparse Minecraft voxel dataset from archives/worlds.")
    parser.add_argument("--input", nargs="+", required=True, help="Input directory(s) or archive file(s)")
    parser.add_argument("--output", required=True, help="Output shard directory")
    parser.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 8) - 2)))
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--max-crops-per-mca", type=int, default=20)
    parser.add_argument("--max-crops-per-archive", type=int, default=400)
    parser.add_argument("--chunk-stride", type=int, default=3)
    parser.add_argument("--max-sources", type=int, default=None, help="Limit number of source files (for smoke tests)")
    parser.add_argument("--preview-count", type=int, default=12, help="Render N 4-view QA preview PNGs")
    args = parser.parse_args()

    t0 = time.time()
    sources = discover_sources(args.input, max_sources=args.max_sources)
    print(f"Discovered {len(sources)} source files across {args.input}")
    if not sources:
        print("No valid source files found.")
        return

    os.makedirs(args.output, exist_ok=True)
    DEFAULT_VOCAB.save(os.path.join(args.output, "vocab.json"))

    writer = ShardWriter(args.output, shard_size=args.shard_size)
    preview_dir = os.path.join(args.output, "previews")
    preview_samples: List[Tuple[int, bytes, Dict[str, object]]] = []
    errors: List[Tuple[str, str]] = []

    tasks = [
        (src, args.max_crops_per_mca, args.max_crops_per_archive, args.chunk_stride)
        for src in sources
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_process_single_source, t) for t in tasks]
        pbar = tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc="Extracting 64^3 crops")
        for fut in pbar:
            base, items, err = fut.result()
            if err:
                errors.append((base, err))
            for npz_bytes, meta in items:
                sid = writer.add(npz_bytes, meta)
                # Reservoir-like diverse preview selection across sources
                if len(preview_samples) < args.preview_count and (sid % max(1, len(items) // 2 + 1) == 0 or len(preview_samples) < 4):
                    preview_samples.append((sid, npz_bytes, meta))
            writer.manifest.flush()
            pbar.set_postfix(crops=writer.total, shards=writer.shard_idx, errs=len(errors))

    writer.close()

    # Render QA 4-view previews
    if preview_samples:
        os.makedirs(preview_dir, exist_ok=True)
        for sid, raw, meta in preview_samples:
            with np.load(io.BytesIO(raw)) as z:
                bg, _ = inflate_sparse_to_dense(z["coords"], z["block_ids"], z["geom_states"])
            title = f"#{sid} | {meta.get('category')} | crafted={meta.get('crafted_count')} | {str(meta.get('source', ''))[:42]}"
            render_4view_preview(bg, DEFAULT_VOCAB, tile_size=224, out_path=os.path.join(preview_dir, f"preview_{sid:06d}.png"), title=title)

    elapsed = time.time() - t0
    stats = {
        "total_sources": len(sources),
        "total_crops": writer.total,
        "total_shards": writer.shard_idx,
        "errors_count": len(errors),
        "elapsed_sec": round(elapsed, 2),
        "vocab_size": DEFAULT_VOCAB.size,
        "errors_sample": errors[:20],
    }
    with open(os.path.join(args.output, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\nDone in {elapsed:.1f}s! Extracted {writer.total} crops into {writer.shard_idx} shards -> {args.output}")
    if errors:
        print(f"Skipped/errored sources: {len(errors)} (see stats.json)")


if __name__ == "__main__":
    main()
