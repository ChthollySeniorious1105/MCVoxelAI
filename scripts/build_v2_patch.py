"""
Surgical V2 Delta-Patch Builder (Zero 13.8GB Re-Upload!).

Scans base crops in `data/curated_stage2_shards` in the EXACT deterministic order
used by `scripts/encode_latents.py --rotations 2` (so base crop index `b` maps to V1 latent rows
`2*b` and `2*b + 1` in `latents_v1`), computes true 3D geometric & semantic quality metrics:
  - sky_open_ratio (rejects buried underground stone/deepslate/amethyst cubes)
  - rock_soil_ratio (rejects bare vanilla terrain outer-rim filler chunks)
  - crafted_ratio & crafted_count (preserves pure buildings, castles, palaces, interiors)
  - foliage_count & scenic relief (keeps high-art surface mountains/trees/waterfalls, capped per map)

Outputs compact filter patch files into `data/v2_patch/`:
  - `v2_keep_indices.npy` (~200 KB): exact row indices into already-uploaded `latents_v1`!
  - `v2_anchor_indices.npy` (16 bytes): 4 curated iconic anchors (Chinese build, Castle/Church, Modern/Sci-Fi, Lush Tree/Garden)!
  - `v2_filter_report.json`: full audit statistics + selected anchor metadata
  - Visual audit PNGs: `runs/v2_anchors_gt.png`, `runs/v2_kept_random8.png`, `runs/v2_dropped_random8.png`
"""

from __future__ import annotations

import collections
import glob
import io
import json
import os
import sys
import tarfile
import time
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.dataset import inflate_sparse_to_dense
from mcvoxel.exporter import render_4view_preview

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "curated_stage2_shards")
PATCH_DIR = os.path.join(ROOT, "data", "v2_patch")
RUNS_DIR = os.path.join(ROOT, "runs")

SCENIC_WORLD_KEYWORDS = (
    "mountain", "valley", "volcano", "cherry", "sakura", "garden", "forest", "island",
    "雪山", "世界树", "火山", "深谷", "花海", "樱花", "园林", "瀑布",
)


def _build_family_masks(vocab: BlockVocab) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = vocab.size
    is_rock_soil = np.zeros(n, dtype=bool)
    is_foliage = np.zeros(n, dtype=bool)
    is_snow_water = np.zeros(n, dtype=bool)

    rock_names = {
        "stone", "deepslate", "cobbled_deepslate", "granite", "diorite", "andesite",
        "tuff", "calcite", "dirt", "coarse_dirt", "rooted_dirt", "gravel", "sand",
        "red_sand", "sandstone", "red_sandstone", "bedrock", "netherrack", "basalt",
        "mud", "clay", "soul_sand", "soul_soil", "dripstone_block", "amethyst_block",
        "budding_amethyst", "amethyst_cluster", "coal_ore", "iron_ore", "copper_ore",
        "gold_ore", "redstone_ore", "lapis_ore", "diamond_ore", "emerald_ore",
        "deepslate_iron_ore", "deepslate_coal_ore", "deepslate_gold_ore",
        "deepslate_redstone_ore", "deepslate_lapis_ore", "deepslate_diamond_ore",
        "grass_block", "podzol", "mycelium", "short_grass", "tall_grass",
    }
    for i, name in enumerate(vocab.id_to_name):
        if name in rock_names or name.endswith("_ore"):
            is_rock_soil[i] = True
        if any(k in name for k in ("leaves", "_log", "_wood", "moss", "azalea", "vine", "flower", "tulip", "poppy", "rose", "peony", "lilac", "orchid", "cherry", "bamboo", "mushroom", "fern", "lily_pad", "blossom")):
            is_foliage[i] = True
        if any(k in name for k in ("snow", "ice", "water")):
            is_snow_water[i] = True

    return is_rock_soil, is_foliage, is_snow_water


def _iter_curated_exact_order(data_dir: str):
    """Exact same iteration order as `scripts/encode_latents.py`!"""
    mpath = os.path.join(data_dir, "manifest.jsonl")
    manifest: Dict[str, Dict[str, object]] = {}
    with open(mpath, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            manifest[f"sample_{int(rec['id']):07d}.npz"] = rec

    tar_paths = sorted(glob.glob(os.path.join(data_dir, "*.tar")))
    idx = 0
    for tp in tar_paths:
        with tarfile.open(tp, "r") as tf:
            for m in tf.getmembers():
                if not (m.isfile() and m.name.endswith(".npz")):
                    continue
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                raw = fobj.read()
                yield idx, m.name, raw, manifest.get(m.name, {})
                idx += 1


def _load_crop_by_base_idx(data_dir: str, target_indices: List[int]) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, dict]]:
    need = set(target_indices)
    found = {}
    for idx, mname, raw, meta in _iter_curated_exact_order(data_dir):
        if idx in need:
            with np.load(io.BytesIO(raw)) as z:
                found[idx] = (z["coords"].copy(), z["block_ids"].copy(), z["geom_states"].copy(), meta)
            if len(found) == len(need):
                break
    return found


def main() -> None:
    t0 = time.time()
    os.makedirs(PATCH_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)

    vocab = BlockVocab.load(os.path.join(DATA_DIR, "vocab.json"))
    is_rock_soil, is_foliage, is_snow_water = _build_family_masks(vocab)

    records = []
    print("Scanning all V1 crops in exact encode_latents.py order...")
    for idx, mname, raw, meta in tqdm(_iter_curated_exact_order(DATA_DIR)):
        with np.load(io.BytesIO(raw)) as z:
            coords = z["coords"]
            bids = np.clip(z["block_ids"].astype(np.int32), 0, vocab.size - 1)

        n = int(len(bids))
        if n == 0:
            records.append((idx, "drop_empty", 0.0, meta))
            continue

        occ = n / float(64 ** 3)
        crafted_cnt = int(vocab.is_crafted[bids].sum())
        crafted_ratio = crafted_cnt / float(n)
        rock_ratio = float(is_rock_soil[bids].sum()) / float(n)
        foliage_cnt = int(is_foliage[bids].sum())
        snow_water_cnt = int(is_snow_water[bids].sum())
        uniq = int(len(np.unique(bids)))
        ys = coords[:, 1]
        vspan = int(ys.max() - ys.min()) + 1

        # Sky exposure: fraction of (x, z) columns NOT capped solid at y >= 61
        top_y = np.full((64, 64), -1, dtype=np.int16)
        np.maximum.at(top_y, (coords[:, 0], coords[:, 2]), ys.astype(np.int16))
        sky_open = float((top_y < 61).mean())

        pool = str(meta.get("pool", ""))
        src = str(meta.get("source", ""))
        src_top = src.split("::")[0].split("/")[0].split("\\")[0]

        # Classify strictly!
        if pool in ("blueprint_shards", "open_shards"):
            if n < 150 or (occ > 0.72 and crafted_ratio < 0.20):
                tag = "drop_bad_blueprint"
                score = 0.0
            else:
                tag = "keep_blueprint"
                score = 10.0 + crafted_ratio * 5.0 + min(uniq, 40) * 0.05
        elif crafted_ratio >= 0.18 and occ <= 0.68 and crafted_cnt >= 200:
            # Pure / dense architecture!
            if sky_open < 0.15 and occ > 0.58 and rock_ratio > 0.65:
                tag = "drop_underground_rock"
                score = 0.0
            else:
                tag = "keep_arch"
                score = 8.0 + crafted_ratio * 5.0
        elif crafted_count_ok := (crafted_cnt >= 1500 and crafted_ratio >= 0.08 and occ <= 0.60 and sky_open >= 0.35):
            # Detailed building resting on hillside/landscape
            tag = "keep_arch_on_terrain"
            score = 6.0 + crafted_ratio * 4.0
        else:
            # Candidate natural/scenic landscape — apply strict anti-underground & anti-vanilla filter!
            is_underground = (sky_open < 0.35) or (occ > 0.52) or (rock_ratio > 0.88 and foliage_cnt < 800 and snow_water_cnt < 1500)
            is_scenic_world = any(k in src for k in SCENIC_WORLD_KEYWORDS)
            if is_underground:
                tag = "drop_underground_or_dense_rock"
                score = 0.0
            elif vspan >= 22 and uniq >= 7 and (is_scenic_world or foliage_cnt >= 1500) and (foliage_cnt >= 500 or snow_water_cnt >= 1500):
                tag = "cand_scenic"
                score = (foliage_cnt / 4000.0) + (snow_water_cnt / 6000.0) + (vspan / 64.0) + (uniq / 30.0)
            else:
                tag = "drop_vanilla_filler"
                score = 0.0

        records.append((idx, tag, score, {
            "source": src,
            "src_top": src_top,
            "pool": pool,
            "occ": round(occ, 4),
            "crafted_ratio": round(crafted_ratio, 4),
            "crafted_cnt": crafted_cnt,
            "rock_ratio": round(rock_ratio, 4),
            "foliage_cnt": foliage_cnt,
            "sky_open": round(sky_open, 3),
            "uniq": uniq,
            "vspan": vspan,
        }))

    # Cap pure scenic terrain per top-level world source (max 100 best scenic slices per mega-world)
    # so scenic terrain stays crisp & balanced (~10-15%) instead of drowning architecture!
    MAX_SCENIC_PER_WORLD = 100
    scenic_by_world = collections.defaultdict(list)
    kept_base: List[int] = []
    dropped_base: List[int] = []
    reason_counts = collections.Counter()

    for idx, tag, score, info in records:
        if tag.startswith("keep_"):
            kept_base.append(idx)
            reason_counts[tag] += 1
        elif tag == "cand_scenic":
            scenic_by_world[info["src_top"]].append((score, idx))
        else:
            dropped_base.append(idx)
            reason_counts[tag] += 1

    for wname, items in scenic_by_world.items():
        items.sort(reverse=True)
        for rank, (sc, idx) in enumerate(items):
            if rank < MAX_SCENIC_PER_WORLD:
                kept_base.append(idx)
                reason_counts["keep_scenic_capped"] += 1
            else:
                dropped_base.append(idx)
                reason_counts["drop_scenic_over_cap"] += 1

    kept_base.sort()
    dropped_base.sort()
    kept_set = set(kept_base)

    # Expand base indices -> V1 latent row indices (rotations=2 -> 2*b and 2*b + 1)
    kept_latent_rows = []
    for b in kept_base:
        kept_latent_rows.append(2 * b)
        kept_latent_rows.append(2 * b + 1)
    kept_latent_arr = np.array(kept_latent_rows, dtype=np.int32)

    # Pick 4 fixed preview anchors from kept_base:
    #   #0: East Asian / traditional architecture (古风/宫殿/亭/寺/pagoda/temple)
    #   #1: European castle/cathedral/manor (城堡/教堂/庄园/castle/cathedral)
    #   #2: Modern/Sci-Fi/Art-Deco landmark (现代/别墅/摩天/空间站/modern/tower)
    #   #3: Lush custom tree / garden / waterfall (树/花园/樱花/tree/garden)
    anchor_rules = [
        ("East Asian Architecture", lambda info: any(k in info["source"].lower() for k in ("古风", "宫殿", "亭", "中式", "寺", "塔", "徽派", "院", "楼阁", "pagoda", "temple")) and info["crafted_ratio"] >= 0.70 and 0.04 <= info["occ"] <= 0.28 and info["uniq"] >= 14 and info["vspan"] >= 18),
        ("European Castle / Cathedral", lambda info: any(k in info["source"].lower() for k in ("城堡", "教堂", "庄园", "中世纪", "欧式", "哥特", "castle", "cathedral", "medieval")) and info["crafted_ratio"] >= 0.70 and 0.05 <= info["occ"] <= 0.30 and info["uniq"] >= 16 and info["vspan"] >= 20),
        ("Modern / Sci-Fi Architecture", lambda info: any(k in info["source"].lower() for k in ("现代", "别墅", "摩天", "空间站", "大厦", "商业", "modern", "villa", "tower", "scifi")) and info["crafted_ratio"] >= 0.70 and 0.05 <= info["occ"] <= 0.30 and info["uniq"] >= 14 and info["vspan"] >= 18),
        ("Sculpted Tree / Garden", lambda info: any(k in info["source"].lower() for k in ("树", "树屋", "花园", "樱花", "tree", "garden", "park")) and info["foliage_cnt"] >= 1200 and 0.03 <= info["occ"] <= 0.32 and info["vspan"] >= 18),
    ]

    info_by_idx = {idx: info for idx, _, _, info in records}
    anchor_base_indices = []
    anchor_metas = []
    used_anchors = set()
    for label, pred in anchor_rules:
        cands = []
        for b in kept_base:
            if b in used_anchors:
                continue
            info = info_by_idx[b]
            if pred(info):
                # Prefer rich, medium-full, high-detail structures
                rank_score = info["uniq"] * 1.5 + info["vspan"] * 0.8 + info["crafted_ratio"] * 20.0
                if "Tree" in label:
                    rank_score += info["foliage_cnt"] / 300.0
                cands.append((rank_score, b, info))
        cands.sort(reverse=True)
        if not cands:
            raise RuntimeError(f"No anchor candidate matched for {label}!")
        # Pick a strong top candidate (index 2 if available to avoid extreme outliers)
        _, chosen_b, chosen_info = cands[min(2, len(cands) - 1)]
        used_anchors.add(chosen_b)
        anchor_base_indices.append(chosen_b)
        anchor_metas.append({"label": label, "base_idx": chosen_b, "latent_row": 2 * chosen_b, **chosen_info})

    # Convert anchor latent_row -> position inside kept_latent_arr (and also save raw latent_row)
    anchor_raw_rows = np.array([2 * b for b in anchor_base_indices], dtype=np.int32)
    pos_map = {int(r): i for i, r in enumerate(kept_latent_arr)}
    anchor_pos_in_v2 = np.array([pos_map[int(r)] for r in anchor_raw_rows], dtype=np.int32)

    np.save(os.path.join(PATCH_DIR, "v2_keep_indices.npy"), kept_latent_arr)
    np.save(os.path.join(PATCH_DIR, "v2_anchor_rows_in_v1.npy"), anchor_raw_rows)
    np.save(os.path.join(PATCH_DIR, "v2_anchor_pos_in_v2.npy"), anchor_pos_in_v2)

    # Also save kept base indices mapping for local VLM captioning
    np.save(os.path.join(ROOT, "data", "v2_kept_base_indices.npy"), np.array(kept_base, dtype=np.int32))

    # Compute kept stats
    kept_crs = np.array([info_by_idx[b]["crafted_ratio"] for b in kept_base])
    kept_occs = np.array([info_by_idx[b]["occ"] for b in kept_base])
    report = {
        "v1_base_crops": len(records),
        "v1_latent_rows": len(records) * 2,
        "v2_kept_base_crops": len(kept_base),
        "v2_kept_latent_rows": int(len(kept_latent_arr)),
        "v2_dropped_base_crops": len(dropped_base),
        "drop_ratio_pct": round(100.0 * len(dropped_base) / max(len(records), 1), 2),
        "v2_mean_crafted_ratio": round(float(kept_crs.mean()), 4),
        "v2_median_crafted_ratio": round(float(np.median(kept_crs)), 4),
        "v2_mean_occ_ratio": round(float(kept_occs.mean()), 4),
        "v2_arch_ge15_pct": round(100.0 * float((kept_crs >= 0.15).mean()), 2),
        "v2_arch_ge30_pct": round(100.0 * float((kept_crs >= 0.30).mean()), 2),
        "reason_counts": dict(reason_counts),
        "anchors": anchor_metas,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(PATCH_DIR, "v2_filter_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== V2 SURGICAL FILTER COMPLETE ===")
    print(json.dumps({k: v for k, v in report.items() if k != "anchors"}, indent=2, ensure_ascii=False))
    print("\nSelected 4 Preview Anchors:")
    for i, am in enumerate(anchor_metas):
        print(f"  #{i} [{am['label']}]: base={am['base_idx']} (cr={am['crafted_ratio']}, occ={am['occ']}, uniq={am['uniq']}) -> {am['source'][:75]}")

    # Render visual audits: 4 anchors + 4 random kept + 4 random dropped
    rng = np.random.default_rng(123)
    rand_kept = [int(x) for x in rng.choice(kept_base, size=min(4, len(kept_base)), replace=False)]
    rand_drop = [int(x) for x in rng.choice(dropped_base, size=min(4, len(dropped_base)), replace=False)]
    all_render = list(dict.fromkeys(anchor_base_indices + rand_kept + rand_drop))
    loaded = _load_crop_by_base_idx(DATA_DIR, all_render)

    def _save_strip(idxs, titles, out_name):
        imgs = []
        for bi, ttl in zip(idxs, titles):
            coords, bids, states, _ = loaded[bi]
            bg, _ = inflate_sparse_to_dense(coords, bids, states)
            imgs.append(render_4view_preview(bg.astype(np.uint16), vocab, tile_size=192, title=ttl))
        grid = Image.new("RGB", (imgs[0].width * len(imgs), imgs[0].height))
        for i, im in enumerate(imgs):
            grid.paste(im, (i * imgs[0].width, 0))
        outp = os.path.join(RUNS_DIR, out_name)
        grid.save(outp)
        print("Saved visual audit:", outp)

    _save_strip(
        anchor_base_indices,
        [f"V2 Anchor #{i}: {am['label']}" for i, am in enumerate(anchor_metas)],
        "v2_anchors_gt.png",
    )
    _save_strip(
        rand_kept,
        [f"V2 KEPT (cr={info_by_idx[b]['crafted_ratio']:.2f})" for b in rand_kept],
        "v2_kept_sample4.png",
    )
    _save_strip(
        rand_drop,
        [f"V2 DROPPED (cr={info_by_idx[b]['crafted_ratio']:.2f})" for b in rand_drop],
        "v2_dropped_sample4.png",
    )


if __name__ == "__main__":
    main()
