"""
Local V2 Bilingual VLM Captioning & SigLIP2 Delta-Patch Builder.

Phase 1: Runs `Qwen/Qwen2.5-VL-3B-Instruct` (BF16 + SDPA) on 224x224 isometric renders of all
         kept crops (`data/v2_kept_base_indices.npy`) to generate crisp, visually-grounded
         Chinese + English architectural descriptions (resumable JSONL cache).
Phase 2: Encodes all kept latent rows (base builds x 2 view-aligned rotations) using cached
         `google/siglip2-base-patch16-224` (65% bilingual VLM text + 35% view-aligned image)
         and saves `data/v2_patch/v2_siglips_patch.npz`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import io
import json
import os
import sys
import tarfile
import time
from typing import Dict, Iterator, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import BlockVocab
from mcvoxel.dataset import apply_dihedral_augment, inflate_sparse_to_dense
from mcvoxel.exporter import _render_single_iso_view
from mcvoxel.conditioner import extract_clean_caption, MultimodalConditioner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "curated_stage2_shards")
KEPT_BASE_PATH = os.path.join(ROOT, "data", "v2_kept_base_indices.npy")
CAPTION_JSONL = os.path.join(ROOT, "data", "v2_vlm_captions.jsonl")
PATCH_DIR = os.path.join(ROOT, "data", "v2_patch")
OUT_NPZ = os.path.join(PATCH_DIR, "v2_siglips_patch.npz")
VLM_LOCAL = os.path.join(ROOT, "models", "Qwen2.5-VL-3B-Instruct")
VLM_REPO = os.environ.get("MCVOXEL_QWEN_DIR", VLM_LOCAL if os.path.isdir(VLM_LOCAL) else "Qwen/Qwen2.5-VL-3B-Instruct")


def _iter_kept_crops(
    data_dir: str,
    kept_set: set,
) -> Iterator[Tuple[int, np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]]:
    """Stream ONLY crops whose base_idx is in `kept_set`, in exact deterministic order."""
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
                if idx in kept_set:
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        with np.load(io.BytesIO(fobj.read())) as z:
                            yield idx, z["coords"].copy(), z["block_ids"].copy(), z["geom_states"].copy(), manifest.get(m.name, {})
                idx += 1


def _load_existing_captions(jsonl_path: str) -> Dict[int, str]:
    done: Dict[int, str] = {}
    if not os.path.exists(jsonl_path):
        return done
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done[int(rec["base_idx"])] = str(rec["caption"])
            except Exception:
                continue
    return done


def _clean_vlm_output(raw: str) -> str:
    txt = raw.strip().replace("\r", " ").replace("\n", " ")
    while "  " in txt:
        txt = txt.replace("  ", " ")
    for pref in ("示例：", "示例:", "描述：", "描述:", "中文描述：", "中文描述:", "回答：", "回答:", "输出：", "输出:"):
        if txt.startswith(pref):
            txt = txt[len(pref):].strip()
    txt = txt.replace("中文描述 | English description", "").strip(" |-")
    return txt[:180]


@torch.no_grad()
def run_vlm_captioning(
    vocab: BlockVocab,
    kept_base: np.ndarray,
    batch_size: int = 32,
    render_threads: int = 8,
    test_n: Optional[int] = None,
) -> Dict[int, str]:
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    existing = _load_existing_captions(CAPTION_JSONL) if test_n is None else {}
    target_list = kept_base[:test_n] if test_n is not None else kept_base
    todo_set = {int(b) for b in target_list if int(b) not in existing}
    print(f"[Phase 1 VLM] Total target={len(target_list)}, already cached={len(target_list) - len(todo_set)}, todo={len(todo_set)}")
    if not todo_set:
        return existing

    # Windows WDDM safety cap: stay strictly inside dedicated 32GB VRAM
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.78)

    print(f"Loading {VLM_REPO} in BF16 (SDPA)...")
    t_load = time.time()
    processor = AutoProcessor.from_pretrained(
        VLM_REPO,
        size={"shortest_edge": 224 * 224, "longest_edge": 224 * 224},
    )
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        VLM_REPO,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda").eval()
    print(f"Loaded {VLM_REPO} in {time.time() - t_load:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    def _render_job(item):
        b_idx, coords, bids, states, meta = item
        bids_i = np.clip(bids.astype(np.int32), 0, vocab.size - 1)
        bg, _ = inflate_sparse_to_dense(coords.astype(np.int32), bids_i, states.astype(np.uint8))
        iso = _render_single_iso_view(bg.astype(np.uint16), vocab, rot_k=0, canvas_size=224)
        im = Image.fromarray(iso, mode="RGB")
        hint = extract_clean_caption(meta) or "无"
        hint = hint.replace("Minecraft建筑: ", "").replace("Minecraft地貌场景: ", "")[:48]
        # Top 4 visible non-air block names give exact material grounding!
        vals, cnts = np.unique(bids_i[bids_i > 0], return_counts=True)
        order = np.argsort(-cnts)[:4]
        top_mats = ",".join(vocab.id_to_name[int(v)] for v in vals[order])
        return b_idx, im, hint, top_mats

    def _run_batch(items_ready: List[Tuple[int, Image.Image, str, str]], fout):
        texts = []
        images = []
        for _, im, hint, top_mats in items_ready:
            prompt = (
                f"看图并结合材质({top_mats})与标签({hint})，用极简具体的中英文短语描述该MC建筑或景观的造型、风格、结构与主色，禁止废话，严格仿照示例格式：\n"
                "中式红墙飞檐阁楼, 石英与红砖 | Chinese pavilion with curved roof, quartz and red brick"
            )
            msgs = [{
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            images.append(im)

        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=44,
            do_sample=False,
            use_cache=True,
        )
        in_len = inputs["input_ids"].shape[1]
        trimmed = gen_ids[:, in_len:]
        decoded = processor.batch_decode(trimmed, skip_special_tokens=True)

        out_pairs = []
        for (b_idx, _, _, _), cap in zip(items_ready, decoded):
            clean = _clean_vlm_output(cap)
            existing[b_idx] = clean
            out_pairs.append((b_idx, clean))
            if fout is not None:
                fout.write(json.dumps({"base_idx": int(b_idx), "caption": clean}, ensure_ascii=False) + "\n")
        if fout is not None:
            fout.flush()
        return out_pairs

    fout = open(CAPTION_JSONL, "a", encoding="utf-8") if test_n is None else None
    t0 = time.time()
    processed = 0
    buf_raw = []
    pbar = tqdm(total=len(todo_set), desc="VLM Bilingual Captioning")

    try:
        with ThreadPoolExecutor(max_workers=render_threads) as pool:
            for item in _iter_kept_crops(DATA_DIR, todo_set):
                buf_raw.append(item)
                if len(buf_raw) >= batch_size:
                    ready = list(pool.map(_render_job, buf_raw))
                    pairs = _run_batch(ready, fout)
                    buf_raw.clear()
                    processed += len(pairs)
                    pbar.update(len(pairs))
                    if test_n is not None:
                        for b_idx, cap in pairs[:6]:
                            tqdm.write(f"  TEST base={b_idx}: {cap}")
                    if processed <= batch_size or processed % (batch_size * 20) == 0:
                        ips = processed / max(time.time() - t0, 1e-3)
                        vgb = torch.cuda.max_memory_allocated() / 1e9
                        tqdm.write(f"  [{processed}/{len(todo_set)} | {ips:.1f} img/s | peakVRAM={vgb:.1f}GB] base={pairs[0][0]}: {pairs[0][1]}")
                    if processed % (batch_size * 25) == 0:
                        torch.cuda.empty_cache()

            if buf_raw:
                ready = list(pool.map(_render_job, buf_raw))
                pairs = _run_batch(ready, fout)
                buf_raw.clear()
                processed += len(pairs)
                pbar.update(len(pairs))
                if test_n is not None:
                    for b_idx, cap in pairs[:8]:
                        print(f"  TEST base={b_idx}: {cap}")
    finally:
        pbar.close()
        if fout is not None:
            fout.close()

    elapsed = time.time() - t0
    print(f"[Phase 1 VLM] Finished {processed} crops in {elapsed:.1f}s ({processed/max(elapsed,1e-3):.1f} img/s)!")

    del model, processor
    torch.cuda.empty_cache()
    return existing


@torch.no_grad()
def run_siglip_patch_encoding(
    vocab: BlockVocab,
    kept_base: np.ndarray,
    captions: Dict[int, str],
    batch_size: int = 64,
    render_threads: int = 8,
) -> None:
    print(f"\n[Phase 2 SigLIP2] Encoding {len(kept_base) * 2} bilingual V2 SigLIP2 rows...")
    t0 = time.time()
    device = torch.device("cuda")
    cond_enc = MultimodalConditioner(device=device, dtype=torch.bfloat16)
    # Free DINOv2 immediately since we only need SigLIP2!
    del cond_enc.dino, cond_enc.dino_proc
    torch.cuda.empty_cache()

    kept_set = set(int(x) for x in kept_base)
    idx_to_pos = {int(b): i for i, b in enumerate(kept_base)}
    out_sig = np.zeros((len(kept_base) * 2, 768), dtype=np.float16)

    def _render_pair(item):
        b_idx, coords, bids, states, meta = item
        bids_i = np.clip(bids.astype(np.int32), 0, vocab.size - 1)
        c_i = coords.astype(np.int32)
        s_i = states.astype(np.uint8)
        ims = []
        for rot_k in (0, 2):
            ca, sa = apply_dihedral_augment(c_i, s_i, rot_k, False)
            bg, _ = inflate_sparse_to_dense(ca, bids_i, sa)
            iso = _render_single_iso_view(bg.astype(np.uint16), vocab, rot_k=0, canvas_size=224)
            ims.append(Image.fromarray(iso, mode="RGB"))
        cap = captions.get(b_idx) or extract_clean_caption(meta) or "Minecraft architecture"
        return b_idx, ims[0], ims[1], cap

    def _flush(ready_items):
        b_idxs = [x[0] for x in ready_items]
        imgs_all = []
        txts = []
        for _, im0, im2, cap in ready_items:
            imgs_all.append(im0)
            imgs_all.append(im2)
            txts.append(cap)

        sig_txt = cond_enc.encode_siglip_text(txts)        # [B, 768]
        sig_img = cond_enc.encode_siglip_image(imgs_all)   # [2B, 768]
        sig_txt_rep = sig_txt.repeat_interleave(2, dim=0)  # [2B, 768]
        # 65% rich bilingual VLM text + 35% view-aligned isometric image
        fused = F.normalize(0.65 * sig_txt_rep + 0.35 * sig_img, dim=-1).cpu().numpy().astype(np.float16)

        for k, b_idx in enumerate(b_idxs):
            pos = idx_to_pos[b_idx]
            out_sig[2 * pos] = fused[2 * k]
            out_sig[2 * pos + 1] = fused[2 * k + 1]

    buf = []
    pbar = tqdm(total=len(kept_base), desc="Encoding V2 SigLIP2 Patch")
    with ThreadPoolExecutor(max_workers=render_threads) as pool:
        for item in _iter_kept_crops(DATA_DIR, kept_set):
            buf.append(item)
            if len(buf) >= batch_size:
                ready = list(pool.map(_render_pair, buf))
                _flush(ready)
                pbar.update(len(buf))
                buf.clear()
        if buf:
            ready = list(pool.map(_render_pair, buf))
            _flush(ready)
            pbar.update(len(buf))
            buf.clear()
    pbar.close()

    assert not np.isnan(out_sig).any() and not np.isinf(out_sig).any(), "NaN/Inf in siglips patch!"
    os.makedirs(PATCH_DIR, exist_ok=True)
    np.savez(OUT_NPZ, siglips=out_sig)
    sz_mb = os.path.getsize(OUT_NPZ) / (1024 * 1024)
    print(f"[Phase 2 SigLIP2] Done in {time.time() - t0:.1f}s! Saved {OUT_NPZ} ({sz_mb:.2f} MB, shape={out_sig.shape})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V2 bilingual VLM caption + SigLIP2 patch.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--render-threads", type=int, default=8)
    parser.add_argument("--test-n", type=int, default=None, help="Quick benchmark on first N crops (no write)")
    parser.add_argument("--skip-vlm", action="store_true", help="Skip Phase 1 and encode existing JSONL captions")
    args = parser.parse_args()

    vocab = BlockVocab.load(os.path.join(DATA_DIR, "vocab.json"))
    kept_base = np.load(KEPT_BASE_PATH).astype(np.int32)

    if args.test_n is not None:
        run_vlm_captioning(vocab, kept_base, batch_size=min(args.batch_size, args.test_n), render_threads=args.render_threads, test_n=args.test_n)
        return

    if args.skip_vlm:
        captions = _load_existing_captions(CAPTION_JSONL)
    else:
        captions = run_vlm_captioning(vocab, kept_base, batch_size=args.batch_size, render_threads=args.render_threads)

    # Print anchor bilingual captions!
    anc_rows = np.load(os.path.join(PATCH_DIR, "v2_anchor_rows_in_v1.npy"))
    print("\n=== 4 Anchor Bilingual Captions ===")
    for i, r in enumerate(anc_rows):
        b = int(r) // 2
        print(f"  Anchor #{i} (base={b}): {captions.get(b, 'MISSING')}")

    run_siglip_patch_encoding(vocab, kept_base, captions, batch_size=64, render_threads=args.render_threads)


if __name__ == "__main__":
    main()
