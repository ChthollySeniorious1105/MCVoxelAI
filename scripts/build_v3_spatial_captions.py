"""
V3 Spatial Long-Captioner & Multi-Token LLM Text Sequence Encoder.

Upgrades single-vector text conditioning into true multi-token spatial Cross-Attention:
  Phase 1: Renders a 448x224 DUAL-VIEW composite (Left = Isometric 3/4 view, Right = Top-Down Overhead
           layout map) for every 64^3 or 96^3 build, and runs local `Qwen2.5-VL-3B-Instruct` to generate
           rich Chinese + English SPATIAL captions describing Left / Right / Center / Back / Roof / Materials!
  Phase 2: Extracts penultimate hidden states [N_base, L_txt=64, 2048] (float16 memmap) + `text_mask.npy`
           using the SAME local Qwen2.5-VL-3B language backbone (zero extra download!) so V3 DiT-L
           attends token-by-token to complex spatial sentences like:
             "左边红墙亭子、右边小桥流水、背后一棵樱花树"

Usage:
  # For V3.0 (64^3 + multi-token spatial text warm-start on V2):
  python scripts/build_v3_spatial_captions.py --mode v2_64
  # For V3.5 (96^3 whole-castle + multi-token spatial text):
  python scripts/build_v3_spatial_captions.py --mode v3_96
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
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import BlockVocab
from mcvoxel.dataset import inflate_sparse_to_dense
from mcvoxel.exporter import _render_single_iso_view
from mcvoxel.conditioner import extract_clean_caption

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VLM_LOCAL = os.path.join(ROOT, "models", "Qwen2.5-VL-3B-Instruct")
VLM_REPO = os.environ.get("MCVOXEL_QWEN_DIR", VLM_LOCAL if os.path.isdir(VLM_LOCAL) else "Qwen/Qwen2.5-VL-3B-Instruct")


def render_topdown_overhead(block_grid: np.ndarray, vocab: BlockVocab, out_size: int = 224) -> np.ndarray:
    """Fast vectorized top-down orthographic roof/layout map with height-shading (works for any X,Y,Z shape!)."""
    sx, sy, sz = block_grid.shape
    occ = block_grid > 0
    has_any = occ.any(axis=1)  # [sx, sz]
    top_y = (sy - 1) - np.argmax(occ[:, ::-1, :], axis=1)
    xs, zs = np.meshgrid(np.arange(sx), np.arange(sz), indexing="ij")
    top_ids = np.where(has_any, block_grid[xs, top_y, zs], 0)

    rgb = vocab.colors[top_ids].astype(np.float32)  # [sx, sz, 3]
    shade = 0.65 + 0.35 * (top_y.astype(np.float32) / max(sy - 1, 1))
    rgb = np.clip(rgb * shade[:, :, None], 0, 255)
    bg = np.array([22.0, 27.0, 36.0], dtype=np.float32)
    img_arr = np.where(has_any[:, :, None], rgb, bg[None, None, :]).astype(np.uint8)
    img_arr = img_arr.transpose(1, 0, 2)
    pil = Image.fromarray(img_arr, mode="RGB").resize((out_size, out_size), Image.Resampling.NEAREST)
    return np.asarray(pil)


def render_dual_spatial_view(block_grid: np.ndarray, vocab: BlockVocab) -> Image.Image:
    """Side-by-side 448x224 composite: [Isometric 3/4 View | Top-Down Layout Map]."""
    iso = _render_single_iso_view(block_grid.astype(np.uint16), vocab, rot_k=0, canvas_size=224)
    top = render_topdown_overhead(block_grid.astype(np.uint16), vocab, out_size=224)
    comp = np.concatenate([iso, top], axis=1)  # [224, 448, 3]
    return Image.fromarray(comp, mode="RGB")


def _iter_crops(
    data_dir: str,
    crop_size: int,
    kept_set: Optional[set] = None,
) -> Iterator[Tuple[int, np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]]:
    mpath = os.path.join(data_dir, "manifest.jsonl")
    manifest: Dict[str, Dict[str, object]] = {}
    if os.path.exists(mpath):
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
                if kept_set is None or idx in kept_set:
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        with np.load(io.BytesIO(fobj.read())) as z:
                            yield idx, z["coords"].copy(), z["block_ids"].copy(), z["geom_states"].copy(), manifest.get(m.name, {})
                idx += 1


def _load_cache(jsonl_path: str) -> Dict[int, str]:
    done: Dict[int, str] = {}
    if not os.path.exists(jsonl_path):
        return done
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                done[int(r["base_idx"])] = str(r["caption"])
            except Exception:
                continue
    return done


@torch.no_grad()
def run_spatial_captioning(
    data_dir: str,
    crop_size: int,
    target_indices: List[int],
    jsonl_path: str,
    batch_size: int = 64,
    render_threads: int = 8,
) -> Dict[int, str]:
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    vocab = BlockVocab.load(os.path.join(data_dir, "vocab.json"))
    done = _load_cache(jsonl_path)
    todo_set = {int(i) for i in target_indices if int(i) not in done}
    print(f"[V3 Spatial VLM] total={len(target_indices)}, cached={len(target_indices)-len(todo_set)}, todo={len(todo_set)}")
    if not todo_set:
        return done

    if torch.cuda.is_available() and os.name == "nt":
        torch.cuda.set_per_process_memory_fraction(0.80)

    processor = AutoProcessor.from_pretrained(
        VLM_REPO,
        size={"shortest_edge": 224 * 448, "longest_edge": 224 * 448},
    )
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        VLM_REPO, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()

    def _prep(item):
        b_idx, coords, bids, states, meta = item
        bids_i = np.clip(bids.astype(np.int32), 0, vocab.size - 1)
        bg, _ = inflate_sparse_to_dense(coords.astype(np.int32), bids_i, states.astype(np.uint8), size=crop_size)
        im = render_dual_spatial_view(bg, vocab)
        hint = (extract_clean_caption(meta) or "无").replace("Minecraft建筑: ", "").replace("Minecraft地貌场景: ", "")[:48]
        vals, cnts = np.unique(bids_i[bids_i > 0], return_counts=True)
        order = np.argsort(-cnts)[:5]
        mats = ",".join(vocab.id_to_name[int(v)] for v in vals[order])
        return b_idx, im, hint, mats

    def _infer(ready, fout):
        texts, images = [], []
        for _, im, hint, mats in ready:
            prompt = (
                f"左图是MC建筑斜视角，右图是俯视平面图(主材质:{mats}; 标签:{hint})。"
                "用2句极简具体的中英文描述整体建筑类型、风格、屋顶、颜色材质及明确空间布局(如中央/左侧/右侧/后方/庭院/塔楼/树木/水景)，仿照示例格式：\n"
                "中央为红墙灰瓦中式阁楼，左侧带曲桥池塘，右侧与后方环绕粉色樱花树，主材红砖与石英 | Central Chinese pavilion with gray roof, curved bridge pond on left, pink cherry trees on right and back, red brick and quartz"
            )
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            images.append(im)

        inp = processor(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
        gen = model.generate(**inp, max_new_tokens=80, do_sample=False, use_cache=True)
        dec = processor.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        for (b_idx, _, _, _), raw_c in zip(ready, dec):
            cap = " ".join(raw_c.strip().split())[:300]
            done[b_idx] = cap
            fout.write(json.dumps({"base_idx": int(b_idx), "caption": cap}, ensure_ascii=False) + "\n")
        fout.flush()

    buf = []
    pbar = tqdm(total=len(todo_set), desc="V3 Spatial Captions")
    with open(jsonl_path, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=render_threads) as pool:
        for item in _iter_crops(data_dir, crop_size, kept_set=todo_set):
            buf.append(item)
            if len(buf) >= batch_size:
                ready = list(pool.map(_prep, buf))
                _infer(ready, fout)
                pbar.update(len(buf))
                buf.clear()
        if buf:
            ready = list(pool.map(_prep, buf))
            _infer(ready, fout)
            pbar.update(len(buf))
    pbar.close()
    del model, processor
    torch.cuda.empty_cache()
    return done


@torch.no_grad()
def encode_qwen_text_sequences(
    target_indices: List[int],
    captions: Dict[int, str],
    out_dir: str,
    max_len: int = 64,
    batch_size: int = 128,
) -> None:
    """
    Encode spatial Chinese+English captions into penultimate-layer Qwen2.5-3B hidden sequences:
      - `text_seq.npy`:  float16 [N, max_len, 2048] (memmap-ready!)
      - `text_mask.npy`: bool    [N, max_len]
    """
    from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

    os.makedirs(out_dir, exist_ok=True)
    print(f"[V3 LLM Text Seq] Encoding {len(target_indices)} spatial captions -> {out_dir} (L={max_len})...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(VLM_REPO)
    tok.padding_side = "right"
    full_m = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        VLM_REPO, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    # Keep ONLY the language backbone (frees vision tower VRAM immediately!)
    lm = full_m.model.language_model.to("cuda").eval()
    hidden_dim = int(lm.config.hidden_size)
    del full_m
    torch.cuda.empty_cache()

    N = len(target_indices)
    seq_mm = np.lib.format.open_memmap(
        os.path.join(out_dir, "text_seq.npy"), mode="w+", dtype=np.float16, shape=(N, max_len, hidden_dim)
    )
    msk_mm = np.lib.format.open_memmap(
        os.path.join(out_dir, "text_mask.npy"), mode="w+", dtype=np.bool_, shape=(N, max_len)
    )

    for start in tqdm(range(0, N, batch_size), desc="Qwen2.5-3B Text Seq"):
        end = min(N, start + batch_size)
        batch_txts = [captions.get(int(b), "Minecraft architectural build") for b in target_indices[start:end]]
        enc = tok(batch_txts, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
        ids = enc["input_ids"].to("cuda")
        am = enc["attention_mask"].to("cuda")
        out = lm(input_ids=ids, attention_mask=am, output_hidden_states=True)
        # Penultimate layer hidden states (standard FLUX/SD3/Wan2.1 practice: richest semantic geometry!)
        h = out.hidden_states[-2]
        seq_mm[start:end] = h.to(torch.float16).cpu().numpy()
        msk_mm[start:end] = am.bool().cpu().numpy()

    seq_mm.flush()
    msk_mm.flush()
    del seq_mm, msk_mm, lm
    torch.cuda.empty_cache()
    gb = os.path.getsize(os.path.join(out_dir, "text_seq.npy")) / (1024 ** 3)
    print(f"[V3 LLM Text Seq] Done in {time.time()-t0:.1f}s! text_seq.npy = {gb:.2f} GB ({N} x {max_len} x {hidden_dim})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V3 spatial long captions + Qwen2.5-3B multi-token text store.")
    parser.add_argument("--mode", choices=["v2_64", "v3_96"], required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--skip-vlm", action="store_true")
    args = parser.parse_args()

    if args.mode == "v2_64":
        data_dir = os.path.join(ROOT, "data", "curated_stage2_shards")
        crop_size = 64
        target_indices = np.load(os.path.join(ROOT, "data", "v2_kept_base_indices.npy")).astype(int).tolist()
        jsonl_path = os.path.join(ROOT, "data", "v3_64_spatial_captions.jsonl")
        out_dir = os.path.join(ROOT, "data", "v3_64_text_seq")
    else:
        data_dir = os.path.join(ROOT, "data", "v3_96_shards")
        crop_size = 96
        mpath = os.path.join(data_dir, "manifest.jsonl")
        n_total = sum(1 for _ in open(mpath, "r", encoding="utf-8"))
        target_indices = list(range(n_total))
        jsonl_path = os.path.join(ROOT, "data", "v3_96_spatial_captions.jsonl")
        out_dir = os.path.join(ROOT, "data", "v3_96_text_seq")

    if args.skip_vlm:
        caps = _load_cache(jsonl_path)
    else:
        caps = run_spatial_captioning(data_dir, crop_size, target_indices, jsonl_path, batch_size=args.batch_size)

    encode_qwen_text_sequences(target_indices, caps, out_dir, max_len=args.max_len)


if __name__ == "__main__":
    main()
