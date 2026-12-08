"""
Ouranos-ArchDSL CLI — Direct control interface for both Users and AI Agents.

Examples:
  # 1. Compile a direct blueprint JSON (Agent direct control / zero API key):
  python scripts/ouranos_dsl_cli.py --blueprint bp.json --out runs/dsl_out/lighthouse.schem

  # 2. Generate from Chinese prompt using configured Online LLM + 4-View Visual Critic Loop:
  python scripts/ouranos_dsl_cli.py --prompt "海边悬崖红白条纹高耸灯塔配木栈道码头" --out runs/dsl_out/lighthouse.schem

  # 3. Conversationally edit an existing blueprint:
  python scripts/ouranos_dsl_cli.py --edit-blueprint bp.json --prompt "把灯塔再加高12格，旁边多加两棵松树" --out runs/dsl_out/lighthouse_v2.schem
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.arch_dsl import compile_arch_dsl
from mcvoxel.arch_llm import OnlineLLMConfig, generate_with_arch_dsl, edit_arch_dsl_blueprint
from mcvoxel.exporter import export_sponge_schem_v3, render_4view_preview


def main() -> None:
    parser = argparse.ArgumentParser(description="Ouranos-ArchDSL CLI (Compile / Online LLM Plan / Edit)")
    parser.add_argument("--prompt", type=str, default="", help="Chinese/English architectural prompt or edit instruction")
    parser.add_argument("--blueprint", type=str, default=None, help="Path to direct Ouranos-ArchDSL JSON blueprint")
    parser.add_argument("--edit-blueprint", type=str, default=None, help="Existing blueprint JSON to conversationally edit")
    parser.add_argument("--size", type=int, nargs=3, default=[96, 96, 96], help="Canvas W H D (e.g. 96 96 96 or 128 112 128)")
    parser.add_argument("--out", type=str, required=True, help="Output .schem file path")
    parser.add_argument("--critique-rounds", type=int, default=None, help="Override 4-view visual self-critique rounds (0..3)")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    vocab_p = os.path.join(ROOT, "data", "curated_stage2_shards", "vocab.json")
    vocab = BlockVocab.load(vocab_p) if os.path.exists(vocab_p) else DEFAULT_VOCAB

    t0 = time.time()
    cfg = OnlineLLMConfig.load()
    if args.critique_rounds is not None:
        cfg.max_critique_rounds = args.critique_rounds

    if args.blueprint:
        with open(args.blueprint, "r", encoding="utf-8") as f:
            bp = json.load(f)
        bg, sg, audit = compile_arch_dsl(bp, vocab=vocab, seed=args.seed)
        history = [{"stage": "direct_compile"}]
    elif args.edit_blueprint:
        with open(args.edit_blueprint, "r", encoding="utf-8") as f:
            old_bp = json.load(f)
        bg, sg, bp, audit = edit_arch_dsl_blueprint(old_bp, args.prompt, cfg=cfg, vocab=vocab, seed=args.seed)
        history = [{"stage": "conversational_edit"}]
    else:
        if not args.prompt:
            raise SystemExit("Please specify --prompt or --blueprint")
        bg, sg, bp, audit, history = generate_with_arch_dsl(
            args.prompt, cfg=cfg, canvas_size=tuple(args.size), vocab=vocab, seed=args.seed
        )

    export_sponge_schem_v3(bg, sg, args.out, vocab=vocab, postprocess=True)
    png_out = os.path.splitext(args.out)[0] + ".png"
    bp_out = os.path.splitext(args.out)[0] + ".blueprint.json"
    title = bp.get("title") or os.path.splitext(os.path.basename(args.out))[0]
    render_4view_preview(
        bg, vocab, tile_size=256, out_path=png_out,
        title=f"Ouranos-ArchDSL | {title} ({audit['total_solid']:,}b, {audit['stairs_slabs_count']}st)",
    )
    with open(bp_out, "w", encoding="utf-8") as f:
        json.dump(bp, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "schem": os.path.abspath(args.out),
        "preview_png": os.path.abspath(png_out),
        "blueprint_json": os.path.abspath(bp_out),
        "elapsed_s": round(time.time() - t0, 2),
        "audit": audit,
        "history": history,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
