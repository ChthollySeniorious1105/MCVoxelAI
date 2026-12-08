# MCVoxelAI / Ouranos — 3D Voxel Diffusion & Neuro-Symbolic Architecture Suite for Minecraft

Pure-PyTorch 3D generative voxel architecture research codebase and neuro-symbolic Minecraft builder supporting **Java Edition 1.12.2–1.21.11** (`.schem`, `.litematic`, `.nbt`, and `.mca` Anvil worlds).

> **Data & Licensing Notice**: This repository contains **source code, configurations, notebooks, and 100% procedurally generated showcase examples only**. No third-party copyrighted maps, schematics, derived annotations, or model weights trained on third-party builds are bundled. Bring your own licensed schematics/worlds or train purely on procedural synthetic data (`mcvoxel/arch_synth.py`).

---

## Core Components

### 1. Voxel Infrastructure & Minecraft I/O (`mcvoxel/`)
- **`vocab.py` / `legacy_lut.py`**: 534 canonical Minecraft block vocabulary, 48-state compact geometry encoding, exact 8× dihedral symmetry lookup tables (rotating/mirroring both coordinates and directional blockstates), and legacy 1.12.2 numeric block-ID mapping.
- **`parsers.py`**: Multi-format streaming parser for `.mca` (Anvil), Sponge `.schem` (v2/v3), `.litematic`, `.schematic`, and vanilla `.nbt`, with hotspot slicing.
- **`exporter.py` / `mca_writer.py` / `postprocess.py`**: Sponge v3 `.schem` exporter, standalone `.mca` Anvil writer, shaded 4-view isometric PNG renderer, and living-world post-processing (floating debris cleanup, door pairing, fence/wall/pane connections, interior lighting).
- **`mesh_voxelize.py` / `video_to_arch.py` / `web_rag.py`**: 3D mesh (`.obj`/`.glb`/`.stl`) voxelizer, multi-view video keyframe extractor, and opt-in public API architectural reference / OpenStreetMap footprint lookup.

### 2. Multi-Generation 3D Neural Architecture (`mcvoxel/models/`)
- **Stage 1 Joint Voxel VAE (`vae3d.py`)**: 3D Masked-Head Voxel VAE (`64³ -> 16³×16`) with decoupled Occupancy (BCE + Soft Dice) and solid-only sparse Block/State heads.
- **Stage 2 3D Latent Rectified-Flow DiT (`dit3d.py`)**: 3D Axial RoPE, QK-Norm, AdaLN-Zero, SDPA FlashAttention, multimodal Cross-Attention (DINOv2 + SigLIP2 + multi-token LLM spatial text via `conditioner.py` / `qwen_text.py`), CFG, and native 3D outpainting/inpainting.
- **Decoupled Geometry & Material Pipeline (`geovae3d.py`, `matvae3d.py`, `painter3d.py`, `partnet3d.py`, `mv_painter.py`)**:
  - `GeoVAE3D` (`64³ -> 16³×8` / `96³ -> 24³×8` pure binary occupancy) + `GeoDiT3D`
  - `OuranosPartNet3D` (9-class 3D architectural part segmentation U-Net + deterministic `arch_parts.py` compiler)
  - `VoxelPainter3D` (MaskGIT-3D) / `MatVAE3D` / `MultiViewControlNetPainter` (SDXL ControlNet-Depth + OKLab quantization)
- **Macro Masterplan Generator (`macro_blueprint.py`)**: 2D Axial-RoPE DiT over 8-channel 2.5D architectural masterplans (`scripts/generate_megaworld.py`).

### 3. Pure-CPU Neuro-Symbolic Architecture & 3D Studio (`arch_dsl.py`, `arch_synth.py`, `arch_llm.py`, `studio/`)
- **`arch_dsl.py` / `arch_llm.py`**: Declarative JSON 3D architectural DSL compiler (28+ high-level primitives) with optional BYOK OpenAI-compatible / Gemini / Ollama planner & 4-view self-critique loop.
- **`arch_synth.py`**: 13-archetype parametric intact standalone 64³ building generator with ground-truth 9-class semantic part labels and bilingual captions.
- **`megaworld_dsl.py` + `scripts/ouranos_megaworld_cli.py` + `wonders_core_compat.py` *(Optional / Unverified Reconstructed Fallback)***: 1024³ macro-world DSL blueprint compiler; originally relied on an external `wonders_core` backend whose source file was lost. A reconstructed compatibility drop-in (`mcvoxel/wonders_core_compat.py`) is attached as a possible fix (**后补文件，未经实际客户端验证**; see [Optional & External-Dependency Modules](#optional--external-dependency-modules)).
- **`studio/server.py` + `studio/index.html`**: Zero-dependency local WebGL Three.js 3D schematic inspector and inference UI (`0 MB` GPU VRAM in inspector mode). Pre-populated with 16 procedurally compiled showcase builds in `showcase/` (`archdsl_96/` and `archsynth_64/`).

---

## Quick Start (Pure CPU — No Weights Required)

```bash
pip install -r requirements.txt

# 1. Compile all 8 procedural 96^3 ArchDSL showcase builds -> showcase/archdsl_96/
python scripts/benchmark_ouranos_archdsl.py --out-dir showcase/archdsl_96

# 2. Compile a single ArchDSL JSON blueprint -> .schem + 4-view PNG (~0.2s CPU)
python scripts/ouranos_dsl_cli.py \
  --blueprint showcase/archdsl_96/archdsl_01_Lighthouse.blueprint.json \
  --out studio_outputs/lighthouse.schem

# 3. Launch the local 3D WebGL Studio inspector (http://127.0.0.1:7860)
python studio/server.py
```

### Optional BYOK LLM Blueprint Generation
Set `OURANOS_LLM_API_KEY` (or `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY` / `DASHSCOPE_API_KEY`) or run local Ollama:
```bash
python scripts/ouranos_dsl_cli.py --prompt "Coastal stone lighthouse with wooden pier" --out studio_outputs/my_build.schem
```

---

## Self-Hosted Training Pipeline

Prepare your own properly licensed Minecraft `.schem` / `.litematic` / `.nbt` / `.mca` files (or generate purely synthetic training sets with `mcvoxel/arch_synth.py`):

```bash
# 1. Extract 64^3 sparse voxel shards from your own licensed builds
python scripts/extract_dataset.py --input path/to/your_builds --output data/shards --workers 8

# 2. Deduplicate and curate shards (3D translation-invariant BLAKE2b hash)
python scripts/curate_dataset.py --inputs data/shards --output data/curated_stage2_shards

# 3. Train Stage 1 3D Voxel VAE
python scripts/train_vae.py --data-dir data/curated_stage2_shards --output-dir runs/vae_v1 --steps 50000 --batch-size 4 --grad-accum 4 --resume auto

# 4. Pre-encode 16^3 x 16 FP16 latents + DINOv2/SigLIP2 features
python scripts/encode_latents.py --data-dir data/curated_stage2_shards --vae-ckpt runs/vae_v1/vae_latest.pt --output-dir data/latents_v1 --rotations 4

# 5. Train Stage 2 VoxelDiT3D
python scripts/train_dit.py --latent-dir data/latents_v1 --output-dir runs/dit_B_v1 --vae-ckpt runs/vae_v1/vae_latest.pt --vocab data/curated_stage2_shards/vocab.json --preset B --steps 100000 --batch-size 32 --grad-accum 2 --resume auto

# 6. Generate 64^3 builds or tiled 2x2 outpainted worlds
python scripts/generate.py --vae-ckpt runs/vae_v1/vae_latest.pt --dit-ckpt runs/dit_B_v1/dit_latest.pt --vocab data/curated_stage2_shards/vocab.json --out-dir outputs --count 4 --tiles 2x2
```

For decoupled Ouranos 3.0 / 3.5 / 4.0 training (`GeoVAE3D` -> `GeoDiT3D` -> `OuranosPartNet3D` / `VoxelPainter3D` / `MatVAE3D` + `MatDiT3D`), see `scripts/train_geovae.py`, `scripts/train_partnet3d.py`, `scripts/train_geodit_intact.py`, `scripts/train_geodit_creative4.py`, `scripts/train_painter.py`, `scripts/train_matvae.py`, and `scripts/train_matdit.py`.

---

## Pretrained Auxiliary Models & External Backends (Environment Variables)
Local Hugging Face model paths and optional external modules can be configured without editing source files:
- `MCVOXEL_QWEN_DIR`: Local path to `Qwen/Qwen2.5-VL-3B-Instruct` (defaults to `models/Qwen2.5-VL-3B-Instruct` or Hugging Face Hub ID).
- `MCVOXEL_MV_PAINTER_DIR`: Local directory containing SDXL + ControlNet-Depth weights (defaults to `models/sdxl_mv_painter`).
- `MCVOXEL_WONDERS_CORE_DIR`: Optional directory containing an external `wonders_core` module (only needed for `mcvoxel/megaworld_dsl.py`).

---

## Optional & External-Dependency Modules

> **Important / 重要说明**: `mcvoxel/megaworld_dsl.py` and `scripts/ouranos_megaworld_cli.py` originally relied on an external `wonders_core` (`WonderCanvas`) Anvil height-unlocker module **whose original source file was lost**.
>
> - **Attached Possible Fix (`mcvoxel/wonders_core_compat.py` — Unverified / 未经实际验证)**: A reconstructed compatibility implementation (`mcvoxel/wonders_core_compat.py`) has been attached inside this repository based on `megaworld_dsl.py`'s call sites and `mcvoxel/mca_writer.py`. **Because the original `wonders_core` source file is lost, this drop-in file is a post-hoc reconstruction and has NOT been verified in a live Minecraft Java Edition client** (由于原 `wonders_core` 源文件丢失，该文件为后补重构替代文件，未经实际游戏客户端验证). Please inspect and test any exported world saves/datapacks in a backup save before use.
> - When external `wonders_core` is not present on `PYTHONPATH` / `MCVOXEL_WONDERS_CORE_DIR`, `mcvoxel/megaworld_dsl.py` automatically falls back to `mcvoxel/wonders_core_compat.py` and emits a `RuntimeWarning`. If you have the original `wonders_core`, setting `MCVOXEL_WONDERS_CORE_DIR` takes precedence automatically.
> - All other modules — including the self-contained Minecraft Anvil `.mca` world exporter (`mcvoxel/mca_writer.py` + `scripts/generate_megaworld.py`), Sponge v3 `.schem` exporter (`mcvoxel/exporter.py`), `ArchDSL` (`mcvoxel/arch_dsl.py`), `ArchSynth` (`mcvoxel/arch_synth.py`), all PyTorch 3D models (`mcvoxel/models/`), and the Artismix WebGL Studio (`studio/server.py`) — work completely standalone with **zero** dependency on `wonders_core` or `wonders_core_compat.py`.

---

## License

This project is released under the [MIT License](LICENSE).

## Disclaimer
Minecraft is a trademark of Mojang Synergies AB. This is an independent research project and is not affiliated with or endorsed by Mojang or Microsoft.
