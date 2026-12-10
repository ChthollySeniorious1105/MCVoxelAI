# MCVoxelAI

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Core CPU Verification](https://github.com/ChthollySeniorious1105/MCVoxelAI/actions/workflows/verify.yml/badge.svg)](https://github.com/ChthollySeniorious1105/MCVoxelAI/actions/workflows/verify.yml)
[![Release v0.1.0](https://img.shields.io/badge/Release-v0.1.0%20showcase.zip-brightgreen)](https://github.com/ChthollySeniorious1105/MCVoxelAI/releases/tag/v0.1.0)

**Pure-PyTorch 3D Voxel Diffusion Research Suite & Neuro-Symbolic Minecraft Architecture Compiler (Java Edition 1.12.2–1.21.11).**

> **Project Lineage**: `MCVoxelAI` *(3D Voxel Diffusion Research)* → `Ouranos` *(1.0–4.0 Decoupled Geometry/Material Pipeline & ArchDSL)* → `Artismix` *(Local 0-VRAM WebGL 3D Studio)* → **[Ouranix](https://github.com/ChthollySeniorious1105/ouranix)** *(Production GPU-Accelerated Rust MCP Engine)*
>
> Looking for a ready-to-use AI Minecraft building tool? Use **[Ouranix](https://github.com/ChthollySeniorious1105/ouranix)**.
> This repository is the **zero-corpus, MIT-licensed research codebase and engineering postmortem** documenting four generations of 3D voxel generative models — and why we ultimately pivoted from end-to-end voxel diffusion to deterministic neuro-symbolic compilation.

![Ouranos ArchDSL 96³ Showcase — 8 procedurally compiled Minecraft 1.21+ builds](showcase/archdsl_96/OURANOS_ARCHDSL_SHOWCASE.png)

*All 8 builds above are 96³ Sponge v3 `.schem` structures compiled deterministically on pure CPU (`0 MB` VRAM, `0` clipped voxels, bit-exact verified via `expected/`). Download all 16 ready-to-paste Minecraft `.schem` files from [Release v0.1.0](https://github.com/ChthollySeniorious1105/MCVoxelAI/releases/tag/v0.1.0).*

---

## Results & Why We Pivoted

We trained four generations of native 3D Minecraft generative models on a single 32 GB GPU — moving from joint 534-class Voxel VAE + Rectified-Flow DiT (`Ouranos 1.0/2.0`), to decoupled binary geometry + material coloring (`Ouranos 3.0`), to 9-class architectural part segmentation (`Ouranos 3.5/4.0`), and finally to deterministic neuro-symbolic compilation (`ArchDSL`):

| Stage / Approach | Architecture & Scale | Training / Runtime | Key Measured Result |
| :--- | :--- | :--- | :--- |
| **Stage A1: `GeoVAE3D`** | 3D Binary Occupancy VAE (`64³ → 16³×8`, 30.7M params) | 4,000 steps (32 GB GPU) | **97.71% train IoU**, **96.40%** clean anchor IoU, **92.17%** under `+0.35σ` latent noise |
| **Stage A2: `GeoDiT3D-B`** | 3D Axial-RoPE Rectified-Flow DiT (211.8M params) | 15,000 steps (32 GB GPU) | Converged to **loss = 0.7469** (`bld = 1.1876`, `raw = 0.4880`); strong CFG (`‖v_all − v_u‖ = 0.5137`, `‖v_dino‖ = 0.4507`) |
| **Stage B: Neural Coloring** | `VoxelPainter3D` MaskGIT-3D (37.8M) / `MatVAE3D` (31.7M) + `MatDiT3D` / SDXL ControlNet | 12,000-step painter schedule & multi-view projection | Captures global palette mood, but struggles with 1-block discrete trim/stair/window consistency |
| **Pivot: `ArchDSL` (`96³`)** | 28-primitive Neuro-Symbolic 3D Compiler + optional BYOK LLM Planner | **~0.05s** voxel compile (`0.41s` for all 8 builds), **~0.25s** incl. `.schem` + 4-view PNG; ~15–20s w/ LLM | **0 MB GPU VRAM**, **0 clipped voxels**, exact directional stairs/slabs/logs, bit-exact reproducible |

> **Note on Archived Logs**: Because this project has been shelved for a long time, some of the original training logs and raw experiment data can no longer be recovered — apologies for the missing records.（由于项目搁置过久，部分日志数据已经翻不出来，很抱歉。）

### What We Learned (The Engineering Verdict)

On a single **32 GB GPU**, end-to-end 3D voxel diffusion **does not reach Minecraft's "buildable" bar**:

1. **Silhouettes are easy; discrete blockstates are unforgiving.** `GeoVAE3D` (`97.71%` IoU) and `GeoDiT3D-B` (`15,000` steps) learn convincing macro silhouettes, yet Minecraft's aesthetics live at single-voxel precision — stair `facing`/`half` polarity, recessed glazing depth, continuous roof ridges, and zero stray floating blocks. Even 2–3% voxel error looks broken in-game.
2. **Data curation & licensing is the real bottleneck.** Real Minecraft saves are dominated by underground rock, terrain borders, and chopped wall slices, and almost all high-craft community maps carry restrictive redistribution rights. Clean, standalone, copyright-permissive 3D training corpora are scarce.
3. **Decoupling planning from deterministic compilation wins immediately.** Moving structural assembly into a deterministic compiler (`mcvoxel/arch_dsl.py` and `mcvoxel/arch_parts.py`) eliminated floating noise, clipping, and VRAM barriers overnight — producing buildable 96³ structures in milliseconds on CPU.

That conclusion is directly why we built **[Ouranix](https://github.com/ChthollySeniorious1105/ouranix)** (a production GPU-accelerated Rust architectural engine + MCP server) and open-sourced **MCVoxelAI** under MIT as the verifiable research trail behind it.

---

## 60-Second Quick Start (Pure CPU, ~35 MB Install)

No PyTorch, no CUDA, and no checkpoints required to install `mcvoxel`, compile blueprints, run smoke tests, or inspect 3D `.schem` files:

```bash
# 1. Editable install of lightweight pure-CPU core (~35 MB: numpy, scipy, nbtlib, pillow, py7zr)
pip install -e .
# (or: pip install -r requirements-core.txt)

# 2. Run smoke tests & bit-exact golden baseline checks (~1s CPU, 0 MB VRAM)
python -m unittest discover -s tests -v    # or: pip install -e ".[dev]" && pytest -v
python scripts/verify_baseline.py

# 3. Compile a 96^3 ArchDSL JSON blueprint -> Minecraft 1.21+ Sponge v3 .schem + 4-view PNG (~0.3s CPU)
python scripts/ouranos_dsl_cli.py \
  --blueprint showcase/archdsl_96/archdsl_01_Lighthouse.blueprint.json \
  --out studio_outputs/lighthouse.schem

# 4. Launch the local Artismix WebGL 3D Inspector (0 MB VRAM, http://127.0.0.1:7860)
#    Automatically loads all 16 procedural builds in showcase/
python studio/server.py
```

*Output of step 3 (`archdsl_01_Lighthouse.blueprint.json` → `39,655` blocks, `39` unique block types, `477` directional stairs/slabs, `0` clipped voxels):*

![96³ Coastal Lighthouse 4-View Isometric Output](showcase/archdsl_96/archdsl_01_Lighthouse.png)

### Optional: BYOK LLM Blueprint Generation
Set `OURANOS_LLM_API_KEY` (or `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY` / `DASHSCOPE_API_KEY`) or use local Ollama:
```bash
python scripts/ouranos_dsl_cli.py --prompt "Coastal stone lighthouse with wooden pier" --out studio_outputs/my_build.schem
```

---

## Parametric 64³ Archetype Corpus (`mcvoxel/arch_synth.py`)

In addition to `ArchDSL`, `mcvoxel/arch_synth.py` procedurally synthesizes 13 intact standalone building archetypes with exact 9-class architectural part-segmentation ground truth and bilingual captions — allowing fully copyright-clean training of `OuranosPartNet3D` and `GeoVAE3D` without any third-party maps:

![ArchSynth 64³ Procedural Archetypes](showcase/archsynth_64/OURANOS_ARCHSYNTH_SHOWCASE.png)

---

## Repository Layout & Core Components

| Module / Directory | Purpose | Dependencies |
| :--- | :--- | :--- |
| `mcvoxel/vocab.py`, `legacy_lut.py`, `parsers.py`, `exporter.py`, `mca_writer.py`, `postprocess.py` | 534-block canonical vocab, 48-state geometry codec, 8× dihedral symmetry LUTs, 1.12.2 legacy mapping, `.mca`/`.schem`/`.litematic`/`.nbt` I/O, 4-view renderer & living-world post-processor | Core (`requirements-core.txt`) |
| `mcvoxel/arch_dsl.py`, `arch_synth.py`, `arch_parts.py`, `arch_llm.py` | 28-primitive 3D ArchDSL compiler, 13-archetype synthetic corpus generator, 9-part semantic compiler & 14 master palettes, BYOK LLM planner + 4-view critic | Core (`requirements-core.txt`) |
| `studio/server.py`, `studio/index.html` | Zero-dependency Python HTTP + Three.js WebGL 3D `.schem`/`.litematic`/mesh inspector & inference UI (with root-scoped path-traversal guard) | Core (`requirements-core.txt`) |
| `expected/`, `tests/test_smoke.py`, `scripts/verify_baseline.py` | Pytest/unittest smoke suite (all 8 `96³` ArchDSL blueprints + Sponge v3 `.schem` round-trip + 8 `64³` ArchSynth archetypes + Studio security) & bit-exact SHA-256 golden baselines | Core (`pip install -e .`) |
| `mcvoxel/models/` (`vae3d`, `dit3d`, `geovae3d`, `matvae3d`, `painter3d`, `partnet3d`, `macro_blueprint`) | All four generations of PyTorch 3D generative architectures (Masked-Head VAE, Axial-RoPE Rectified-Flow DiT, MaskGIT-3D Painter, PartNet3D, 2.5D Macro DiT) | Train (`requirements-train.txt`) |
| `mcvoxel/conditioner.py`, `qwen_text.py`, `mv_painter.py`, `mesh_voxelize.py`, `video_to_arch.py`, `web_rag.py` | Frozen DINOv2 + SigLIP2 + Qwen2.5-VL multi-token conditioning, SDXL ControlNet-Depth + OKLab multi-view painter, mesh voxelizer, video keyframe extractor, public Wikipedia/OSM lookup | Train (`requirements-train.txt`) |
| `scripts/train_*.py`, `encode_*.py`, `extract_*.py`, `build_*.py`, `generate*.py`, `notebooks/` | Complete training, latent pre-encoding, 3D BLAKE2b deduplication, VLM captioning, inference, and Colab H100 notebooks | Train (`requirements-train.txt`) |

---

## Self-Hosted GPU Training Pipeline

> **Data & Licensing Notice**: This repository ships **source code, configs, golden verification hashes, and 100% procedurally generated showcase builds only**. No third-party copyrighted maps, schematics, derived captions, or weights trained on third-party maps are included. Bring your own licensed worlds/schematics or train purely on `mcvoxel/arch_synth.py`.

```bash
# Install full PyTorch + Transformers training stack
pip install -e ".[train]"
# (or: pip install -r requirements-train.txt)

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

For decoupled `Ouranos 3.0 / 3.5 / 4.0` training (`GeoVAE3D` → `GeoDiT3D` → `OuranosPartNet3D` / `VoxelPainter3D` / `MatVAE3D` + `MatDiT3D`), see `scripts/train_geovae.py`, `scripts/train_partnet3d.py`, `scripts/train_geodit_intact.py`, `scripts/train_geodit_creative4.py`, `scripts/train_painter.py`, `scripts/train_matvae.py`, and `scripts/train_matdit.py`.

### Pretrained Auxiliary Models (Environment Variables)
- `MCVOXEL_QWEN_DIR`: Local path to `Qwen/Qwen2.5-VL-3B-Instruct` (defaults to `models/Qwen2.5-VL-3B-Instruct` or Hugging Face Hub ID).
- `MCVOXEL_MV_PAINTER_DIR`: Local directory containing SDXL + ControlNet-Depth weights (defaults to `models/sdxl_mv_painter`).
- `MCVOXEL_WONDERS_CORE_DIR`: Optional directory containing an external `wonders_core` module (only needed for `mcvoxel/megaworld_dsl.py`).

---

## Optional & External-Dependency Modules

> **Important / 重要说明**: `mcvoxel/megaworld_dsl.py` and `scripts/ouranos_megaworld_cli.py` originally relied on an external `wonders_core` (`WonderCanvas`) Anvil height-unlocker module **whose original source file was lost**.
>
> - **Attached Possible Fix (`mcvoxel/wonders_core_compat.py` — Unverified / 未经实际验证)**: A reconstructed compatibility implementation (`mcvoxel/wonders_core_compat.py`) is attached inside this repository based on `megaworld_dsl.py`'s call sites and `mcvoxel/mca_writer.py`. **Because the original `wonders_core` source file is lost, this drop-in file is a post-hoc reconstruction and has NOT been verified in a live Minecraft Java Edition client** (由于原 `wonders_core` 源文件丢失，该文件为后补重构替代文件，未经实际游戏客户端验证). Please inspect and test any exported world saves/datapacks in a backup save before use.
> - When external `wonders_core` is not present on `PYTHONPATH` / `MCVOXEL_WONDERS_CORE_DIR`, `mcvoxel/megaworld_dsl.py` automatically falls back to `mcvoxel/wonders_core_compat.py` and emits a `RuntimeWarning`.
> - All other modules — including the self-contained Minecraft Anvil `.mca` exporter (`mcvoxel/mca_writer.py` + `scripts/generate_megaworld.py`), Sponge v3 `.schem` exporter (`mcvoxel/exporter.py`), `ArchDSL`, `ArchSynth`, all PyTorch 3D models (`mcvoxel/models/`), and the Artismix WebGL Studio (`studio/server.py`) — work completely standalone with **zero** dependency on `wonders_core` or `wonders_core_compat.py`.

---

## License & Disclaimer

Released under the [MIT License](LICENSE).

Minecraft is a trademark of Mojang Synergies AB. This is an independent open-source research project and is not affiliated with or endorsed by Mojang or Microsoft.
