# Pixal3D → MLX Port Plan

This plan was written 2026-05-17 to be picked up in a fresh session. It is
self-contained: read this top-to-bottom and you'll have everything you need.

## Goal

Port [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D) (SIGGRAPH 2026,
pixel-aligned image-to-3D, built on the TRELLIS-2 backbone) to **MLX on Apple
Silicon**. The user has an M3 Ultra 256GB and is comparing 3D generators for
his Unreal Engine prop pipeline; an MLX-native Pixal3D would join the
already-working `trellis2-apple` and `hunyuan3d-apple` ports.

Success = a CLI + Gradio UI that produces a textured GLB on Mac, with quality
in the ballpark of the reference Hugging Face demo, without requiring CUDA.

## Three precursor repos to leverage

| Repo | Branch | What it is | What to take |
|---|---|---|---|
| [pedronaugusto/trellis2-apple](https://github.com/pedronaugusto/trellis2-apple) | `main` | Working MLX port of TRELLIS-2 with custom Metal backends | The entire `mlx_backend/` directory + the `mtldiffrast`/`mtlmesh`/`mtlbvh`/`mtlgemm` packages |
| [pawel-mazurkiewicz/Pixal3D-mac](https://github.com/pawel-mazurkiewicz/Pixal3D-mac) | `feat/apple-silicon-port` | In-progress MPS (PyTorch) port, stuck on texture quality | Bug-fix patches to upstream Pixal3D files; pamo CPU QEM simplifier as last-resort fallback; texture-bake reference code |
| [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D) | `main` | Upstream Pixel3D source | Everything else; this is the codebase you're porting |

All three are already cloned on disk:
- `/Volumes/OSCOO PSSD/ai-tools/trellis2-apple` — working MLX, Trellis2 UI runs on port 7860
- `/Volumes/OSCOO PSSD/ai-tools/Pixal3D-mac` — has `feat/apple-silicon-port` checked out
- `/Volumes/OSCOO PSSD/ai-tools/hunyuan3d-apple` — adjacent reference (separate model, also MLX-ported by pedronaugusto)

## What Pixal3D adds on top of TRELLIS-2

From reading `Pixal3D-mac/pixal3d/pipelines/pixal3d_image_to_3d.py` and the model card:

1. **`DinoV3ProjFeatureExtractor`** — Pixal3D's whole novelty. Instead of TRELLIS-2's cross-attention to DINOv3 features, this explicitly back-projects pixel features into 3D voxel space using camera intrinsics. The math: `world coords → camera frame → image-plane via projection matrix → bilinear sample`. Lives in `pixal3d/modules/image_feature_extractor.py`.
2. **Four separate conditioning models** — one per stage (SS, shape-512, shape-1024, tex-1024), each holding its own DinoV3Proj weights. Trellis2 has one cond model shared across stages.
3. **Camera-aware conditioning** — pipeline `run()` accepts `camera_angle_x`, `distance`, `mesh_scale`. The upstream uses MoGe-2 to *estimate* camera intrinsics from the input image when not supplied.
4. **Pipeline orchestration in `pixal3d_image_to_3d.py`** — copy of `trellis2_image_to_3d.py` with stage tags and 4 cond models routed by stage.

Everything else (flow models, decoders, samplers, SparseTensor, mesh rep) is
identical to TRELLIS-2.

## Critical discoveries from the research session (2026-05-17)

Read these before doing anything. They will save days.

### 1. `trellis2-apple` uses custom Metal-native backends

When you install per its `requirements_macos.txt`, you get:
- `mtldiffrast` (replaces nvdiffrast)
- `cumesh` (actually `mtlmesh` from pedronaugusto; the package name is `cumesh`)
- `flex_gemm` (replaces CUDA flex_gemm)
- `mtlbvh` (replaces CUDA BVH)

These are written in Metal Shading Language by pedronaugusto. They are
**different from the broken `cumesh.metallib` binary** that ships with
upstream `cumesh` and that `Pixal3D-mac` is stuck on.

### 2. The `Pixal3D-mac` "phase 6 blocked" is structural, not pamo's fault

Read `Pixal3D-mac/PAMO_PORT_PLAN.md` and the Session 4 log in
`Pixal3D-mac/SESSION_NOTES.md`. tl;dr:

- pamo (the Python QEM port) is correct — verified on a clean icosphere.
- The Pixal3D FDG cap mesh extraction emits **904k non-manifold edges out of 12.18M (7.4%)**.
- Any QEM simplifier (CUDA cumesh, Metal cumesh, pamo) enriches the NME fraction.
- The Mac downstream cleanup (`repair_non_manifold_edges` → `remove_small_connected_components` → `fill_holes`) over-splits and dust-culls the NME-heavy post-simplify mesh.
- Net effect: any aggressive simplification produces holes; `--skip-decimation` produces clean geometry but ~347MB GLBs with texture-confetti UVs.

The pawel-mazurkiewicz port hit this wall **because the broken cumesh.metallib
binary was its decimation step**. We are not necessarily stuck there if
pedronaugusto's `mtlmesh` produces clean output (untested).

### 3. The Gradio + MLX threading issue (fixed today in trellis2-apple)

Gradio runs handlers on anyio worker threads. MLX requires `Stream(gpu, 0)` to
be registered in each thread that calls `mx.eval()`. The fix already landed in
`/Volumes/OSCOO PSSD/ai-tools/trellis2-apple/app_mlx.py`:

```python
# Pin all MLX work to one thread; load + inference both go through this executor
_mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")

def _mlx_init():
    mx.set_default_device(mx.gpu)
    mx.default_stream(mx.gpu)
    mx.eval(mx.zeros((1,)))

_mlx_executor.submit(_mlx_init).result()
```

And both the pipeline load and `pipeline.run()` call go through
`_mlx_executor.submit(...).result()`. Copy this pattern verbatim for the
Pixal3D MLX Gradio app.

### 4. HuggingFace gated weights you'll hit

- `microsoft/TRELLIS.2-4B` — required by `trellis2-apple` (already cached on disk)
- `facebook/dinov3-vitl16-pretrain-lvd1689m` — gated, takes hours/days for Meta approval. **User's HF account `neohomarus` has already been approved.**
- `briaai/RMBG-2.0` — gated background removal, used by TRELLIS-2 pipeline. **Already approved.**
- Pixal3D's own checkpoints — public, but require `kornia`, `timm`, `pytorch_lightning` (not in requirements_macos.txt) — install them up front.

### 5. RealESRGAN weight gotcha (only relevant if borrowing Hunyuan paint path)

If we route Pixal3D's shape output through Hunyuan3D-2.1's MLX paint pipeline
(see Section "Branch B" below) for texturing: the upstream `hunyuan3d-apple`
silently initializes the upscaler with random weights if
`hy3dpaint/ckpt/RealESRGAN_x4plus.pth` is missing. Result: all texture R
channels are dead. **The weights file is already downloaded at
`/Volumes/OSCOO PSSD/ai-tools/hunyuan3d-apple/hy3dpaint/ckpt/RealESRGAN_x4plus.pth`**.

### 6. Hunyuan3D-2.1-mac base color JPEG channel-swap (if borrowing paint path)

Even with RealESRGAN weights, Hunyuan's MLX paint pipeline writes its base
color texture JPEG with R and B channels swapped relative to the multiview
input. There's a workaround in
`/Volumes/OSCOO PSSD/ai-tools/hunyuan3d-apple/gradio_mlx_ui.py:_swap_rb_in_base_color`
— copy/adapt if you go down Branch B.

## The hinge decision: empirical Phase 0.5 test

**Resolved 2026-05-19: Branch A.** Ran `phase05_hinge.py` (in this repo) on
`Pixal3D-mac/assets/images/0_img.png` (turtle figurine with cityscape shell)
at 1024_cascade. The `remesh=False` GLB renders as a coherent turtle (muted
colors in default macOS viewer, likely a PBR rendering limitation rather
than a model defect). `mtlmesh.simplify` is sound on Pixal3D-style topology.

Watch-outs observed during the test:
- `remesh=True` produces wireframe-only output on Apple Silicon. Stay on
  `remesh=False` (matches `app_mlx.py`'s default).
- Don't be fooled by connected-component count: TRELLIS-2's voxel mesh
  extraction produces tens of thousands of graph-disconnected pieces that
  render as one coherent shape. The visual GLB check is the only reliable
  signal.
- `assets/teaser.png` in the Pixal3D-mac repo is a multi-object marketing
  gallery, NOT a single-subject input. Don't use it as a Phase 0.5 input
  image — the network has no chance.

**Historical context (kept for reference):** It takes maybe 2 hours of human
time and decides which branch of the plan you're on.

### Test goal
Determine whether `trellis2-apple`'s `mtlmesh.simplify` produces a clean GLB
on an NME-heavy FDG-style mesh — i.e., whether the cumesh Metal port is sound,
or has the same winding-flip-reject bug as the upstream `cumesh.metallib`.

### Test procedure

1. Make sure trellis2-apple is running. From a fresh shell:
   ```bash
   cd "/Volumes/OSCOO PSSD/ai-tools/trellis2-apple"
   source .venv/bin/activate
   python app_mlx.py
   ```
   Open http://127.0.0.1:7860.

2. Drop in an image that produces a topologically nasty mesh (anything with
   thin features, hollows, or fur):
   - `Pixal3D-mac/assets/teaser.png` is a known reference image
   - or pick something from `~/Projects/products/unreal-slice-gen` if there's a
     prop reference image

3. Set Resolution to 1024 (matches Pixal3D's `1024_cascade`). Generate.

4. Save the resulting GLB. Inspect with:
   ```python
   import trimesh
   m = trimesh.load("sample.glb")
   # If scene: m = m.dump(concatenate=True)
   print("verts:", len(m.vertices), "faces:", len(m.faces))
   # Edge-manifold check via trimesh:
   print("watertight:", m.is_watertight)
   print("euler:", m.euler_number)
   ```
   Open in Blender too — visual gut check for missing chunks, holes,
   inverted faces.

5. Compare against the reference Hunyuan3D-2.1 output for the same image
   (you have `hunyuan3d-apple` configured and working).

### Decision rule

- **Clean geometry, ~target face count, no missing chunks** → `mtlmesh` is
  sound. Proceed to **Branch A**.
- **Missing chunks, sub-target face count, or inverted faces in the GLB** →
  `mtlmesh` has the same bug. Proceed to **Branch B** or **Branch C**.

## Branch A: mtlmesh works — full MLX port (estimated ~2 weeks solo)

This is the clean path.

### Phase 1 — Scaffold (½ day)
- Fork `TencentARC/Pixal3D` → `pixal3d-mlx` on the user's GitHub.
- Clone into `/Volumes/OSCOO PSSD/ai-tools/pixal3d-mlx/`.
- Create branch `mlx-port`.
- Copy `trellis2-apple/mlx_backend/` → `pixal3d-mlx/mlx_backend/` as a starting point.
- Copy `trellis2-apple/requirements_macos.txt` → adapt for Pixal3D extras (add `kornia`, `timm`, `pytorch_lightning`).
- Copy the 4 Pixal3D-mac patches in:
  - `pixal3d/models/sc_vaes/fdg_vae.py`
  - `pixal3d/modules/sparse/attention/full_attn.py`
  - `pixal3d/pipelines/rembg/BiRefNet.py`
  - `pixal3d/representations/mesh/base.py`
  - These are device-aware buffer fixes and CUDA-guard skips.
- Verify import + smoke test: load TRELLIS-2's MLX modules, ensure they all
  import under Python 3.11 and the Metal extensions resolve.

### Phase 2 — Recon (½ day) — DONE 2026-05-19

**Key findings (some override earlier assumptions in this doc):**

1. **The 4 "cond models" share ONE set of DINOv3 weights.** They are 4 module
   instances of `DinoV3ProjFeatureExtractor` with different `image_size` /
   `grid_resolution` / `use_naf_upsample` settings — not 4 separately-trained
   checkpoints. inference.py rebuilds them externally after `from_pretrained`.
   No new image-cond weights to convert.

   | Stage | image_size | grid_res | NAF | NAF target |
   |---|---|---|---|---|
   | ss | 512 | 16 | no | — |
   | shape_512 | 512 | 32 | yes | 512 |
   | shape_1024 | 1024 | 64 | yes | 512 |
   | tex_1024 | 1024 | 64 | yes | 1024 |

2. **HF pipeline.json publishes the TRELLIS-2 path**, not the proj path.
   `name: Trellis2ImageTo3DPipeline`, `image_cond_model: DinoV3FeatureExtractor`
   (single). The 7 safetensors total 24 GB:
   - `ss_flow_img_dit_1_3B_64_bf16` (5.4 GB) + `ss_dec_conv3d_16l8_fp16` (148 MB)
   - `slat_flow_img2shape_dit_1_3B_512_bf16` (5.5 GB)
   - `slat_flow_img2shape_dit_1_3B_1024_bf16` (5.5 GB)
   - `slat_flow_imgshape2tex_dit_1_3B_1024_bf16` (5.5 GB)
   - `shape_dec_next_dc_f16c32_fp16` (949 MB) + `tex_dec_next_dc_f16c32_fp16` (949 MB)

3. **`DinoV3ProjFeatureExtractor` returns 2 outputs**: `z_global` ([B, 1+num_reg, D])
   and `z_proj` ([B, R³, D] or [B, R³, 2D] with NAF concat). The pipeline routes
   z_proj differently per stage — for shape/tex stages, it's reshaped to
   [B, R, R, R, D] and indexed by `coords[:, 1:4]` (integer voxel indices), then
   wrapped in a SparseTensor. Not a grid_sample — pure indexing.

4. **NAF upsampler is loaded from `torch.hub('valeoai/NAF', 'naf')`.** Frozen,
   only ~25M params. 3 of 4 stages use it (all except `ss`). MLX port deferred —
   PT-MPS fallback acceptable for Phase 6 testing.

5. **Pipeline-level differences vs Trellis2:**
   - 4 `image_cond_model_*` slots (set to None in from_pretrained; populated by
     `inference.py:init_pipeline`)
   - `run()` accepts `camera_params={camera_angle_x, distance, mesh_scale}`
   - Only `1024_cascade` and `1536_cascade` pipeline types supported (no `512`/`1024`)
   - cond dict is `{'global': ..., 'proj': ...}`, not a single tensor
   - HR resolution auto-clamps down by `max_num_tokens` budget
   - Cascade: LR(512) → upsample 4× → HR(1024 or 1536), with HR cond fetched at HR coords

6. **`mx.grid_sample` does NOT exist** in MLX 0.31.2 (earlier note in this doc
   was wrong). Hand-rolled 2D bilinear sampler matches `F.grid_sample(align_corners=False,
   padding_mode='border')` to fp32 precision (max diff 2.4e-7). ~30 lines. See
   Phase 3.

7. **Sparse attention backend on Apple**: pamo's minimal patch (allow `'naive'`)
   applied. With `ATTN_BACKEND=sdpa` env var, the patched fallback codepath runs.
   trellis2-apple has a faster `flex_gemm_sparse_attn` (Metal flash-attn-v2, 5–15×
   over SDPA-CPU-bounce) but porting requires changes in `full_attn.py` — Phase 6
   perf work.

**Math sketch for back-projection** (in `pixal3d/trainers/.../image_conditioned_proj.py`,
extracted in this session — to be re-implemented in MLX during Phase 3):

```
ProjGrid:
  grid = meshgrid(linspace(-1,1,R)³)                  # [R³, 3]
  rotation = [[1,0,0],[0,0,-1],[0,1,0]]               # to Blender axes
  grid_blender = grid @ rotation.T / (2 * mesh_scale)

  M = front_view_transform_matrix.clone()             # [B, 4, 4]
  M[:, 1, 3] = -distance                              # set camera translation

  world_to_camera = inv(M)                            # fp32
  cam = homog(grid_blender) @ world_to_camera.T       # [B, N, 4]→[B, N, 3]
  depth = -cam[..., 2]                                # Blender convention

  f = 16 / tan(camera_angle_x / 2)                    # mm
  f_px = f * resolution / 32.0                        # pixels
  x_ndc = f_px * cam[..., 0] / -cam[..., 2]
  y_ndc = f_px * cam[..., 1] / -cam[..., 2]
  x_px = x_ndc + resolution/2
  y_px = -y_ndc + resolution/2                        # flip Y

  uv_norm = ((x_px, y_px) + 0.5) / resolution * 2 - 1 # NDC for grid_sample
  z_proj = bilinear_sample(features_map_bhwc, uv_norm, padding='border')
```

(Original Phase 2 todos for historical reference: diff pipelines, read
image_feature_extractor, catalog HF checkpoints, verify mx.grid_sample.)

### Phase 3 — Port DinoV3ProjFeatureExtractor (2–3 days)
File: `mlx_backend/dinov3_proj.py`

- Subclass / reuse `mlx_backend/dinov3.py` (trellis2-apple's MLX DINOv3 trunk).
- Implement back-projection:
  1. World-space voxel positions (passed in) → camera frame via mv matrix
  2. Camera frame → image plane via projection (camera_angle_x → fov)
  3. Bilinear sample DINOv3 patch features at the projected pixel coords
  4. Concatenate sampled features with whatever existing conditioning channels exist

- Write a numerical-parity test:
  - Load the PyTorch reference DinoV3ProjFeatureExtractor on CPU
  - Load the MLX version
  - Run both on `Pixal3D/assets/test_image/0.png` (look in upstream repo)
  - Assert max abs diff < 1e-3 on the output features

### Phase 4 — Pipeline orchestration (2 days)
- File: `mlx_backend/pipeline.py` (extend `trellis2-apple`'s loader)
- Add 4 cond model slots; route by stage tag (`ss`, `shape_512`,
  `shape_1024`, `tex_1024`)
- Plumb camera params through `pipeline.run()`
- Add MoGe-2 camera estimation step (or accept `--fov` from CLI to bypass)
- Pipe flow models and decoders through trellis2-apple's existing adapters

### Phase 5 — Weight loading (1 day)
- Mirror trellis2-apple's `pipeline.json` resolution but for Pixal3D's
  checkpoint layout
- Convert 4 cond model `.safetensors` → MLX:
  - The conversion is probably just a remap of conv weight axes
    (NCHW → NHWC). Same recipe as `mlx_backend/esrgan.py:convert_esrgan_weights`.
  - Don't reorder by layer name; just transpose 4D conv weights.
- Validate by loading + forward pass with random input

### Phase 6 — End-to-end (1–2 days) — DONE 2026-05-19
- Wire `inference.py` MLX path (mirror upstream's `inference.py` but route
  through MLX pipeline) — `run_pixal3d_mlx.py`
- Use `mtlmesh` (cumesh-Metal from trellis2-apple) for all mesh post-proc
- First successful GLB generation — `phase4_turtle.glb`, 191s inference +
  55s post on M3 Ultra
- `o_voxel.postprocess.to_glb` worked through trellis2-apple's existing
  Metal mtlmesh path — no need for the 706-line CPU fallback.

#### Phase 6 perf experiments (no-op results, recorded for posterity)

Tried two speed levers that PLAN.md and trellis2-apple advertised; neither
moved the needle on our MLX hot path. Both code changes left in tree
(faithful ports) but documented as no-ops.

1. **`flex_gemm_sparse_attn`** (env `ATTN_BACKEND=flex_gemm_sparse_attn`).
   trellis2-apple claims 5-15× over SDPA-padded-CPU-bounce. Ported the
   matching codepath into `pixal3d/modules/sparse/attention/full_attn.py`.
   Result: 191s sdpa → 217s flex_gemm (+14%). Why: the patched function is
   PT-side `sparse_scaled_dot_product_attention`, but our MLX adapters
   intercept flow models and decoders before PT attention is ever called.
   The env var only matters for pure-PT inference. Real lever for MLX would
   be a bridge from MLX-side attention to PT+flex_gemm per call — likely
   bridge-cost-dominated, not attempted.

2. **`mx.compile` in proj mode**. The original code gated compile out when
   cond is a dict (mx.compile can't trace dicts as inputs). Refactored to
   add `_run_blocks_proj{,_no_rope}` that take cond as separate positional
   `(global, proj)` args and rebuild the dict inside. Result: 191s sdpa →
   198s compile (+4%). Steady-state per-step matches sdpa, but the one-time
   trace cost (5-9s per flow-model first-step) eats into the 12-step
   sampler budget. Would amortize better at higher step counts. Reverted to
   keep the code simple; conclusion is MLX dynamic execution is already at
   the kernel-fusion ceiling for our block shape.

Net: 4 min wall-clock is close to optimal for this stack on M3 Ultra.
Open speed paths that haven't been explored: reducing `max_num_tokens` for
1536_cascade, dropping sampling steps, and (speculatively) a direct
MLX-side flex_gemm bridge for sparse attention.

### Phase 7 — Parity / quality (2–3 days)
- Generate same image through HF Spaces (CUDA reference) and local MLX port.
- Compare: vertex count, chamfer distance, texture PSNR.
- Iterate on numerical mismatches. Likely culprits:
  - Bilinear sample boundary handling differs between CUDA, MPS, MLX
  - fp16 vs fp32 accumulators in the cond model
  - Camera coord conventions (Y-up vs Z-up; right-handed vs left-handed)
- Use `Pixal3D-mac/SESSION_NOTES.md` Session 2 + Session 4 logs as bug-spotter
  references.

### Phase 8 — UI + packaging (½ day)
- Adapt `gradio_mlx_ui.py` pattern from
  `/Volumes/OSCOO PSSD/ai-tools/hunyuan3d-apple/gradio_mlx_ui.py` (the
  thin-wrapper-around-API-server pattern)
- Use the dedicated MLX thread executor (see Discovery #3 above)
- Document Hugging Face weight downloads, gating gotchas
- Write `requirements_macos.txt`, `setup.sh`

### Phase 9 — Release (½ day)
- Open a PR on `pedronaugusto/trellis2-apple` or open a new repo
  `pedronaugusto/pixal3d-apple` (preferred — keeps it adjacent to the other
  ports for visibility)
- Open an issue on `pawel-mazurkiewicz/Pixal3D-mac` linking the MLX port

## Branch B: mtlmesh broken — hybrid via Hunyuan paint (estimated ~1 week solo)

If Phase 0.5 reveals `mtlmesh.simplify` has the same winding-flip-reject bug,
we sidestep the mesh post-processing wall by using Pixal3D **only for shape
generation** and routing the mesh through Hunyuan3D-2.1's MLX paint pipeline
(which we got working today) for textures.

- Phase 1–5 same as Branch A but stop after shape generation succeeds.
- Phase 6: Export untextured GLB. Verify it loads cleanly.
- Phase 7: Call out to Hunyuan paint pipeline:
  - Either via subprocess to `hunyuan3d-apple/texture_cli.py`
  - Or via HTTP POST to the API server `hunyuan3d-apple/api_server.py:/texture`
    (already wired up in `gradio_mlx_ui.py` from today's session)
- Phase 8–9: UI and release as in Branch A.

Trade-off: Pixal3D's pixel-aligned conditioning is its whole novelty, and
losing it on the texture side defeats half the value. But you still get
better geometry than TRELLIS-2 or Hunyuan alone, with PBR textures from
Hunyuan.

## Branch C: mtlmesh broken — fix it upstream (estimated 2-4 weeks)

The "right" answer if Branch B feels too compromise. Either:

- Open a PR on `pedronaugusto/mtlmesh` adding the missing winding-flip-reject
  check from CUDA `simplify.cu:128`. Difficulty depends on how the Metal
  kernel is structured.
- Port `cumesh.uv_unwrap` to Metal (angle-cluster + region-grow + parameterize
  + pack). `Pixal3D-mac/SESSION_NOTES.md` estimates 1–2 weeks for this alone.

Probably worth doing eventually but skip for v1.

## Risks to flag explicitly

1. **DINOv3 back-projection numerical parity** — bilinear sampling at
   boundaries differs subtly between CUDA / MPS / MLX. Expect 2–3 days of
   debugging in Phase 3 or Phase 7.
2. **Memory pressure** — 4 cond models + flow models (2 resolutions for shape,
   2 for texture) + decoders + ESRGAN may push past unified-memory headroom
   on 64GB Macs. Bake in low-VRAM offloading from day 1. (User has 256GB so
   should be fine for dev, but ship a `--low-vram` flag.)
3. **`Pixal3D-mac`'s phase-6 blocker** if Branch C — read `SESSION_NOTES.md`
   Sessions 2, 3, 4 carefully before starting. Lots of dead-ends documented.
4. **Camera estimation drift** — MoGe-2 on MPS gives slightly different camera
   intrinsics than on CUDA. Bias the back-projection enough to matter. Expose
   `--fov` and `--distance` overrides for repro.
5. **Swap pressure when running multiple model servers** — observed today
   that with `trellis2-apple` (15GB) + `hunyuan3d-apple` (25GB) + Gemma LLM
   (16GB) all loaded, macOS jetsam killed the Hunyuan API. Don't keep
   everything loaded during dev; use the executor pattern to lazy-load.

## Concrete first action for the next session

1. Confirm the working tree:
   ```bash
   ls /Volumes/OSCOO\ PSSD/ai-tools/trellis2-apple/.venv
   ls /Volumes/OSCOO\ PSSD/ai-tools/Pixal3D-mac
   cat /Volumes/OSCOO\ PSSD/ai-tools/pixal3d-mlx/PLAN.md  # this file
   ```

2. Re-read this PLAN.md top to bottom.

3. Run Phase 0.5 empirical test (it's the hinge).

4. Based on the result, commit to Branch A, B, or C and start Phase 1.

## Reference file paths

| What | Where |
|---|---|
| This plan | `/Volumes/OSCOO PSSD/ai-tools/pixal3d-mlx/PLAN.md` |
| trellis2-apple working tree | `/Volumes/OSCOO PSSD/ai-tools/trellis2-apple` |
| trellis2-apple MLX backend (the goldmine) | `/Volumes/OSCOO PSSD/ai-tools/trellis2-apple/mlx_backend/` |
| trellis2-apple Gradio MLX-thread pattern | `/Volumes/OSCOO PSSD/ai-tools/trellis2-apple/app_mlx.py` |
| Pixal3D-mac MPS port (reference) | `/Volumes/OSCOO PSSD/ai-tools/Pixal3D-mac` (branch `feat/apple-silicon-port`) |
| Pixal3D-mac pamo Python QEM | `/Volumes/OSCOO PSSD/ai-tools/Pixal3D-mac/pixal3d/utils/pamo_simplify.py` |
| Pixal3D-mac cumesh CPU ports | `/Volumes/OSCOO PSSD/ai-tools/Pixal3D-mac/pixal3d/utils/cumesh_port/` |
| Pixal3D-mac session notes | `/Volumes/OSCOO PSSD/ai-tools/Pixal3D-mac/SESSION_NOTES.md` |
| Pixal3D-mac phase 6 detailed log | `/Volumes/OSCOO PSSD/ai-tools/Pixal3D-mac/PAMO_PORT_PLAN.md` |
| hunyuan3d-apple working tree (paint path reference) | `/Volumes/OSCOO PSSD/ai-tools/hunyuan3d-apple` |
| hunyuan3d-apple gradio wrapper with texture endpoint | `/Volumes/OSCOO PSSD/ai-tools/hunyuan3d-apple/gradio_mlx_ui.py` |
| Upstream Pixal3D source | https://github.com/TencentARC/Pixal3D |
| Pixal3D-mlx target repo (to be created) | `/Volumes/OSCOO PSSD/ai-tools/pixal3d-mlx` |

## Key commits / PRs to reference

- `pedronaugusto/trellis2-apple`'s `mlx_backend/` is the implementation pattern reference
- `pedronaugusto/mtlmesh` — the Metal cumesh replacement (its source structure dictates whether Branch C is feasible)
- `pawel-mazurkiewicz/Pixal3D-mac` commit `7b62a8ea` ("WIP: pamo Mac/MPS port (phases 4-5 done, phase 6 blocked)") is the most current state
