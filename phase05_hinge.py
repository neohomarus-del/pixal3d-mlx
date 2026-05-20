"""Phase 0.5 hinge test for Pixal3D MLX port (see PLAN.md).

Generates a 1024-resolution textured GLB through trellis2-apple's MLX
pipeline on Pixal3D-mac/assets/teaser.png. The decimation step inside
o_voxel.postprocess.to_glb is what exercises mtlmesh.simplify -- the
function whose correctness decides Branch A vs B/C.

Run from trellis2-apple/ with its venv active:
    cd "/Volumes/OSCOO PSSD/ai-tools/trellis2-apple"
    source .venv/bin/activate
    python "/Volumes/OSCOO PSSD/ai-tools/pixal3d-mlx/phase05_hinge.py"
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
from PIL import Image

TRELLIS_DIR = "/Volumes/OSCOO PSSD/ai-tools/trellis2-apple"
PIXAL_DIR = "/Volumes/OSCOO PSSD/ai-tools/pixal3d-mlx"
INPUT_IMAGE = "/Volumes/OSCOO PSSD/ai-tools/Pixal3D-mac/assets/images/0_img.png"
WEIGHTS = os.path.join(TRELLIS_DIR, "weights/TRELLIS.2-4B")
OUTPUT_GLB = os.path.join(PIXAL_DIR, "phase05_turtle_1024_remesh.glb")

sys.path.insert(0, TRELLIS_DIR)
os.chdir(TRELLIS_DIR)

# Pin MLX work to a single thread (same pattern as app_mlx.py).
_mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


def _mlx_init():
    mx.set_default_device(mx.gpu)
    mx.default_stream(mx.gpu)
    mx.eval(mx.zeros((1,)))


_mlx_executor.submit(_mlx_init).result()


def main():
    from mlx_backend.pipeline import create_mlx_pipeline, to_glb

    print(f"[phase05] Input:   {INPUT_IMAGE}")
    print(f"[phase05] Weights: {WEIGHTS}")
    print(f"[phase05] Output:  {OUTPUT_GLB}")

    if not os.path.exists(INPUT_IMAGE):
        sys.exit(f"missing input image: {INPUT_IMAGE}")

    t0 = time.time()
    pipeline = _mlx_executor.submit(create_mlx_pipeline, weights_path=WEIGHTS).result()
    print(f"[phase05] Pipeline loaded in {time.time() - t0:.1f}s")

    image = Image.open(INPUT_IMAGE).convert("RGBA")
    image = pipeline.preprocess_image(image)

    t0 = time.time()
    meshes = _mlx_executor.submit(
        pipeline.run,
        image,
        seed=42,
        sparse_structure_sampler_params={"steps": 12, "guidance_strength": 7.5},
        shape_slat_sampler_params={"steps": 12, "guidance_strength": 7.5},
        tex_slat_sampler_params={"steps": 12, "guidance_strength": 1.0},
        pipeline_type="1024_cascade",
    ).result()
    print(f"[phase05] Inference: {time.time() - t0:.0f}s")

    mesh = meshes[0]
    print(f"[phase05] Mesh: verts={mesh.vertices.shape[0]:,} faces={mesh.faces.shape[0]:,}")

    t0 = time.time()
    to_glb(
        mesh,
        OUTPUT_GLB,
        decimation_target=1_000_000,
        texture_size=2048,
        remesh=True,
        verbose=True,
    )
    print(f"[phase05] Post-process: {time.time() - t0:.0f}s")
    print(f"[phase05] DONE -> {OUTPUT_GLB}")


if __name__ == "__main__":
    main()
