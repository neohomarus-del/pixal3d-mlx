"""
End-to-end inference for Pixal3D-MLX on Apple Silicon.

Mirrors the upstream `inference.py` CLI for the proj path, swapping CUDA/PT
internals for MLX flow models + DinoV3Proj-MLX cond models + PT-MPS NAF.

Camera params: pass --manual-fov to bypass MoGe-2, or let MoGe-2 estimate
intrinsics automatically (requires `Ruicheng/moge-2-vitl` on HF).

Example:
    HF_HOME="/Volumes/OSCOO PSSD/hf_cache" \
        ATTN_BACKEND=sdpa \
        "/Volumes/OSCOO PSSD/ai-tools/trellis2-apple/.venv/bin/python" \
        run_pixal3d_mlx.py \
        --image /Volumes/OSCOO\ PSSD/ai-tools/Pixal3D-mac/assets/images/0_img.png \
        --output ./phase4_turtle.glb \
        --manual-fov 0.857
"""
import argparse
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import torch
from PIL import Image


REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
TRELLIS_DIR = "/Volumes/OSCOO PSSD/ai-tools/trellis2-apple"
sys.path.insert(0, TRELLIS_DIR)
sys.path.insert(0, REPO_ROOT)

# Upstream Pixal3D pipeline (`pixal3d/pipelines/pixal3d_image_to_3d.py`) calls
# `torch.cuda.synchronize()` in decode_latent unconditionally. On Apple this
# raises "Torch not compiled with CUDA enabled". Make it a no-op so we don't
# need to fork the pipeline file.
if not torch.cuda.is_available():
    torch.cuda.synchronize = lambda *a, **k: None

# Pin MLX work to a single thread (same pattern as trellis2-apple/app_mlx.py).
_mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


def _mlx_init():
    mx.set_default_device(mx.gpu)
    mx.default_stream(mx.gpu)
    mx.eval(mx.zeros((1,)))


_mlx_executor.submit(_mlx_init).result()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, help="Input image path")
    p.add_argument("--output", required=True, help="Output GLB path")
    p.add_argument("--weights", default="TencentARC/Pixal3D",
                   help="HF repo id or local path (default: TencentARC/Pixal3D)")
    p.add_argument("--manual-fov", type=float, default=-1.0,
                   help="FOV in radians; if positive, skip MoGe-2 estimation")
    p.add_argument("--mesh-scale", type=float, default=1.0)
    p.add_argument("--image-resolution", type=int, default=512,
                   help="Image resolution used for camera estimation (default 512)")
    p.add_argument("--extend-pixel", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pipeline-type", default="1024_cascade",
                   choices=["1024_cascade", "1536_cascade"])
    p.add_argument("--decimation-target", type=int, default=1_000_000)
    p.add_argument("--texture-size", type=int, default=2048)
    p.add_argument("--ss-steps", type=int, default=12)
    p.add_argument("--ss-guidance", type=float, default=7.5)
    p.add_argument("--shape-steps", type=int, default=12)
    p.add_argument("--shape-guidance", type=float, default=7.5)
    p.add_argument("--tex-steps", type=int, default=12)
    p.add_argument("--tex-guidance", type=float, default=1.0)
    p.add_argument("--max-num-tokens", type=int, default=49152)
    return p.parse_args()


def compute_camera_params(args, pipeline) -> dict:
    """Compute camera_params dict. Uses manual FOV if positive; else MoGe-2."""
    import torch

    if args.manual_fov > 0:
        from inference import distance_from_fov
        cam_x = float(args.manual_fov)
        grid_point = torch.tensor([-1.0, 0.0, 0.0])
        distance = distance_from_fov(
            cam_x,
            grid_point,
            torch.tensor([0 - args.extend_pixel,
                          args.image_resolution - 1 + args.extend_pixel]),
            args.mesh_scale,
            args.image_resolution,
        )["distance_from_x"]
        print(f"[Camera] manual FOV {math.degrees(cam_x):.2f}°, distance={distance:.4f}")
        return {
            "camera_angle_x": cam_x,
            "distance": distance,
            "mesh_scale": args.mesh_scale,
        }

    # MoGe-2 path. Save preprocessed image to a tmp file for upstream helper.
    from inference import load_moge_model, get_camera_params_wild_moge
    tmp_path = os.path.join(
        os.path.dirname(os.path.abspath(args.output)),
        f"_tmp_preprocessed_{int(time.time()*1000)}.png",
    )
    pipeline.preprocess_image(Image.open(args.image)).save(tmp_path)
    print("[MoGe-2] Loading + estimating...")
    moge = load_moge_model(device="mps")
    params = get_camera_params_wild_moge(
        tmp_path, moge, device="mps",
        mesh_scale=args.mesh_scale, extend_pixel=args.extend_pixel,
        image_resolution=args.image_resolution,
    )
    print(f"[Camera] MoGe-2 cam_angle_x={params['camera_angle_x']:.4f}, "
          f"distance={params['distance']:.4f}")
    try:
        os.unlink(tmp_path)
    except OSError:
        pass
    return params


def main():
    args = parse_args()
    print(f"Image:   {args.image}")
    print(f"Output:  {args.output}")
    print(f"Weights: {args.weights}")

    from mlx_backend.pipeline_pixal3d import create_mlx_pixal3d_pipeline
    from mlx_backend.pipeline import to_glb

    t0 = time.time()
    pipeline = _mlx_executor.submit(
        create_mlx_pixal3d_pipeline, weights_path=args.weights,
    ).result()
    print(f"[Pipeline] loaded in {time.time()-t0:.1f}s")

    camera_params = compute_camera_params(args, pipeline)

    image = Image.open(args.image)

    print(f"[Run] seed={args.seed} pipeline_type={args.pipeline_type}")
    t0 = time.time()
    meshes = _mlx_executor.submit(
        pipeline.run,
        image,
        seed=args.seed,
        camera_params=camera_params,
        sparse_structure_sampler_params={
            "steps": args.ss_steps, "guidance_strength": args.ss_guidance,
        },
        shape_slat_sampler_params={
            "steps": args.shape_steps, "guidance_strength": args.shape_guidance,
        },
        tex_slat_sampler_params={
            "steps": args.tex_steps, "guidance_strength": args.tex_guidance,
        },
        pipeline_type=args.pipeline_type,
        max_num_tokens=args.max_num_tokens,
    ).result()
    print(f"[Run] inference: {time.time()-t0:.0f}s")
    mesh = meshes[0]
    print(f"[Mesh] verts={mesh.vertices.shape[0]:,} faces={mesh.faces.shape[0]:,}")

    t0 = time.time()
    to_glb(
        mesh, args.output,
        decimation_target=args.decimation_target,
        texture_size=args.texture_size,
        remesh=False,
        verbose=True,
    )
    print(f"[Export] {time.time()-t0:.0f}s -> {args.output}")


if __name__ == "__main__":
    main()
