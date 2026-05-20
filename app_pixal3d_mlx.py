"""
Gradio UI for Pixal3D-MLX on Apple Silicon.

Mirrors trellis2-apple/app_mlx.py — single-thread MLX executor so Gradio's
anyio workers never touch MLX directly — and adds Pixal3D-specific controls:
camera_angle_x (manual FOV slider in degrees), distance (auto-derived or
manual), mesh_scale, and a toggle between manual / MoGe-2-estimated camera.

Run from this directory with the trellis2-apple venv:

    cd "/Volumes/OSCOO PSSD/ai-tools/pixal3d-mlx"
    HF_HOME="/Volumes/OSCOO PSSD/hf_cache" \
        ATTN_BACKEND=sdpa \
        PYTHONPATH=".:/Volumes/OSCOO PSSD/ai-tools/trellis2-apple" \
        "/Volumes/OSCOO PSSD/ai-tools/trellis2-apple/.venv/bin/python" \
        app_pixal3d_mlx.py

Open http://127.0.0.1:7860.
"""
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import gradio as gr
import mlx.core as mx
import numpy as np
import torch
from PIL import Image


REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
TRELLIS_DIR = "/Volumes/OSCOO PSSD/ai-tools/trellis2-apple"
sys.path.insert(0, TRELLIS_DIR)
sys.path.insert(0, REPO_ROOT)

# CUDA stubs (same patch as run_pixal3d_mlx.py)
if not torch.cuda.is_available():
    torch.cuda.synchronize = lambda *a, **k: None

TMP_DIR = os.path.join(REPO_ROOT, "tmp_app")
MAX_SEED = np.iinfo(np.int32).max


# Pin all MLX work to a single thread (anyio workers do not have a default
# MLX stream; calling mx.eval() from them raises).
_mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


def _mlx_init():
    mx.set_default_device(mx.gpu)
    mx.default_stream(mx.gpu)
    mx.eval(mx.zeros((1,)))


_mlx_executor.submit(_mlx_init).result()


# Defer pipeline/inference imports until after sys.path is set up, then
# load the pipeline on the MLX thread.
pipeline = None  # populated in __main__


def get_seed(randomize_seed: bool, seed: int) -> int:
    return int(np.random.randint(0, MAX_SEED)) if randomize_seed else int(seed)


def preprocess_image(image: Image.Image) -> Image.Image:
    """Run the upstream rembg + crop preprocess."""
    if image is None:
        return None
    return pipeline.preprocess_image(image)


def _camera_params_from_ui(
    image: Image.Image,
    fov_mode: str,
    fov_degrees: float,
    distance_override: float,
    mesh_scale: float,
    image_resolution: int,
    extend_pixel: int,
) -> dict:
    """Build the camera_params dict that Pixal3DImageTo3DPipeline.run expects."""
    from inference import distance_from_fov  # upstream helper

    if fov_mode == "manual":
        cam_x = math.radians(float(fov_degrees))
        if distance_override > 0:
            dist = float(distance_override)
        else:
            grid_point = torch.tensor([-1.0, 0.0, 0.0])
            dist = distance_from_fov(
                cam_x,
                grid_point,
                torch.tensor([0 - int(extend_pixel),
                              int(image_resolution) - 1 + int(extend_pixel)]),
                float(mesh_scale),
                int(image_resolution),
            )["distance_from_x"]
        return {"camera_angle_x": cam_x, "distance": dist, "mesh_scale": float(mesh_scale)}

    # MoGe-2 path
    from inference import load_moge_model, get_camera_params_wild_moge
    tmp_path = os.path.join(TMP_DIR, f"_tmp_preprocessed_{int(time.time()*1000)}.png")
    os.makedirs(TMP_DIR, exist_ok=True)
    image.save(tmp_path)
    moge = load_moge_model(device="mps")
    params = get_camera_params_wild_moge(
        tmp_path, moge, device="mps",
        mesh_scale=float(mesh_scale),
        extend_pixel=int(extend_pixel),
        image_resolution=int(image_resolution),
    )
    try:
        os.unlink(tmp_path)
    except OSError:
        pass
    return params


def image_to_3d(
    image,
    seed,
    pipeline_type,
    # camera
    fov_mode, fov_degrees, distance_override, mesh_scale,
    image_resolution, extend_pixel,
    # sampling
    ss_steps, ss_guidance,
    shape_steps, shape_guidance,
    tex_steps, tex_guidance,
    # post
    decimation_target, texture_size,
    # session
    req: gr.Request,
    progress=gr.Progress(track_tqdm=True),
):
    user_dir = os.path.join(TMP_DIR, str(req.session_hash))
    os.makedirs(user_dir, exist_ok=True)

    cam_params = _camera_params_from_ui(
        image, fov_mode, fov_degrees, distance_override, mesh_scale,
        image_resolution, extend_pixel,
    )

    cam_info = (
        f"camera_angle_x={cam_params['camera_angle_x']:.4f} rad "
        f"({math.degrees(cam_params['camera_angle_x']):.1f}°), "
        f"distance={cam_params['distance']:.4f}, mesh_scale={cam_params['mesh_scale']}"
    )

    t0 = time.time()
    meshes = _mlx_executor.submit(
        pipeline.run,
        image,
        seed=seed,
        camera_params=cam_params,
        sparse_structure_sampler_params={
            "steps": int(ss_steps), "guidance_strength": float(ss_guidance),
        },
        shape_slat_sampler_params={
            "steps": int(shape_steps), "guidance_strength": float(shape_guidance),
        },
        tex_slat_sampler_params={
            "steps": int(tex_steps), "guidance_strength": float(tex_guidance),
        },
        pipeline_type=pipeline_type,
    ).result()
    dt_gen = time.time() - t0
    mesh = meshes[0]

    t0 = time.time()
    from mlx_backend.pipeline import to_glb
    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%dT%H%M%S") + f".{now.microsecond // 1000:03d}"
    glb_path = os.path.join(user_dir, f"pixal3d_{timestamp}.glb")
    to_glb(
        mesh, glb_path,
        decimation_target=int(decimation_target),
        texture_size=int(texture_size),
        remesh=False,
        verbose=True,
    )
    dt_post = time.time() - t0

    info = (
        f"Inference {dt_gen:.0f}s • Post {dt_post:.0f}s • "
        f"Verts {mesh.vertices.shape[0]:,} • Faces {mesh.faces.shape[0]:,}\n"
        f"Camera: {cam_info}"
    )
    return glb_path, glb_path, info


def start_session(req: gr.Request):
    os.makedirs(os.path.join(TMP_DIR, str(req.session_hash)), exist_ok=True)


def end_session(req: gr.Request):
    d = os.path.join(TMP_DIR, str(req.session_hash))
    if os.path.exists(d):
        shutil.rmtree(d, ignore_errors=True)


with gr.Blocks(title="Pixal3D MLX") as demo:
    gr.Markdown("## Pixal3D — MLX backend on Apple Silicon")

    with gr.Row():
        with gr.Column(scale=1, min_width=380):
            image_prompt = gr.Image(
                label="Input image",
                format="png", image_mode="RGBA", type="pil",
                height=400,
            )

            pipeline_type = gr.Radio(
                ["1024_cascade", "1536_cascade"],
                value="1024_cascade",
                label="Pipeline type",
            )

            with gr.Group():
                gr.Markdown("### Camera")
                fov_mode = gr.Radio(
                    ["manual", "moge2"],
                    value="manual",
                    label="FOV mode",
                    info="manual = use the slider; moge2 = MoGe-2 estimate on MPS (loads ~5GB)",
                )
                fov_degrees = gr.Slider(
                    10.0, 90.0, value=49.10, step=0.5,
                    label="FOV (degrees)",
                    info="49.10° ≈ 0.857 rad (upstream default)",
                )
                distance_override = gr.Slider(
                    0.0, 5.0, value=0.0, step=0.05,
                    label="Distance override (0 = auto from FOV)",
                )
                mesh_scale = gr.Slider(0.5, 2.0, value=1.0, step=0.05, label="Mesh scale")
                image_resolution = gr.Slider(256, 1024, value=512, step=16, label="Image resolution (for camera math)")
                extend_pixel = gr.Slider(-32, 32, value=0, step=1, label="Extend pixel")

            seed = gr.Slider(0, MAX_SEED, value=42, step=1, label="Seed")
            randomize_seed = gr.Checkbox(label="Randomize seed", value=False)

            with gr.Accordion("Sampling", open=False):
                with gr.Row():
                    ss_guidance = gr.Slider(1.0, 10.0, value=7.5, step=0.1, label="SS guidance")
                    ss_steps = gr.Slider(1, 50, value=12, step=1, label="SS steps")
                with gr.Row():
                    shape_guidance = gr.Slider(1.0, 10.0, value=7.5, step=0.1, label="Shape guidance")
                    shape_steps = gr.Slider(1, 50, value=12, step=1, label="Shape steps")
                with gr.Row():
                    tex_guidance = gr.Slider(0.1, 10.0, value=1.0, step=0.1, label="Tex guidance")
                    tex_steps = gr.Slider(1, 50, value=12, step=1, label="Tex steps")

            with gr.Accordion("Post-processing", open=False):
                decimation_target = gr.Slider(100_000, 2_000_000, value=1_000_000, step=10_000, label="Decimation target")
                texture_size = gr.Slider(1024, 4096, value=2048, step=1024, label="Texture size")

            generate_btn = gr.Button("Generate", variant="primary")

        with gr.Column(scale=2):
            glb_output = gr.Model3D(label="Generated 3D model", height=700, clear_color=(0.25, 0.25, 0.25, 1.0))
            download_btn = gr.DownloadButton(label="Download GLB")
            info_text = gr.Textbox(label="Info", interactive=False, lines=2)

    demo.load(start_session)
    demo.unload(end_session)

    image_prompt.upload(
        preprocess_image,
        inputs=[image_prompt],
        outputs=[image_prompt],
    )

    generate_btn.click(
        get_seed,
        inputs=[randomize_seed, seed],
        outputs=[seed],
    ).then(
        image_to_3d,
        inputs=[
            image_prompt, seed, pipeline_type,
            fov_mode, fov_degrees, distance_override, mesh_scale,
            image_resolution, extend_pixel,
            ss_steps, ss_guidance,
            shape_steps, shape_guidance,
            tex_steps, tex_guidance,
            decimation_target, texture_size,
        ],
        outputs=[glb_output, download_btn, info_text],
    )


if __name__ == "__main__":
    os.makedirs(TMP_DIR, exist_ok=True)
    from mlx_backend.pipeline_pixal3d import create_mlx_pixal3d_pipeline

    print("[App] Loading Pixal3D-MLX pipeline (this takes a few seconds)...")
    pipeline = _mlx_executor.submit(
        create_mlx_pixal3d_pipeline,
        weights_path=os.environ.get("PIXAL3D_WEIGHTS", "TencentARC/Pixal3D"),
    ).result()
    print("[App] Pipeline ready. Launching Gradio on http://127.0.0.1:7860")

    demo.launch()
