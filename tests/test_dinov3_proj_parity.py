"""
Numerical parity test for MlxDinoV3ProjFeatureExtractor (Phase 3 of the
MLX port plan).

Runs the PT reference (`pixal3d/trainers/.../image_conditioned_proj.py`)
on CPU and the MLX port (`mlx_backend/dinov3_proj.py`) on GPU. Asserts
max abs diff < 1e-3 on z_global and z_proj for a real input image.

Run from this directory with the trellis2-apple venv active:

    cd "/Volumes/OSCOO PSSD/ai-tools/pixal3d-mlx"
    PYTHONPATH=".:/Volumes/OSCOO PSSD/ai-tools/trellis2-apple" \
        "/Volumes/OSCOO PSSD/ai-tools/trellis2-apple/.venv/bin/python" \
        tests/test_dinov3_proj_parity.py
"""
import os
import sys
import time

import numpy as np
import mlx.core as mx
import torch
from PIL import Image


HERE = os.path.dirname(os.path.abspath(__file__))
PIXAL_DIR = os.path.dirname(HERE)
TRELLIS_DIR = "/Volumes/OSCOO PSSD/ai-tools/trellis2-apple"
INPUT_IMAGE = "/Volumes/OSCOO PSSD/ai-tools/Pixal3D-mac/assets/images/0_img.png"

# PIXAL_DIR must precede TRELLIS_DIR — both contain mlx_backend/, but only
# pixal3d-mlx has dinov3_proj.py. sys.path.insert at index 0 prepends, so
# do TRELLIS first then PIXAL.
sys.path.insert(0, TRELLIS_DIR)
sys.path.insert(0, PIXAL_DIR)

mx.set_default_device(mx.gpu)


# ----- PT reference -----------------------------------------------------------
from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import (
    DinoV3ProjFeatureExtractor,
)

# Patch the .cuda() call in DinoV3ProjFeatureExtractor.__call__ to .cpu()
# so we can run a CPU reference. The class hard-codes .cuda() for PIL input,
# but a CPU run is fine for parity.
import pixal3d.trainers.flow_matching.mixins.image_conditioned_proj as _ref_mod
_orig_torch_stack = torch.stack
def _stack_no_cuda(tensors, *args, **kwargs):
    out = _orig_torch_stack(tensors, *args, **kwargs)
    return out  # don't call .cuda() — the wrapper passes already on CPU.
# We can't monkey-patch the .cuda() chain easily; instead pass a pre-prepared
# tensor (skipping the PIL branch entirely).


# ----- MLX port ---------------------------------------------------------------
from mlx_backend.dinov3_proj import MlxDinoV3ProjFeatureExtractor
from mlx_backend.dinov3 import load_dinov3_from_hf


def prepare_image_for_pt(img: Image.Image, image_size: int) -> torch.Tensor:
    img = img.resize((image_size, image_size), Image.LANCZOS)
    arr = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).float()  # [3, H, W]
    return t.unsqueeze(0)  # [1, 3, H, W]


def main():
    print(f"Input:        {INPUT_IMAGE}")
    print(f"Device:       MLX={mx.default_device()}, PT={torch.device('cpu')}")

    image_size = 512
    grid_resolution = 16
    model_name = "facebook/dinov3-vitl16-pretrain-lvd1689m"

    # Camera params (fixed defaults from PT reference)
    camera_angle_x = 0.8575560450553894
    distance = 2.0
    mesh_scale = 1.0

    img = Image.open(INPUT_IMAGE)

    # -------------------------------------------------------------------------
    # PT reference (on CPU)
    # -------------------------------------------------------------------------
    print("\n[PT]  loading DinoV3ProjFeatureExtractor (CPU)...")
    t0 = time.time()
    ref = DinoV3ProjFeatureExtractor(
        model_name=model_name,
        image_size=image_size,
        grid_resolution=grid_resolution,
        use_naf_upsample=False,
    )
    ref.to("cpu")
    ref.eval()
    print(f"[PT]  loaded in {time.time()-t0:.1f}s")

    # Run with pre-prepared tensor (skips the hard-coded .cuda() branch)
    img_pt = prepare_image_for_pt(img, image_size)  # [1, 3, H, W], [0,1]
    cam_pt = torch.tensor([camera_angle_x])
    dist_pt = torch.tensor([distance])
    scale_pt = torch.tensor([mesh_scale])

    t0 = time.time()
    with torch.no_grad():
        z_global_pt, z_proj_pt = ref(img_pt, cam_pt, dist_pt, scale_pt)
    print(f"[PT]  forward in {time.time()-t0:.1f}s")
    print(f"[PT]  z_global: {tuple(z_global_pt.shape)} dtype={z_global_pt.dtype}")
    print(f"[PT]  z_proj:   {tuple(z_proj_pt.shape)} dtype={z_proj_pt.dtype}")

    # -------------------------------------------------------------------------
    # MLX port
    # -------------------------------------------------------------------------
    print("\n[MLX] loading DinoV3ProjFeatureExtractor (GPU)...")
    t0 = time.time()
    trunk = load_dinov3_from_hf(model_name, image_size=image_size)
    mlx_ext = MlxDinoV3ProjFeatureExtractor(
        trunk=trunk,
        image_size=image_size,
        grid_resolution=grid_resolution,
        use_naf_upsample=False,
    )
    print(f"[MLX] loaded in {time.time()-t0:.1f}s")

    cam_mx = mx.array([camera_angle_x])
    dist_mx = mx.array([distance])
    scale_mx = mx.array([mesh_scale])

    t0 = time.time()
    z_global_mx, z_proj_mx = mlx_ext([img], cam_mx, dist_mx, scale_mx)
    mx.eval(z_global_mx, z_proj_mx)
    print(f"[MLX] forward in {time.time()-t0:.1f}s")
    print(f"[MLX] z_global: {tuple(z_global_mx.shape)} dtype={z_global_mx.dtype}")
    print(f"[MLX] z_proj:   {tuple(z_proj_mx.shape)} dtype={z_proj_mx.dtype}")

    # -------------------------------------------------------------------------
    # Compare
    # -------------------------------------------------------------------------
    print("\n=== parity ===")
    g_pt = z_global_pt.detach().cpu().numpy()
    g_mx = np.asarray(z_global_mx)
    p_pt = z_proj_pt.detach().cpu().numpy()
    p_mx = np.asarray(z_proj_mx)

    if g_pt.shape != g_mx.shape:
        print(f"z_global shape MISMATCH: PT {g_pt.shape} vs MLX {g_mx.shape}")
        sys.exit(2)
    if p_pt.shape != p_mx.shape:
        print(f"z_proj shape MISMATCH: PT {p_pt.shape} vs MLX {p_mx.shape}")
        sys.exit(2)

    def stats(name, a, b):
        d = np.abs(a - b)
        rel = d / (np.abs(a) + 1e-6)
        print(f"  {name}:")
        print(f"    max abs diff:  {d.max():.4e}")
        print(f"    mean abs diff: {d.mean():.4e}")
        print(f"    99th pct:      {np.percentile(d, 99):.4e}")
        print(f"    max rel diff:  {rel.max():.4e}")
        return float(d.max())

    g_max = stats("z_global", g_pt, g_mx)
    p_max = stats("z_proj",   p_pt, p_mx)

    threshold = 1e-3
    print(f"\nthreshold: {threshold}")
    ok = (g_max < threshold) and (p_max < threshold)
    print("VERDICT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
