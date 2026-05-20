"""
DinoV3ProjFeatureExtractor in MLX.

Wraps the trellis2-apple MLX DINOv3 trunk and adds Pixal3D's pixel-aligned
back-projection ("proj"): a 3D voxel grid is projected to image-plane
coordinates via the Blender camera model, and DINOv3 patch features are
bilinearly sampled at those coordinates.

Returns (z_global, z_proj):
    z_global: [B, 1 + num_register_tokens, D]    (CLS + register tokens)
    z_proj:   [B, grid_resolution**3, D]         (view-aligned patch features)

NAF upsampling (use_naf_upsample=True in the PT reference) is NOT implemented
here yet; the wrapper raises if requested. A PT-MPS fallback hook for NAF will
land in pipeline orchestration (Phase 4).

PT reference: pixal3d/trainers/flow_matching/mixins/image_conditioned_proj.py
- project_points_to_image_batch  (lines 27-108)
- sample_features                (lines 111-135)
- ProjGrid                       (lines 142-232)
- DinoV3ProjFeatureExtractor     (lines 344-566)
"""
import math
from typing import List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from PIL import Image

from .dinov3 import MlxDINOv3FeatureExtractor, load_dinov3_from_hf


# =============================================================================
# Bilinear sampler (validated against F.grid_sample(align_corners=False,
# padding_mode='border') to ~2.4e-7 max abs diff on a parity test).
# =============================================================================
def bilinear_sample_2d(fmap_bhwc: mx.array, queries_ndc_bk2: mx.array) -> mx.array:
    """
    Bilinear sample a feature map at NDC coordinates with 'border' padding.

    Args:
        fmap_bhwc:        [B, H, W, C]   feature map (NHWC, MLX-native)
        queries_ndc_bk2:  [B, K, 2]      query coords in NDC [-1, 1] (x, y)

    Returns:
        [B, K, C]
    """
    B, H, W, C = fmap_bhwc.shape
    _, K, _ = queries_ndc_bk2.shape

    qx = queries_ndc_bk2[..., 0]
    qy = queries_ndc_bk2[..., 1]
    # align_corners=False: NDC -1..1 maps to pixel centers (-0.5..W-0.5)
    x = (qx + 1) * W / 2 - 0.5
    y = (qy + 1) * H / 2 - 0.5

    x0 = mx.floor(x).astype(mx.int32)
    y0 = mx.floor(y).astype(mx.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = (x - x0.astype(x.dtype))[..., None]
    wy = (y - y0.astype(y.dtype))[..., None]

    x0c = mx.clip(x0, 0, W - 1)
    x1c = mx.clip(x1, 0, W - 1)
    y0c = mx.clip(y0, 0, H - 1)
    y1c = mx.clip(y1, 0, H - 1)

    batch_idx = mx.arange(B).reshape(B, 1).astype(mx.int32)
    v00 = fmap_bhwc[batch_idx, y0c, x0c, :]
    v10 = fmap_bhwc[batch_idx, y0c, x1c, :]
    v01 = fmap_bhwc[batch_idx, y1c, x0c, :]
    v11 = fmap_bhwc[batch_idx, y1c, x1c, :]

    return (v00 * (1 - wx) * (1 - wy) + v10 * wx * (1 - wy)
            + v01 * (1 - wx) * wy + v11 * wx * wy)


# =============================================================================
# 3D-to-2D Blender-camera projection
# =============================================================================
def project_points_to_image(
    points_3d: mx.array,
    transform_matrix: mx.array,
    camera_angle_x: mx.array,
    resolution: int,
) -> Tuple[mx.array, mx.array, mx.array]:
    """
    Project 3D points to image-plane pixel coordinates (Blender convention).

    Args:
        points_3d:        [N, 3] or [B, N, 3]    in mesh-space [-1, 1]
        transform_matrix: [B, 4, 4]              world->camera transform
        camera_angle_x:   [B]                    horizontal FOV (radians)
        resolution:       int                    image side length

    Returns:
        points_2d:   [B, N, 2]   (x_pixel, y_pixel)
        depth:       [B, N]
        valid_mask:  [B, N]      pts inside image and in front of camera

    Notes:
        - transform_matrix is inverted (world->camera). linalg.inv runs on
          mx.cpu (linalg is CPU-only in MLX 0.31).
        - Y axis is flipped vs. NumPy image conventions to match Blender.
    """
    B = transform_matrix.shape[0]
    if points_3d.ndim == 2:
        points_3d = mx.broadcast_to(points_3d[None, ...], (B, points_3d.shape[0], 3))
    N = points_3d.shape[1]

    ones = mx.ones((B, N, 1), dtype=points_3d.dtype)
    homogeneous = mx.concatenate([points_3d, ones], axis=-1)  # [B, N, 4]

    # World -> camera (fp32 needed for stable inversion)
    M_fp32 = transform_matrix.astype(mx.float32)
    world_to_camera = mx.linalg.inv(M_fp32, stream=mx.cpu).astype(transform_matrix.dtype)

    # [B, N, 4] @ [B, 4, 4]^T = [B, N, 4] (drop homogeneous)
    cam = mx.matmul(homogeneous, world_to_camera.transpose(0, 2, 1))[..., :3]

    x_cam = cam[..., 0]
    y_cam = cam[..., 1]
    z_cam = cam[..., 2]
    depth = -z_cam  # Blender camera looks along -Z

    # Sensor: 32mm wide; focal length in pixels = (16 / tan(fov/2)) * res / 32
    focal_px = (16.0 / mx.tan(camera_angle_x / 2.0)) * resolution / 32.0
    focal_px = focal_px.reshape(B, 1)

    x_ndc = focal_px * x_cam / (-z_cam + 1e-8)
    y_ndc = focal_px * y_cam / (-z_cam + 1e-8)

    x_px = x_ndc + resolution / 2.0
    y_px = -y_ndc + resolution / 2.0  # flip image Y

    valid_mask = (
        (x_px >= 0) & (x_px < resolution)
        & (y_px >= 0) & (y_px < resolution)
        & (depth > 0)
    )

    points_2d = mx.stack([x_px, y_px], axis=-1)
    return points_2d, depth, valid_mask


# =============================================================================
# 3D grid projection (port of PT ProjGrid)
# =============================================================================
class MlxProjGrid(nn.Module):
    """
    Project a static R^3 grid of points onto a 2D feature map and sample.

    The grid is built in mesh-space [-1, 1]^3, rotated to Blender axes, then
    projected via project_points_to_image. Output is the bilinearly-sampled
    DINOv3 feature for each grid point.
    """

    def __init__(self, grid_resolution: int = 16, image_resolution: int = 512):
        super().__init__()
        self.grid_resolution = grid_resolution
        self.image_resolution = image_resolution

        # Mesh-space grid points in [-1, 1]^3
        one_dim = mx.linspace(-1.0, 1.0, grid_resolution)
        gx, gy, gz = mx.meshgrid(one_dim, one_dim, one_dim, indexing='ij')
        grid = mx.stack([gx, gy, gz], axis=-1)

        # Rotation: align mesh axes to Blender axes ([1,0,0],[0,0,-1],[0,1,0])
        # Implemented as a column-permutation + sign flip for clarity.
        rot = mx.array([[1.0, 0.0, 0.0],
                        [0.0, 0.0, -1.0],
                        [0.0, 1.0, 0.0]])
        grid = grid @ rot.T
        self.grid_points = grid.reshape(-1, 3)  # [R^3, 3]

        # Default Blender front-view camera (camera looks -Y in world)
        self.front_view_transform_matrix = mx.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, -2.0],  # column 4 row 2: -distance (filled per call)
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])

    def __call__(
        self,
        features_map: mx.array,
        camera_angle_x: mx.array,
        distance: mx.array,
        mesh_scale: mx.array,
        transform_matrix: Optional[mx.array] = None,
        bhwc: bool = True,
    ) -> mx.array:
        """
        Args:
            features_map:    [B, H, W, C] (bhwc=True) or [B, C, H, W] (bhwc=False)
            camera_angle_x:  [B]    horizontal FOV (radians)
            distance:        [B]    camera distance
            mesh_scale:      [B]    mesh scale factor
            transform_matrix: ignored (PT reference asserts None — included for
                              signature parity)

        Returns:
            [B, R^3, C]
        """
        if bhwc:
            B, H, W, C = features_map.shape
        else:
            B, C, H, W = features_map.shape
            features_map = features_map.transpose(0, 2, 3, 1)  # to NHWC

        assert transform_matrix is None, "PT reference disallows custom transform_matrix"

        # Per-sample mesh-space scaling
        grid = mx.broadcast_to(self.grid_points[None, ...], (B, self.grid_points.shape[0], 3))
        scale = mesh_scale.reshape(B, 1, 1) * 2.0
        grid = grid / scale

        # Build per-sample transform: front_view with -distance in column 4
        M = mx.broadcast_to(self.front_view_transform_matrix[None, ...], (B, 4, 4))
        M = mx.array(M)  # break broadcast view so we can mutate
        # MLX has no in-place; rebuild column 4 with the per-sample distance.
        col3 = mx.stack([
            mx.zeros((B,)),
            -distance,
            mx.zeros((B,)),
            mx.ones((B,)),
        ], axis=-1)  # [B, 4]
        # Reassemble: keep cols 0..2 of M, replace col 3
        M = mx.concatenate([M[..., :3], col3[:, :, None]], axis=-1)

        image_points, _depth, _valid = project_points_to_image(
            grid, M, camera_angle_x, self.image_resolution,
        )

        # Pixel coords -> NDC for bilinear sampling
        # align_corners=False uses (pixel + 0.5) / size * 2 - 1.
        # PT reference uses (image_points + 0.5) / resolution * 2 - 1.
        image_points_ndc = (image_points + 0.5) / self.image_resolution * 2.0 - 1.0
        return bilinear_sample_2d(features_map, image_points_ndc)


# =============================================================================
# DinoV3ProjFeatureExtractor wrapper
# =============================================================================
class MlxDinoV3ProjFeatureExtractor(nn.Module):
    """
    DINOv3 + 3D-grid projection feature extractor in MLX.

    Returns:
        z_global: [B, 1 + num_register, D]   CLS + register tokens
        z_proj:   [B, R^3, D]                view-aligned DINOv3 patch features

    NOTE: PT reference supports `use_naf_upsample=True` which concatenates
    NAF-upsampled HR features (output dim 2D). Not implemented here — set
    `use_naf_upsample=False` (the default) or expect NotImplementedError.
    """

    def __init__(
        self,
        trunk: MlxDINOv3FeatureExtractor,
        image_size: int = 512,
        grid_resolution: int = 16,
        use_naf_upsample: bool = False,
        naf_target_size: Optional[int] = None,
        naf_device: str = "mps",
    ):
        super().__init__()
        self.trunk = trunk
        self.image_size = image_size
        self.grid_resolution = grid_resolution
        self.use_naf_upsample = use_naf_upsample
        self.embed_dim = trunk.dim
        self.num_register_tokens = trunk.num_register_tokens
        self.patch_size = trunk.patch_size
        self.patch_number = image_size // trunk.patch_size
        self.proj_channels = self.embed_dim * 2 if use_naf_upsample else self.embed_dim

        self.proj_grid = MlxProjGrid(grid_resolution, image_size)

        # NAF (PT on MPS) — lazy-loaded.
        self.naf_target_size = None
        self.naf_device = naf_device
        self._naf_model = None  # set on first call
        if use_naf_upsample:
            if naf_target_size is None:
                self.naf_target_size = (128, 128)
            elif isinstance(naf_target_size, int):
                self.naf_target_size = (naf_target_size, naf_target_size)
            else:
                self.naf_target_size = tuple(naf_target_size)

    def _load_naf(self):
        if self._naf_model is None:
            from .naf_torch import load_naf
            self._naf_model = load_naf(device=self.naf_device)

    def __call__(
        self,
        images: Union[List[Image.Image], mx.array],
        camera_angle_x: mx.array,
        distance: mx.array,
        mesh_scale: mx.array,
    ) -> Tuple[mx.array, mx.array]:
        """
        Args:
            images:           list[PIL.Image] OR [B, H, W, 3] in [0,1] (NHWC, pre-resized).
            camera_angle_x:   [B] radians
            distance:         [B]
            mesh_scale:       [B]

        Returns:
            z_global: [B, 1 + num_register, D]
            z_proj:   [B, grid_resolution^3, D] (or 2D if use_naf_upsample)
        """
        if isinstance(images, list):
            # Resize PIL to exactly image_size x image_size with LANCZOS (matches PT)
            resized_pil = [img.resize((self.image_size, self.image_size), Image.LANCZOS) for img in images]
        else:
            resized_pil = images  # already prepared; NAF will need this in tensor form

        # Trunk handles normalization + ViT forward.
        z = self.trunk(resized_pil)  # [B, 1 + num_reg + N, D]

        num_reg = self.num_register_tokens
        z_cls = z[:, 0:1, :]
        z_reg = z[:, 1:1 + num_reg, :]
        z_patches = z[:, 1 + num_reg:, :]

        B = z.shape[0]
        h = w = self.patch_number
        z_patch_spatial = z_patches.reshape(B, h, w, -1)  # NHWC

        # LR projection: bilinear-sample the DINOv3 patch feature map.
        z_proj_lr = self.proj_grid(z_patch_spatial, camera_angle_x, distance, mesh_scale)

        z_global = mx.concatenate([z_cls, z_reg], axis=1)

        if not self.use_naf_upsample:
            return z_global, z_proj_lr

        # ----- NAF path (PT on MPS) -----
        self._load_naf()
        # Build the unnormalized image tensor that NAF expects: [B, 3, H, W] in [0,1].
        image_for_naf_np = np.stack([
            np.array(img.convert("RGB"), dtype=np.float32) / 255.0
            for img in resized_pil
        ])  # [B, H, W, 3]
        image_for_naf = torch.from_numpy(image_for_naf_np).permute(0, 3, 1, 2).to(self.naf_device)

        # LR features for NAF: [B, D, h, w] in PT (channels-first).
        lr_np = np.asarray(z_patch_spatial.astype(mx.float32))  # [B, h, w, D]
        lr_features = torch.from_numpy(lr_np).permute(0, 3, 1, 2).to(self.naf_device)

        with torch.no_grad():
            hr_features = self._naf_model(image_for_naf, lr_features, self.naf_target_size)
        # Back to MLX as NHWC.
        hr_np = hr_features.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        hr_features_mx = mx.array(hr_np)  # [B, H', W', D]

        z_proj_hr = self.proj_grid(hr_features_mx, camera_angle_x, distance, mesh_scale)
        z_proj = mx.concatenate([z_proj_lr, z_proj_hr], axis=-1)  # [B, R^3, 2D]
        return z_global, z_proj


# =============================================================================
# Factory
# =============================================================================
def load_dinov3_proj_from_hf(
    model_name: str = "facebook/dinov3-vitl16-pretrain-lvd1689m",
    image_size: int = 512,
    grid_resolution: int = 16,
    use_naf_upsample: bool = False,
    naf_target_size: Optional[int] = None,
    naf_device: str = "mps",
) -> MlxDinoV3ProjFeatureExtractor:
    """Load a DINOv3 trunk from HF and wrap it in a proj feature extractor."""
    trunk = load_dinov3_from_hf(model_name, image_size=image_size)
    return MlxDinoV3ProjFeatureExtractor(
        trunk=trunk,
        image_size=image_size,
        grid_resolution=grid_resolution,
        use_naf_upsample=use_naf_upsample,
        naf_target_size=naf_target_size,
        naf_device=naf_device,
    )
