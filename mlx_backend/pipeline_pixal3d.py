"""
MLX loader for Pixal3DImageTo3DPipeline.

Mirrors `create_mlx_pipeline` (Trellis2 path) but targets the Pixal3D-Proj
pipeline:
- 7 flow/decoder models loaded via MLX adapters
- 4 DinoV3Proj-MLX instances wired to the 4 stage-specific cond slots
  (ss, shape_512, shape_1024, tex_1024). Stage configs match upstream
  `inference.py:IMAGE_COND_CONFIGS`.

Camera params (`camera_angle_x`, `distance`, `mesh_scale`) flow through
the upstream `Pixal3DImageTo3DPipeline.run(camera_params=...)` contract;
this loader does not add new orchestration logic of its own.

Usage:
    from mlx_backend.pipeline_pixal3d import create_mlx_pixal3d_pipeline
    pipeline = create_mlx_pixal3d_pipeline(weights_path="TencentARC/Pixal3D")
    mesh = pipeline.run(
        image,
        camera_params={"camera_angle_x": 0.857, "distance": 2.0, "mesh_scale": 1.0},
        pipeline_type="1024_cascade",
    )[0]
"""
import json
import os
import time

import mlx.core as mx

from .adapters import (
    MlxDinoV3ProjAdapter,
    MlxFlexiDualGridAdapter,
    MlxFlowModelAdapter,
    MlxStructureDecoderAdapter,
    MlxTexVaeDecoderAdapter,
)
from .dinov3_proj import load_dinov3_proj_from_hf
from .pipeline import (
    _LOADER_MAP,
    _resolve_model_path,
    _get_loader,
    _load_mlx_flow_model,
)

# Per upstream inference.py:IMAGE_COND_CONFIGS
IMAGE_COND_CONFIGS = {
    "ss": {
        "model_name": "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "image_size": 512,
        "grid_resolution": 16,
        "use_naf_upsample": False,
    },
    "shape_512": {
        "model_name": "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "image_size": 512,
        "grid_resolution": 32,
        "use_naf_upsample": True,
        "naf_target_size": 512,
    },
    "shape_1024": {
        "model_name": "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "image_size": 1024,
        "grid_resolution": 64,
        "use_naf_upsample": True,
        "naf_target_size": 512,
    },
    "tex_1024": {
        "model_name": "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "image_size": 1024,
        "grid_resolution": 64,
        "use_naf_upsample": True,
        "naf_target_size": 1024,
    },
}


def create_mlx_pixal3d_pipeline(weights_path: str = "TencentARC/Pixal3D"):
    """Build a Pixal3DImageTo3DPipeline backed by MLX flow models and decoders,
    plus 4 MLX DinoV3Proj instances per upstream stage configs."""
    import torch
    from pixal3d.pipelines import Pixal3DImageTo3DPipeline
    from pixal3d.pipelines import samplers
    from pixal3d.pipelines import rembg

    print(f"[MLX-Pixal3D] Loading pipeline config from {weights_path}...")
    # Local weights path or HF repo id — _resolve_model_path tries local first.
    config_file = os.path.join(weights_path, "pipeline.json")
    if not os.path.exists(config_file):
        # Fall back to HF Hub
        from huggingface_hub import hf_hub_download
        config_file = hf_hub_download(weights_path, "pipeline.json")

    with open(config_file) as f:
        args = json.load(f)['args']

    # ----- 7 MLX models -----
    models = {}
    for name, rel_path in args['models'].items():
        path = _resolve_model_path(weights_path, rel_path) if os.path.exists(os.path.dirname(weights_path)) else None
        if path is None or not os.path.exists(f"{path}.json"):
            from huggingface_hub import hf_hub_download
            json_path = hf_hub_download(weights_path, f"{rel_path}.json")
            hf_hub_download(weights_path, f"{rel_path}.safetensors")
            path = json_path.rsplit('.json', 1)[0]
        with open(f"{path}.json") as f:
            model_config = json.load(f)

        t0 = time.time()
        loader = _get_loader(name, model_config)
        models[name] = loader(path, model_config)
        print(f"  [MLX] Loaded '{name}' in {time.time()-t0:.1f}s")

    # ----- Pipeline shell -----
    pipeline = Pixal3DImageTo3DPipeline(models)
    pipeline._pretrained_args = args

    # ----- Samplers (upstream PT classes) -----
    for kind in ('sparse_structure_sampler', 'shape_slat_sampler', 'tex_slat_sampler'):
        sampler_cls = getattr(samplers, args[kind]['name'])
        setattr(pipeline, kind, sampler_cls(**args[kind]['args']))
        setattr(pipeline, f'{kind}_params', args[kind]['params'])

    pipeline.shape_slat_normalization = args['shape_slat_normalization']
    pipeline.tex_slat_normalization = args['tex_slat_normalization']

    # ----- BiRefNet (PT, lightweight) -----
    pipeline.rembg_model = getattr(rembg, args['rembg_model']['name'])(**args['rembg_model']['args'])

    pipeline.low_vram = True
    pipeline._device = torch.device('cpu')
    pipeline.default_pipeline_type = args.get('default_pipeline_type', '1024_cascade')

    # ----- 4 MLX DinoV3Proj cond models -----
    for stage, cfg in IMAGE_COND_CONFIGS.items():
        t0 = time.time()
        mlx_ext = load_dinov3_proj_from_hf(
            model_name=cfg['model_name'],
            image_size=cfg['image_size'],
            grid_resolution=cfg['grid_resolution'],
            use_naf_upsample=cfg.get('use_naf_upsample', False),
            naf_target_size=cfg.get('naf_target_size'),
            naf_device='mps',
        )
        setattr(pipeline, f'image_cond_model_{stage}', MlxDinoV3ProjAdapter(mlx_ext))
        print(f"  [MLX] cond '{stage}' (img={cfg['image_size']}, R={cfg['grid_resolution']}, "
              f"naf={'on' if cfg.get('use_naf_upsample') else 'off'}) "
              f"in {time.time()-t0:.1f}s")

    print("[MLX-Pixal3D] Pipeline ready.")
    return pipeline
