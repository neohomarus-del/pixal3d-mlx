"""
NAF (Neighborhood Attention Filtering) upsampler — PT-MPS fallback.

NAF is `valeoai/NAF` from torch.hub. It is a frozen ~25M-param model used by
Pixal3D's shape/tex DiT stages to upsample DINOv3 patch features 2x-4x spatially
before back-projection (so the 2048-channel proj feature = DINOv3 ⊕ NAF-HR).

The upstream model imports `natten.na2d` and hardcodes `backend="cutlass-fna"`,
which requires CUDA-compiled libnatten. On Apple we monkey-patch `na2d` with
the pure-PyTorch neighborhood-attention from pawel-mazurkiewicz's Pixal3D-mac
fork (`generate_mps.py:load_runtime_deps`) — tiled, index-gather + masked SDPA,
fp32-noise match (~5e-7) against NATTEN's own flex-fna reference. Runs on MPS
without CPU bounces.

Usage:
    from mlx_backend.naf_torch import load_naf
    naf = load_naf(device="mps")        # patches natten + loads NAF on MPS
    hr = naf(image_bchw_01, lr_feats, (H_prime, W_prime))  # [B, D, H', W']

Credit: pawel-mazurkiewicz/Pixal3D-mac @ feat/apple-silicon-port commit 7b62a8e.
"""
from typing import Tuple

import torch
import torch.nn.functional as F


_NA2D_QUERY_CHUNK = 2048
_PATCHED = False


def _torch_na2d(query, key, value, kernel_size, dilation=1,
                scale=None, stride=1, backend=None, **kw):
    """Pure-PyTorch 2D neighborhood attention with tiled query processing.

    Drop-in for `natten.na2d` (and `natten.functional.na2d`). NAF calls it as:
        out = na2d(query, key, value, kernel_size=K, dilation=d, scale=s)
    with query/key shape [B, H, W, n_heads, D_qk] and value [B, H, W, n_heads, D_v].
    """
    if stride != 1:
        raise NotImplementedError(f"_torch_na2d: stride={stride} not supported")
    kh, kw_ = ((kernel_size, kernel_size)
               if isinstance(kernel_size, int) else kernel_size)
    dh, dw = ((dilation, dilation)
              if isinstance(dilation, int) else dilation)
    B, H, W, N, Dq = query.shape
    Dv = value.shape[-1]
    if scale is None:
        scale = Dq ** -0.5
    dev = query.device
    HW = H * W
    K = kh * kw_

    # Shifted-window: clamp center so all kh*kw_ neighbors stay in-bounds.
    half_h = (kh // 2) * dh
    half_w = (kw_ // 2) * dw
    ci = torch.arange(H, device=dev).clamp(min=half_h, max=H - 1 - half_h)
    cj = torch.arange(W, device=dev).clamp(min=half_w, max=W - 1 - half_w)
    off_h = dh * (torch.arange(kh, device=dev) - kh // 2)
    off_w = dw * (torch.arange(kw_, device=dev) - kw_ // 2)
    row_idx = ci[:, None] + off_h[None, :]                     # [H, kh]
    col_idx = cj[:, None] + off_w[None, :]                     # [W, kw]
    abs_idx_2d = (row_idx[:, None, :, None] * W
                  + col_idx[None, :, None, :]).reshape(HW, K)  # [HW, K]

    k_flat = key.permute(0, 3, 1, 2, 4).reshape(B * N, HW, Dq)
    v_flat = value.permute(0, 3, 1, 2, 4).reshape(B * N, HW, Dv)
    q_flat = query.permute(0, 3, 1, 2, 4).reshape(B * N, HW, Dq)

    out = torch.empty(B * N, HW, Dv, device=dev, dtype=query.dtype)
    chunk = _NA2D_QUERY_CHUNK
    for start in range(0, HW, chunk):
        end = min(start + chunk, HW)
        idx_chunk = abs_idx_2d[start:end].reshape(-1)  # ((end-start)*K,)
        k_n = k_flat.index_select(1, idx_chunk).reshape(B * N, end - start, K, Dq)
        v_n = v_flat.index_select(1, idx_chunk).reshape(B * N, end - start, K, Dv)
        q_c = q_flat[:, start:end, :]
        scores = torch.einsum('bsd,bskd->bsk', q_c, k_n) * scale
        weights = scores.softmax(dim=-1)
        out[:, start:end, :] = torch.einsum('bsk,bskd->bsd', weights, v_n)
        del k_n, v_n, scores, weights

    return out.reshape(B, N, H, W, Dv).permute(0, 2, 3, 1, 4).contiguous()


def patch_natten():
    """Monkey-patch natten.na2d (and natten.functional.na2d) with the
    pure-PyTorch fallback. Idempotent and safe to call before torch.hub loads
    NAF — NAF's hubconf imports na2d lazily inside its forward.
    """
    global _PATCHED
    if _PATCHED:
        return
    import natten
    natten.na2d = _torch_na2d
    try:
        import natten.functional as nf
        if hasattr(nf, 'na2d'):
            nf.na2d = _torch_na2d
    except ImportError:
        pass
    _PATCHED = True


def load_naf(device: str = "mps") -> torch.nn.Module:
    """Apply the natten patch and load NAF from valeoai's torch.hub registry.

    Returns the loaded model in eval mode on `device`.
    """
    patch_natten()
    model = torch.hub.load("valeoai/NAF", "naf", pretrained=True, device=device, trust_repo=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
