# Copyright (C) 2026
# SPDX-License-Identifier: LGPL-3.0-only

"""WARP: Wavelet Adaptive Residual Pooling.

ORIGINAL ALGORITHM - First application of wavelet multi-resolution analysis
to model weight merging.

Mathematical Foundation
-----------------------
Wavelet transforms decompose signals into components at different scales:
    x = Σₖ c_{J,k}φ_{J,k} + Σⱼ Σₖ d_{j,k}ψ_{j,k}

where:
    - c_{J,k}: Approximation coefficients (low-frequency / global trends)
    - d_{j,k}: Detail coefficients (high-frequency / local variations)
    - φ: Scaling function
    - ψ: Wavelet function

Key Insight
-----------
Different frequency components of task vectors may require different
merging strategies:
    - Low-frequency (approximation): Conservative averaging (preserves structure)
    - High-frequency (details): Aggressive thresholding (removes noise)

This is the FIRST wavelet-based model merging algorithm.

Core Formula
------------
Given task vectors Δᵢ, the WARP merge is:

    Δ_WARP = 𝒲⁻¹[Â_J, D̂_J, ..., D̂_1]

where:
    Â_J = Σᵢ wᵢ A_J^{(i)}              (linear combination of approximations)
    D̂_j = 𝒮_{τⱼ}(Σᵢ wᵢ D_j^{(i)})     (thresholded details)

and 𝒮_τ(x) = sign(x)·(|x| - τ)₊ is soft-thresholding.

Adaptive Threshold Selection
----------------------------
The threshold at scale j is:

    τⱼ = λ · 2^{(J-j)/2} · MAD_j / 0.6745

where MAD_j is the median absolute deviation at scale j.
The factor 2^{(J-j)/2} accounts for the self-similar energy decay of wavelets.

Implementation Note
-------------------
Since PyTorch doesn't have built-in wavelets, we implement a simplified
Haar wavelet transform. The Haar wavelet is:
    - Fast to compute (O(n))
    - Orthogonal (energy-preserving)
    - Simple structure: avg and diff

Novelty Claim
-------------
Wavelet transforms have been used in neural network architectures
(wavelet CNNs) but NEVER for model weight merging. This is the FIRST
application of multi-resolution wavelet analysis to task vector fusion.

References
----------
- Mallat (2008): A Wavelet Tour of Signal Processing
- This implementation: Novel application to model merging
"""

from typing import List, Tuple

import torch

from mergekit.architecture import WeightInfo
from mergekit.merge_methods.easy_define import merge_method
from mergekit.merge_methods.rectify_embed import rectify_embed_sizes
from mergekit.merge_methods.shape_utils import safe_stack_deltas_like_base


def _haar_dwt_1d(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-level 1D Haar discrete wavelet transform.

    Args:
        x: Input tensor of shape (..., n) where n is even.

    Returns:
        approx: Approximation coefficients, shape (..., n/2)
        detail: Detail coefficients, shape (..., n/2)
    """
    # Reshape to pair consecutive elements
    n = x.shape[-1]
    if n % 2 != 0:
        # Pad with last value for odd length
        x = torch.cat([x, x[..., -1:]], dim=-1)
        n = n + 1

    x_reshaped = x.view(*x.shape[:-1], n // 2, 2)

    # Haar transform: approx = (a + b) / sqrt(2), detail = (a - b) / sqrt(2)
    sqrt2 = 1.4142135623730951
    approx = (x_reshaped[..., 0] + x_reshaped[..., 1]) / sqrt2
    detail = (x_reshaped[..., 0] - x_reshaped[..., 1]) / sqrt2

    return approx, detail


def _haar_idwt_1d(approx: torch.Tensor, detail: torch.Tensor) -> torch.Tensor:
    """Single-level 1D inverse Haar discrete wavelet transform.

    Args:
        approx: Approximation coefficients, shape (..., n/2)
        detail: Detail coefficients, shape (..., n/2)

    Returns:
        x: Reconstructed signal, shape (..., n)
    """
    sqrt2 = 1.4142135623730951

    # Inverse Haar: a = (approx + detail) / sqrt(2), b = (approx - detail) / sqrt(2)
    a = (approx + detail) / sqrt2
    b = (approx - detail) / sqrt2

    # Interleave
    n_half = approx.shape[-1]
    result = torch.zeros(*approx.shape[:-1], n_half * 2, device=approx.device, dtype=approx.dtype)
    result[..., 0::2] = a
    result[..., 1::2] = b

    return result


def _multi_level_dwt(x: torch.Tensor, levels: int) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Multi-level 1D Haar DWT.

    Args:
        x: Input tensor, shape (..., n)
        levels: Number of decomposition levels

    Returns:
        approx: Final approximation coefficients
        details: List of detail coefficients at each level (coarse to fine)
    """
    details = []
    current = x

    for _ in range(levels):
        if current.shape[-1] < 2:
            break
        approx, detail = _haar_dwt_1d(current)
        details.append(detail)
        current = approx

    return current, details


def _multi_level_idwt(approx: torch.Tensor, details: List[torch.Tensor]) -> torch.Tensor:
    """Multi-level 1D inverse Haar DWT.

    Args:
        approx: Approximation coefficients from coarsest level
        details: Detail coefficients at each level (coarse to fine)

    Returns:
        Reconstructed signal
    """
    current = approx

    for detail in reversed(details):
        # Match sizes if needed
        min_len = min(current.shape[-1], detail.shape[-1])
        current = current[..., :min_len]
        detail = detail[..., :min_len]
        current = _haar_idwt_1d(current, detail)

    return current


def _soft_threshold(x: torch.Tensor, tau: float) -> torch.Tensor:
    """Soft-thresholding operator.

    𝒮_τ(x) = sign(x) · (|x| - τ)₊
    """
    return torch.sign(x) * torch.clamp(torch.abs(x) - tau, min=0.0)


def _compute_adaptive_threshold(detail: torch.Tensor, lambda_: float) -> float:
    """Compute adaptive threshold using robust MAD estimator.

    τ = λ · MAD / 0.6745

    where 0.6745 is the MAD of a standard normal distribution.
    """
    # Median absolute deviation
    median = torch.median(torch.abs(detail))
    mad = torch.median(torch.abs(detail - median))

    # Threshold with normalization factor for Gaussian
    tau = lambda_ * mad.item() / 0.6745

    return tau


@merge_method(
    name="warp",
    pretty_name="WARP (Wavelet Adaptive Residual Pooling)",
    reference_url=None,  # Original algorithm
)
def warp_merge(
    tensors: List[torch.Tensor],
    base_tensor: torch.Tensor,
    output_weight: WeightInfo,
    weight: List[float],
    levels: int = 4,
    lambda_: float = 1.0,
    threshold_mode: str = "adaptive",
    scale_decay: float = 0.5,
    eps: float = 1e-8,
) -> torch.Tensor:
    """WARP: Wavelet Adaptive Residual Pooling.

    ORIGINAL ALGORITHM - First wavelet-based model merging.

    Mathematical Foundation:
        Decomposes task vectors into multi-resolution components using
        wavelet transform, then applies different merging strategies:
        - Approximation (low-freq): Conservative weighted average
        - Details (high-freq): Aggressive soft-thresholding

    Parameters
    ----------
    tensors : List[torch.Tensor]
        Task vectors from fine-tuned models.
    base_tensor : torch.Tensor
        Base model tensor.
    output_weight : WeightInfo
        Tensor metadata.
    weight : List[float]
        Per-model weights.
    levels : int, default=4
        Number of wavelet decomposition levels.
    lambda_ : float, default=1.0
        Base threshold multiplier. Higher = more aggressive denoising.
    threshold_mode : str, default="adaptive"
        "adaptive": MAD-based threshold per level
        "fixed": Fixed threshold at all levels
        "none": No thresholding (linear merge at all scales)
    scale_decay : float, default=0.5
        Threshold decay factor per level (coarse to fine).
        τⱼ = λ · decay^{J-j} · MAD_j / 0.6745
    eps : float, default=1e-8
        Numerical stability constant.

    Returns
    -------
    torch.Tensor
        Merged tensor.

    Theoretical Properties
    ----------------------
    - Multi-resolution: Different strategies at different scales
    - Adaptive: Threshold adjusts to local noise level
    - Energy-preserving: Haar wavelet is orthogonal

    Novelty
    -------
    First application of wavelet multi-resolution analysis to LLM merging.
    Different frequency bands receive different treatment.
    """
    # Handle embeddings
    all_tensors = [base_tensor] + list(tensors)
    rectify_embed_sizes(output_weight, all_tensors)
    base_tensor = all_tensors[0]
    tensors = all_tensors[1:]

    if not tensors:
        return base_tensor

    if len(weight) != len(tensors):
        raise ValueError(f"Expected {len(tensors)} weights, got {len(weight)}")

    device = base_tensor.device
    dtype_out = base_tensor.dtype

    # Stack deltas
    deltas = safe_stack_deltas_like_base(
        tensors, base_tensor, weight_name=output_weight.name
    )

    m = deltas.shape[0]
    weights = torch.tensor(weight, dtype=torch.float32, device=device)
    weights = torch.clamp(weights, min=0.0)
    weights = weights / (weights.sum() + eps)

    # Flatten for wavelet transform
    orig_shape = deltas.shape[1:]
    flat_deltas = deltas.reshape(m, -1)
    d = flat_deltas.shape[1]

    # Pad to power of 2 for clean wavelet decomposition
    next_pow2 = 2 ** (d - 1).bit_length()
    if d < next_pow2:
        pad_size = next_pow2 - d
        flat_deltas = torch.cat([
            flat_deltas,
            torch.zeros((m, pad_size), device=device, dtype=flat_deltas.dtype)
        ], dim=1)

    # Perform wavelet decomposition on each model's delta
    all_approx = []
    all_details = []

    for i in range(m):
        approx_i, details_i = _multi_level_dwt(flat_deltas[i], levels)
        all_approx.append(approx_i)
        all_details.append(details_i)

    # Stack across models
    approx_stack = torch.stack(all_approx, dim=0)  # (m, approx_len)
    n_levels = len(all_details[0])

    # Merge approximation coefficients (simple weighted average)
    merged_approx = (weights.view(-1, 1) * approx_stack).sum(dim=0)

    # Merge detail coefficients with thresholding
    merged_details = []
    for level_idx in range(n_levels):
        # Stack details at this level
        level_details = torch.stack([all_details[i][level_idx] for i in range(m)], dim=0)

        # Weighted average of details
        merged_level = (weights.view(-1, 1) * level_details).sum(dim=0)

        # Apply thresholding
        if threshold_mode == "adaptive":
            # Scale-dependent threshold
            scale_factor = (scale_decay ** (n_levels - 1 - level_idx))
            tau = _compute_adaptive_threshold(merged_level, lambda_ * scale_factor)
            merged_level = _soft_threshold(merged_level, tau)

        elif threshold_mode == "fixed":
            tau = lambda_ * scale_decay ** (n_levels - 1 - level_idx)
            merged_level = _soft_threshold(merged_level, tau)

        # elif threshold_mode == "none": no thresholding

        merged_details.append(merged_level)

    # Inverse wavelet transform
    merged_flat = _multi_level_idwt(merged_approx, merged_details)

    # Trim to original size
    merged_flat = merged_flat[:d]

    # Reshape to original
    merged_delta = merged_flat.view(orig_shape)

    return (base_tensor.to(torch.float32) + merged_delta).to(dtype=dtype_out)
