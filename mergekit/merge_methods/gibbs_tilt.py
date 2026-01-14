# Copyright (C) 2026
# SPDX-License-Identifier: LGPL-3.0-only

"""GIBBS-TILT merge method.

GIBBS-TILT = Gibbs-tilted residual reweighting (blockwise)

This method computes a baseline weighted delta, then performs a *Gibbs /
softmin* reweighting of models based on how well each model agrees with the
baseline *within each block*.

High-level steps (per weight tensor):
  1) build deltas x_i = θ_i - θ_base
  2) partition into blocks of size B
  3) baseline per-block delta μ_b = Σ_i w_i x_{i,b}
  4) residual energy r_{i,b} = ||x_{i,b} - μ_b||^2 / (||μ_b||^2 + ε)
  5) Gibbs weights a_{i,b} ∝ (w_i + ε) * exp(-κ r_{i,b})
  6) merged block: x_b = Σ_i a_{i,b} x_{i,b}
  7) reshape and add back to base tensor

κ controls selection sharpness:
  - κ = 0 yields the baseline weighted mean
  - large κ approaches a per-block winner-take-all among models closest to μ_b
"""

from typing import List

import torch
import torch.nn.functional as F

from mergekit.architecture import WeightInfo
from mergekit.merge_methods.easy_define import merge_method
from mergekit.merge_methods.rectify_embed import rectify_embed_sizes
from mergekit.merge_methods.shape_utils import safe_stack_deltas_like_base


@merge_method(
    name="gibbs_tilt",
    pretty_name="GIBBS-TILT (Blockwise Gibbs Residual Reweight)",
)
def gibbs_tilt_merge(
    tensors: List[torch.Tensor],
    base_tensor: torch.Tensor,
    output_weight: WeightInfo,
    weight: List[float],
    block_size: int = 1024,
    kappa: float = 2.0,
    normalize_weights: bool = True,
    clamp_nonneg: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """GIBBS-TILT merge.

    Requirements:
      - `base_model` must be specified (base_tensor is required).
      - `weight` must be provided per-model.
    """

    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    if kappa < 0:
        raise ValueError("kappa must be >= 0")

    all_tensors = [base_tensor] + list(tensors)
    rectify_embed_sizes(output_weight, all_tensors)
    base_tensor = all_tensors[0]
    tensors = all_tensors[1:]

    if not tensors:
        return base_tensor
    if len(weight) != len(tensors):
        raise ValueError(
            f"Expected per-model 'weight' list of length {len(tensors)}, got {len(weight)}"
        )

    device = base_tensor.device
    dtype_out = base_tensor.dtype

    # Stack deltas. If any input tensor has a shape mismatch, only the
    # overlapping region contributes.
    deltas = safe_stack_deltas_like_base(
        tensors,
        base_tensor,
        weight_name=output_weight.name,
    )
    m = deltas.shape[0]

    w = torch.tensor(weight, dtype=torch.float32, device=device)
    if clamp_nonneg:
        w = torch.clamp(w, min=0.0)
    if normalize_weights:
        w_sum = w.sum()
        if torch.isfinite(w_sum) and w_sum > eps:
            w = w / w_sum
        else:
            w = torch.full_like(w, 1.0 / float(m))

    # Flatten to (m, d)
    x = deltas.reshape(m, -1)
    d = x.shape[1]

    B = int(block_size)
    n_blocks = (d + B - 1) // B
    pad = n_blocks * B - d
    if pad:
        x = F.pad(x, (0, pad))
    x = x.view(m, n_blocks, B)

    # Baseline μ (n_blocks, B)
    w_view = w.view(m, 1, 1)
    mu = (w_view * x).sum(dim=0)

    # Residual energies (m, n_blocks)
    diff = x - mu.unsqueeze(0)
    r = (diff * diff).sum(dim=-1)
    mu_energy = (mu * mu).sum(dim=-1).clamp_min(eps)
    r_scaled = r / mu_energy.unsqueeze(0)

    # Gibbs logits: log(w_i + eps) - κ r_scaled
    prior = torch.log(w.clamp_min(eps)).view(m, 1)
    logits = prior - float(kappa) * r_scaled

    # Softmax over models -> (m, n_blocks)
    a = torch.softmax(logits, dim=0)

    # Merge
    merged = (a.unsqueeze(-1) * x).sum(dim=0)  # (n_blocks, B)
    merged = merged.reshape(-1)
    if pad:
        merged = merged[:d]
    merged = merged.view_as(base_tensor)

    return (base_tensor.to(torch.float32) + merged).to(dtype=dtype_out)
