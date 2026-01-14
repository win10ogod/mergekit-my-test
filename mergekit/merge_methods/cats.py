# Copyright (C) 2026
# SPDX-License-Identifier: LGPL-3.0-only

"""CATS merge method.

CATS = Cyclic ArcTan Similarity

This method is a *coordinate-wise*, smooth, sign-aware, bounded-influence merge
defined via a circular objective after mapping real-valued deltas to angles.

For each scalar delta value x, define an angle transform

    θ = arctan(x / τ)   in (-π/2, π/2)

Given model deltas {x_i} and weights {w_i}, CATS chooses an angle θ* maximizing

    F(θ) = Σ_i w_i cos(θ - θ_i)

whose maximizer is the standard circular mean direction:

    θ* = atan2( Σ_i w_i sin θ_i , Σ_i w_i cos θ_i )

Then the merged delta is mapped back by

    x* = τ tan(θ*)

The arctan/tan mapping yields a bounded influence function w.r.t. extreme
outliers in x_i (because arctan saturates).
"""

from typing import List

import math

import torch

from mergekit.architecture import WeightInfo
from mergekit.merge_methods.easy_define import merge_method
from mergekit.merge_methods.rectify_embed import rectify_embed_sizes
from mergekit.merge_methods.shape_utils import safe_stack_deltas_like_base


@merge_method(
    name="cats",
    pretty_name="CATS (ArcTan Circular Mean)",
)
def cats_merge(
    tensors: List[torch.Tensor],
    base_tensor: torch.Tensor,
    output_weight: WeightInfo,
    weight: List[float],
    tau: float = 0.02,
    normalize_weights: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """CATS merge.

    Requirements:
      - `base_model` must be specified (base_tensor is required).
      - `weight` must be provided per-model.

    Args:
        tensors: non-base model tensors
        base_tensor: base model tensor
        output_weight: mergekit tensor metadata
        weight: per-model weights corresponding to `tensors`
        tau: scale parameter of the arctan/tan bijection (must be > 0)
        normalize_weights: if True, normalize weights by their sum (when possible)
        eps: numerical stability constant
    """

    if tau <= 0:
        raise ValueError("tau must be > 0")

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

    # Stack deltas in float32 for stability. If any input tensor has a shape
    # mismatch, we compute the delta on the overlapping sub-tensor and keep the
    # rest as zero.
    deltas = safe_stack_deltas_like_base(
        tensors,
        base_tensor,
        weight_name=output_weight.name,
    )

    w = torch.tensor(weight, dtype=torch.float32, device=device)
    if normalize_weights:
        w_sum = w.sum()
        if torch.isfinite(w_sum) and w_sum.abs() > eps:
            w = w / w_sum

    # Broadcast w to (m, 1, ..., 1)
    while w.dim() < deltas.dim():
        w = w.view(-1, *([1] * (deltas.dim() - 1)))

    theta = torch.atan(deltas / float(tau))
    C = (w * torch.cos(theta)).sum(dim=0)
    S = (w * torch.sin(theta)).sum(dim=0)
    theta_star = torch.atan2(S, C)

    # Prevent tan blow-up if θ drifts near ±π/2.
    limit = (math.pi / 2.0) - 1e-4
    theta_star = torch.clamp(theta_star, min=-limit, max=limit)

    merged_delta = float(tau) * torch.tan(theta_star)
    return (base_tensor.to(torch.float32) + merged_delta).to(dtype=dtype_out)
