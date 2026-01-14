# Copyright (C) 2026
# SPDX-License-Identifier: LGPL-3.0-only

"""Cubic Energy-Matching (CEM) merge.

This file registers the `cem` merge method via mergekit's easy_define decorator.

The method is intentionally *data-free* and operates directly on parameter
differences (task vectors / deltas) with respect to a provided base model.
"""

from typing import List

import torch

from mergekit.merge_methods.easy_define import merge_method
from mergekit.merge_methods.shape_utils import delta_like_base, normalize_weights


@merge_method(
    name="cem",
    pretty_name="Cubic Energy Matching",
    reference_url=None,
)
def cem_merge(
    tensors: List[torch.Tensor],
    base_tensor: torch.Tensor,
    weight: List[float] = 1.0,
    lambda0: float = 0.25,
    iters: int = 2,
    eps: float = 1e-8,
    shape_mode: int = 3,
) -> torch.Tensor:
    """Merge tensors using a per-parameter cubic energy-matching barycenter.

    Parameters
    ----------
    tensors:
        Non-base model tensors (all tensors except the base model), as provided
        by mergekit.
    base_tensor:
        Tensor from the configured base model.
    weight:
        Per-model weights (one scalar per tensor). A single scalar default is
        broadcast by mergekit.
    lambda0:
        Dimensionless regularization strength. For global convexity guarantees
        (and a unique minimizer per parameter), values in (0, 0.49] are
        recommended.
    iters:
        Number of Newton iterations used to solve the cubic optimality
        condition. 1–3 is typically sufficient.
    eps:
        Numerical stability epsilon.
    shape_mode:
        Integer-coded tensor shape alignment mode (see
        mergekit.merge_methods.shape_utils.align_to_base).

    Returns
    -------
    torch.Tensor
        Merged tensor with the same shape/dtype as base_tensor.
    """

    if len(tensors) == 0:
        return base_tensor
    if len(tensors) == 1 and (lambda0 == 0.0 or iters <= 0):
        # Fast path: pure weighted mean with a single tensor.
        d = delta_like_base(tensors[0], base_tensor, shape_mode=shape_mode)
        return (base_tensor.to(torch.float32) + d).to(dtype=base_tensor.dtype)

    # Ensure a safe convex regime by default.
    if lambda0 < 0.0:
        lambda0 = 0.0
    if lambda0 > 0.49:
        lambda0 = 0.49

    w = normalize_weights(weight, eps=eps)

    m1 = torch.zeros_like(base_tensor, dtype=torch.float32)
    m2 = torch.zeros_like(base_tensor, dtype=torch.float32)

    # Compute weighted first and second moments of the aligned deltas.
    for t, wi in zip(tensors, w):
        if wi == 0.0:
            continue
        d = delta_like_base(t, base_tensor, shape_mode=shape_mode)
        m1.add_(d, alpha=wi)
        m2.add_(d * d, alpha=wi)

    # Adaptive per-parameter regularization: lambda = lambda0 / (m2 + eps)
    lam = lambda0 / (m2 + eps)

    # Solve f(y)=0 with Newton iterations, starting from y=m1.
    y = m1
    n_iter = int(max(iters, 0))
    for _ in range(n_iter):
        # f(y) = y - m1 + 2*lam*y*(y^2 - m2)
        y2 = y * y
        f = y - m1 + (2.0 * lam) * y * (y2 - m2)
        # f'(y) = 1 + 2*lam*(3*y^2 - m2)
        fp = 1.0 + (2.0 * lam) * (3.0 * y2 - m2)
        y = y - f / (fp + eps)

    out = base_tensor.to(torch.float32) + y
    return out.to(dtype=base_tensor.dtype)
