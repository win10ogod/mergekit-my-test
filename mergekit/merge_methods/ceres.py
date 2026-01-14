# Copyright (C) 2026
# SPDX-License-Identifier: LGPL-3.0-only

"""CERES merge: Cubic Energy-Regularized Ensemble Shrinkage.

This method is designed to be a *strictly architecture-preserving* merge for
LLM-style checkpoints, while explicitly suppressing cross-model interference.

Overview
--------
Given per-model deltas Δ_i = (θ_i - θ_base) and weights w_i (Σ w_i = 1),
we first compute the weighted mean μ. We then estimate the *shared* (cross-model)
energy S using a second-moment identity, and finally obtain a blockwise scaling
α by solving a cubic equation derived from a penalty formulation.

Blockwise formulation
---------------------
For each parameter block b (a contiguous chunk of parameters), let:
  μ_b = Σ_i w_i Δ_{i,b}
  A_b = ||μ_b||_2^2
  B_b = Σ_i w_i^2 ||Δ_{i,b}||_2^2
  c   = Σ_i w_i^2

Define the estimated shared energy:
  S_b = max( (A_b - B_b) / (1 - c), 0 ).

Now define the blockwise scaled delta δ_b = α_b μ_b, where α_b is the minimizer of
the *energy-regularized* objective:
  J_b(α) = A_b (α - 1)^2 + λ (α^2 A_b - S_b)^2,    λ ≥ 0.

Taking the derivative and setting to zero yields the cubic:
  (α - 1) + 2 λ α (α^2 A_b - S_b) = 0
⇔ 2 λ A_b α^3 + (1 - 2 λ S_b) α - 1 = 0.

We solve this cubic numerically with a short, vectorized Newton iteration.
The resulting merged tensor is θ_out = θ_base + δ.

Shape handling
--------------
If shapes differ, CERES operates only on the largest common prefix sub-tensor
(common-submatrix). Outside the overlap, the output equals the base tensor.
"""

from typing import List

import torch

from mergekit.merge_methods.easy_define import merge_method
from mergekit.merge_methods.shape_utils import normalize_weights


def _common_prefix_slices(shapes: List[torch.Size]) -> tuple[slice, ...]:
    nd = min(len(s) for s in shapes)
    mins = [min(int(s[d]) for s in shapes) for d in range(nd)]
    return tuple(slice(0, m) for m in mins)


@merge_method(
    name="ceres",
    pretty_name="CERES (Cubic Energy-Regularized Ensemble Shrinkage)",
    reference_url=None,
)
def ceres_merge(
    tensors: List[torch.Tensor],
    base_tensor: torch.Tensor,
    weight: List[float] = 1.0,
    block_size: int = 256,
    lam: float = 0.25,
    newton_steps: int = 6,
    max_scale: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Merge via CERES."""

    if len(tensors) == 0:
        return base_tensor
    if lam < 0:
        raise ValueError("lam must be >= 0")
    if newton_steps < 1:
        raise ValueError("newton_steps must be >= 1")

    w = normalize_weights(weight, eps=eps)
    m = len(tensors)

    shapes = [base_tensor.shape] + [t.shape for t in tensors]
    sl = _common_prefix_slices([torch.Size(s) for s in shapes])

    if any((s.stop or 0) == 0 for s in sl):
        return base_tensor

    device = base_tensor.device
    base_sl = base_tensor[sl].to(dtype=torch.float32)

    # Single tensor case: just copy overlap from that tensor.
    if m == 1:
        out = base_tensor.clone()
        out[sl] = tensors[0][sl].to(dtype=out.dtype)
        return out

    flat_len = base_sl.numel()
    B = int(block_size)
    if B <= 0:
        raise ValueError("block_size must be positive")
    pad = (-flat_len) % B
    nb = (flat_len + pad) // B

    # Accumulators.
    mu = torch.zeros((nb, B), device=device, dtype=torch.float32)
    B_energy = torch.zeros((nb,), device=device, dtype=torch.float32)

    c = float(sum(float(x) * float(x) for x in w))
    denom = float(max(1.0 - c, 1e-12))

    for t, wi in zip(tensors, w):
        if float(wi) == 0.0:
            continue
        delta = (t[sl].to(torch.float32) - base_sl).reshape(-1)
        if pad:
            delta = torch.cat([delta, torch.zeros((pad,), device=device, dtype=torch.float32)], dim=0)
        dblk = delta.view(nb, B)
        mu.add_(dblk, alpha=float(wi))
        B_energy.add_(dblk.pow(2).sum(dim=1), alpha=float(wi) * float(wi))

    A_energy = mu.pow(2).sum(dim=1)
    S = (A_energy - B_energy) / denom
    S = torch.clamp(S, min=0.0)

    if lam == 0.0:
        scale = torch.ones_like(A_energy)
    else:
        # Newton solve on α for each block.
        # Start from EASE-like scale (clamped).
        alpha = torch.sqrt(S / (A_energy + float(eps)))
        alpha = torch.clamp(alpha, min=0.0, max=float(max_scale))

        A = A_energy
        lam_f = float(lam)
        for _ in range(int(newton_steps)):
            # f(α) = (α-1) + 2λ α (α^2 A - S)
            f = (alpha - 1.0) + 2.0 * lam_f * alpha * ((alpha * alpha) * A - S)
            # f'(α) = 1 + 2λ (3 α^2 A - S)
            fp = 1.0 + 2.0 * lam_f * (3.0 * (alpha * alpha) * A - S)
            alpha = alpha - f / (fp + float(eps))
            alpha = torch.clamp(alpha, min=0.0, max=float(max_scale))
        scale = alpha

    mu.mul_(scale.view(nb, 1))
    merged_delta = mu.reshape(-1)[:flat_len].view(base_sl.shape)

    out = base_tensor.clone()
    out[sl] = (base_sl + merged_delta).to(dtype=out.dtype)
    return out
