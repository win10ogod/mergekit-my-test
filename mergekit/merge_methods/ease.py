# Copyright (C) 2026
# SPDX-License-Identifier: LGPL-3.0-only

"""EASE merge: Energy–Agreement Shrinkage Estimator.

This merge method is *data-free*: it operates directly on weight deltas with
respect to a configured base model.

Core idea
---------
Given per-model deltas Δ_i = (θ_i - θ_base), we compute the weighted mean
μ = Σ_i w_i Δ_i, then *shrink* μ blockwise using harmonic agreement of energies:

Let
  A_b = ||μ_b||_2^2
  B_b = Σ_i w_i^2 ||Δ_{i,b}||_2^2
  c   = Σ_i w_i^2

Define the estimated shared (cross-model) energy
  S_b = max( (A_b - B_b) / (1 - c), 0 ).

Then the merged delta on block b is
  δ_b = μ_b · (S_b / (A_b + eps))^{η/2},

optionally clamped to avoid amplification.

This estimator has the property that if deltas share a common component plus
independent zero-mean noise, then E[S_b] equals the common component energy.

Implementation details
----------------------
- Works on the largest common prefix sub-tensor across all participating tensors
  and the base tensor (common-submatrix overlap).
- Outside the overlap, the output equals the base tensor (no architecture drift).
"""

from typing import List

import torch

from mergekit.merge_methods.easy_define import merge_method
from mergekit.merge_methods.shape_utils import normalize_weights


def _common_prefix_slices(shapes: List[torch.Size]) -> tuple[slice, ...]:
    # Assumes all ranks match; if not, we conservatively use the minimum rank.
    nd = min(len(s) for s in shapes)
    mins = [min(int(s[d]) for s in shapes) for d in range(nd)]
    return tuple(slice(0, m) for m in mins)


@merge_method(
    name="ease",
    pretty_name="EASE (Energy–Agreement Shrinkage Estimator)",
    reference_url=None,
)
def ease_merge(
    tensors: List[torch.Tensor],
    base_tensor: torch.Tensor,
    weight: List[float] = 1.0,
    block_size: int = 256,
    eta: float = 1.0,
    max_scale: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Merge via EASE.

    Parameters
    ----------
    tensors:
        Non-base tensors supplied by mergekit (all except the base model).
    base_tensor:
        Tensor from the base model (output shape reference).
    weight:
        Per-model weights (one scalar per tensor). mergekit broadcasts a scalar
        default to all tensors.
    block_size:
        Block size (number of parameters) for blockwise energy estimation.
        Larger values increase smoothing; smaller values increase locality.
    eta:
        Shrinkage exponent. eta=0 -> no shrink (mean). eta=1 -> full shrink to
        the estimated shared energy.
    max_scale:
        Upper bound on the multiplicative scale applied to μ (prevents
        amplification). Use 1.0 for strictly non-amplifying behavior.
    eps:
        Numerical stability epsilon.
    """

    if len(tensors) == 0:
        return base_tensor

    # Normalize weights.
    w = normalize_weights(weight, eps=eps)
    m = len(tensors)

    # Compute common overlap slice across base and all tensors.
    shapes = [base_tensor.shape] + [t.shape for t in tensors]
    sl = _common_prefix_slices([torch.Size(s) for s in shapes])

    # If overlap is empty, return base.
    if any((s.stop or 0) == 0 for s in sl):
        return base_tensor

    device = base_tensor.device
    base_sl = base_tensor[sl].to(dtype=torch.float32)

    # If only one tensor: just copy overlap from that tensor (base elsewhere).
    if m == 1:
        out = base_tensor.clone()
        out[sl] = tensors[0][sl].to(dtype=out.dtype)
        return out

    # Flatten + pad to block multiple.
    flat_len = base_sl.numel()
    B = int(block_size)
    if B <= 0:
        raise ValueError("block_size must be positive")
    pad = (-flat_len) % B
    nb = (flat_len + pad) // B

    # Accumulators.
    mu = torch.zeros((nb, B), device=device, dtype=torch.float32)
    B_energy = torch.zeros((nb,), device=device, dtype=torch.float32)

    # Precompute c = Σ w_i^2
    c = float(sum(float(x) * float(x) for x in w))

    # If c is numerically 1, shrinkage denominator degenerates; fall back to mean.
    denom = max(1.0 - c, 0.0)
    if denom <= 1e-12:
        denom = 1.0  # makes S ~ (A-B), but we'll clamp scale <= 1 so it's safe.

    for t, wi in zip(tensors, w):
        if float(wi) == 0.0:
            continue

        delta = (t[sl].to(torch.float32) - base_sl).reshape(-1)
        if pad:
            delta = torch.cat([delta, torch.zeros((pad,), device=device, dtype=torch.float32)], dim=0)
        dblk = delta.view(nb, B)
        mu.add_(dblk, alpha=float(wi))
        B_energy.add_(dblk.pow(2).sum(dim=1), alpha=float(wi) * float(wi))

    # A_b = ||μ_b||^2
    A_energy = mu.pow(2).sum(dim=1)

    # S_b = max((A_b - B_b)/(1-c), 0)
    S = (A_energy - B_energy) / float(denom)
    S = torch.clamp(S, min=0.0)

    # scale_b = (S / (A + eps))^{eta/2}
    scale = (S / (A_energy + float(eps))).pow(0.5 * float(eta))
    if max_scale is not None:
        scale = torch.clamp(scale, max=float(max_scale))

    # Apply blockwise scaling.
    mu.mul_(scale.view(nb, 1))

    merged_delta = mu.reshape(-1)[:flat_len].view(base_sl.shape)

    out = base_tensor.clone()
    out_sl = (base_sl + merged_delta).to(dtype=out.dtype)
    out[sl] = out_sl
    return out
