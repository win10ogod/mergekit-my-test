# Copyright (C) 2026
# SPDX-License-Identifier: LGPL-3.0-only

"""HOUSE merge method.

HOUSE = Householder-reflected robust barycenter (blockwise)

This method uses a deterministic, data-dependent orthogonal transform per block
via a Householder reflection derived from the *base* tensor. In the reflected
domain it computes a smooth robust barycenter using a log-cosh potential, then
maps the result back (the inverse equals itself).

High-level steps (per weight tensor):
  1) x_i = θ_i - θ_base
  2) split into blocks of length B
  3) for each block b: build Householder vector u_b from base block
  4) reflect each model block: y_{i,b} = H(u_b) x_{i,b}
  5) robust barycenter in y-space (coordinate-wise Newton on log-cosh)
  6) optional per-block energy match
  7) inverse reflect (same H) and add back to base

Rationale
  - Householder reflections are orthogonal and preserve block energy exactly.
  - The data-dependent u_b provides deterministic mixing without SVD/Hadamard.
  - log-cosh barycenter provides bounded influence for heavy-tailed deltas.
"""

from dataclasses import dataclass
from typing import List

import math

import torch
import torch.nn.functional as F

from mergekit.architecture import WeightInfo
from mergekit.merge_methods.easy_define import merge_method
from mergekit.merge_methods.rectify_embed import rectify_embed_sizes
from mergekit.merge_methods.shape_utils import safe_stack_deltas_like_base


@dataclass(frozen=True)
class _HouseParams:
    block_size: int
    beta: float
    iters: int
    energy_match: bool
    eps: float


def _householder_u(base_blocks: torch.Tensor, eps: float) -> torch.Tensor:
    """Build Householder direction vectors u for each block.

    Args:
        base_blocks: (n_blocks, B) float tensor
        eps: stability

    Returns:
        u: (n_blocks, B) float tensor, guaranteed non-zero per block
    """

    n_blocks, B = base_blocks.shape
    device = base_blocks.device

    # Normalize base direction; if norm is ~0, fall back to e1.
    b_norm = torch.linalg.vector_norm(base_blocks, dim=-1).clamp_min(eps)
    v = base_blocks / b_norm.unsqueeze(-1)

    e1 = torch.zeros((1, B), device=device, dtype=base_blocks.dtype)
    e1[0, 0] = 1.0
    e1 = e1.expand(n_blocks, B)

    # Choose sign to avoid cancellation when v ≈ -e1.
    s = torch.where(v[:, 0] >= 0, 1.0, -1.0).to(base_blocks.dtype)
    u = v + s.unsqueeze(-1) * e1

    # If u becomes too small, force it to e1.
    u_norm2 = (u * u).sum(dim=-1)
    mask = u_norm2 < (eps * eps)
    if mask.any():
        u = u.clone()
        u[mask] = e1[mask]
    return u


def _apply_householder(x: torch.Tensor, u: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply per-block Householder reflection.

    Args:
        x: (m, n_blocks, B)
        u: (n_blocks, B)
    """

    # H = I - 2 u u^T / (u^T u)
    u_norm2 = (u * u).sum(dim=-1).clamp_min(eps)  # (n_blocks,)
    dot = (x * u.unsqueeze(0)).sum(dim=-1)  # (m, n_blocks)
    scale = 2.0 * dot / u_norm2.unsqueeze(0)
    return x - scale.unsqueeze(-1) * u.unsqueeze(0)


def _robust_logcosh_barycenter(y: torch.Tensor, w: torch.Tensor, params: _HouseParams) -> torch.Tensor:
    """Coordinate-wise robust barycenter under log-cosh potential.

    Args:
        y: (m, n_blocks, B)
        w: (m,) non-negative, sums to 1
    """

    beta = float(params.beta)
    eps = float(params.eps)

    # init with weighted mean
    y_hat = (w.view(-1, 1, 1) * y).sum(dim=0)
    for _ in range(int(params.iters)):
        r = y_hat.unsqueeze(0) - y
        t = torch.tanh(beta * r)
        g = (w.view(-1, 1, 1) * t).sum(dim=0)
        h = (w.view(-1, 1, 1) * (beta * (1.0 - t * t))).sum(dim=0)
        y_hat = y_hat - g / (h + eps)

    if params.energy_match:
        # target per-block energy
        E_t = (w.view(-1, 1, 1) * (y * y)).sum(dim=0).sum(dim=-1)
        E_y = (y_hat * y_hat).sum(dim=-1)
        scale = torch.sqrt(E_t / (E_y + eps)).unsqueeze(-1)
        y_hat = y_hat * scale

    return y_hat


@merge_method(
    name="house",
    pretty_name="HOUSE (Householder-Reflected Robust Barycenter)",
)
def house_merge(
    tensors: List[torch.Tensor],
    base_tensor: torch.Tensor,
    output_weight: WeightInfo,
    weight: List[float],
    block_size: int = 256,
    beta: float = 1.5,
    iters: int = 2,
    energy_match: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """HOUSE merge."""

    if block_size < 2:
        raise ValueError("block_size must be >= 2")
    if beta <= 0:
        raise ValueError("beta must be > 0")
    if iters < 1:
        raise ValueError("iters must be >= 1")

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

    # Weights: non-negative normalized.
    w = torch.tensor(weight, dtype=torch.float32, device=device)
    w = torch.clamp(w, min=0.0)
    w_sum = w.sum()
    if not torch.isfinite(w_sum) or w_sum <= eps:
        w = torch.full_like(w, 1.0 / float(w.numel()))
    else:
        w = w / w_sum

    # Build deltas and flatten. If any input tensor has a shape mismatch, only
    # the overlapping region contributes.
    deltas = safe_stack_deltas_like_base(
        tensors,
        base_tensor,
        weight_name=output_weight.name,
    )
    m = deltas.shape[0]
    x = deltas.reshape(m, -1)
    d = x.shape[1]

    B = int(block_size)
    n_blocks = (d + B - 1) // B
    pad = n_blocks * B - d
    if pad:
        x = F.pad(x, (0, pad))
        base_flat = F.pad(base_tensor.reshape(-1).to(torch.float32), (0, pad))
    else:
        base_flat = base_tensor.reshape(-1).to(torch.float32)

    x = x.view(m, n_blocks, B)
    base_blocks = base_flat.view(n_blocks, B)

    params = _HouseParams(
        block_size=B,
        beta=float(beta),
        iters=int(iters),
        energy_match=bool(energy_match),
        eps=float(eps),
    )

    u = _householder_u(base_blocks, eps=float(eps))
    y = _apply_householder(x, u, eps=float(eps))
    y_hat = _robust_logcosh_barycenter(y, w=w, params=params)
    x_hat = _apply_householder(y_hat.unsqueeze(0), u, eps=float(eps)).squeeze(0)

    merged = x_hat.reshape(-1)
    if pad:
        merged = merged[:d]
    merged = merged.view_as(base_tensor)

    return (base_tensor.to(torch.float32) + merged).to(dtype=dtype_out)
