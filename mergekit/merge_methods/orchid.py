# Copyright (C) 2026
# SPDX-License-Identifier: LGPL-3.0-only

"""mergekit.merge_methods.orchid

ORCHID (Orthogonally-Rotated Cosh-Influence with Harmonic energy matching for
Interference Decoupling)

Design goals
  - data-free, tensor-only merging (no calibration data)
  - non-SVD, fast, blockwise orthogonal mixing
  - robust aggregation to reduce destructive sign/magnitude interference

Implementation notes
  - This file intentionally does NOT use `from __future__ import annotations`.
    mergekit's `easy_define.merge_method` inspects runtime annotations and
    requires concrete `typing.List[torch.Tensor]` objects (not strings).
"""

from dataclasses import dataclass
from typing import List

import hashlib
import math

import torch
import torch.nn.functional as F

from mergekit.architecture import WeightInfo
from mergekit.merge_methods.easy_define import merge_method
from mergekit.merge_methods.rectify_embed import rectify_embed_sizes
from mergekit.merge_methods.shape_utils import safe_delta_like_base


def _stable_int_hash(s: str) -> int:
    """Deterministic 32-bit hash for seeding (independent of Python hash randomization)."""

    digest = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def _is_power_of_two(x: int) -> bool:
    return (x > 0) and ((x & (x - 1)) == 0)


def _fwht(x: torch.Tensor) -> torch.Tensor:
    """Fast Walsh–Hadamard Transform along the last dimension.

    Args:
        x: Tensor of shape (..., B) where B is a power of two.

    Returns:
        Tensor with same shape; *unnormalized* transform.
    """

    y = x.contiguous()
    *leading, B = y.shape
    h = 1
    while h < B:
        y = y.view(-1, B // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y0 = a + b
        y1 = a - b
        y = torch.stack((y0, y1), dim=2).view(-1, B)
        h *= 2
    return y.view(*leading, B)


@dataclass(frozen=True)
class _OrchidParams:
    block_size: int
    beta: float
    iters: int
    energy_match: bool
    eps: float
    seed: int


def _make_rademacher_sign(
    B: int, *, device: torch.device, dtype: torch.dtype, seed: int
) -> torch.Tensor:
    """Deterministically generate a Rademacher (+1/-1) vector."""

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) % (2**63 - 1))
    s = torch.randint(0, 2, (B,), generator=gen, device=device, dtype=torch.int8)
    s = s.to(dtype=torch.int16) * 2 - 1
    return s.to(dtype=dtype)


def _orchid_merge_delta(
    deltas: List[torch.Tensor],
    weights: torch.Tensor,
    *,
    weight_name: str,
    params: _OrchidParams,
) -> torch.Tensor:
    """Merge a list of delta tensors into a single delta tensor."""

    if not deltas:
        raise ValueError("ORCHID requires at least one non-base model tensor")

    # Normalize weights safely
    w = weights.to(dtype=torch.float32, device=deltas[0].device)
    w = torch.clamp(w, min=0)
    w_sum = w.sum()
    if w_sum.item() <= 0:
        w = torch.ones_like(w) / float(w.numel())
    else:
        w = w / w_sum

    B = int(params.block_size)
    if not _is_power_of_two(B):
        raise ValueError(f"block_size must be a power of two, got {B}")
    beta = float(params.beta)
    if beta <= 0:
        raise ValueError("beta must be > 0")
    iters = int(params.iters)
    if iters < 1:
        raise ValueError("iters must be >= 1")
    eps = float(params.eps)

    # Flatten
    orig_shape = deltas[0].shape
    dtype_out = deltas[0].dtype
    device = deltas[0].device

    vecs = [d.reshape(-1).to(dtype=torch.float32) for d in deltas]
    d = vecs[0].numel()
    n_blocks = (d + B - 1) // B
    pad = n_blocks * B - d

    # Deterministic per-weight seed (global seed xor stable hash of tensor name)
    seed = (int(params.seed) ^ _stable_int_hash(weight_name)) & 0xFFFFFFFF
    sign = _make_rademacher_sign(B, device=device, dtype=torch.float32, seed=seed)
    inv_sqrt_B = 1.0 / math.sqrt(B)

    # Transform all deltas: y_i = H (s ⊙ x_i) / sqrt(B)
    Ys: List[torch.Tensor] = []
    for x in vecs:
        if pad:
            x = F.pad(x, (0, pad))
        xb = x.view(n_blocks, B)
        xb = xb * sign
        yb = _fwht(xb) * inv_sqrt_B
        Ys.append(yb)
    Y = torch.stack(Ys, dim=0)  # (m, n_blocks, B)

    # Initialize with weighted mean
    y = (w.view(-1, 1, 1) * Y).sum(dim=0)

    # Newton iterations for Σ_i w_i * (1/β) log cosh(β (y - y_i))
    for _ in range(iters):
        r = y.unsqueeze(0) - Y
        t = torch.tanh(beta * r)
        g = (w.view(-1, 1, 1) * t).sum(dim=0)
        h = (w.view(-1, 1, 1) * (beta * (1.0 - t * t))).sum(dim=0)
        y = y - g / (h + eps)

    if params.energy_match:
        E_t = (w.view(-1, 1, 1) * (Y * Y)).sum(dim=0).sum(dim=-1)
        E_y = (y * y).sum(dim=-1)
        scale = torch.sqrt(E_t / (E_y + eps)).unsqueeze(-1)
        y = y * scale

    # Inverse transform: x = s ⊙ H(y) / sqrt(B)
    xb = _fwht(y) * inv_sqrt_B
    xb = xb * sign
    x = xb.reshape(-1)
    if pad:
        x = x[:d]
    return x.view(orig_shape).to(dtype=dtype_out)


@merge_method(
    name="orchid",
    pretty_name="ORCHID (Hadamard-Rotated Robust Barycenter)",
)
def orchid_merge(
    tensors: List[torch.Tensor],
    base_tensor: torch.Tensor,
    output_weight: WeightInfo,
    weight: List[float],
    block_size: int = 256,
    beta: float = 1.5,
    iters: int = 2,
    energy_match: bool = True,
    eps: float = 1e-6,
    seed: int = 0,
) -> torch.Tensor:
    """ORCHID merge.

    Requirements:
      - `base_model` must be specified in the YAML (base_tensor is required).
      - `weight` must be provided per-model.
    """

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

    # Compute per-model task vectors. If a tensor shape differs from the base
    # tensor, only the overlapping sub-tensor contributes to the delta; the
    # remainder is left unchanged (delta = 0), keeping the output shape equal
    # to the base model.
    deltas = [
        safe_delta_like_base(t, base_tensor, weight_name=output_weight.name)
        for t in tensors
    ]
    params = _OrchidParams(
        block_size=block_size,
        beta=beta,
        iters=iters,
        energy_match=energy_match,
        eps=eps,
        seed=seed,
    )

    merged_delta = _orchid_merge_delta(
        deltas,
        weights=torch.tensor(weight, device=base_tensor.device, dtype=torch.float32),
        weight_name=output_weight.name,
        params=params,
    )
    return base_tensor + merged_delta
