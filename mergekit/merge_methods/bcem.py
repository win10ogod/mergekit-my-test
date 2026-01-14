# Copyright (C) 2026
# SPDX-License-Identifier: LGPL-3.0-only

"""Blockwise Cubic Energy-Matching (BCEM) merge.

BCEM is a block-structured variant of CEM.

Instead of matching energy (second moment) per coordinate, BCEM matches energy
per contiguous block (e.g., 256 parameters). Within each block, the merged delta
is constrained to lie in the direction of the weighted-mean delta, but is
allowed to scale by a blockwise factor s that is selected by minimizing a convex
one-dimensional objective. The optimality condition is a cubic equation in s.
"""

from typing import List

import torch

from mergekit.merge_methods.easy_define import merge_method
from mergekit.merge_methods.shape_utils import delta_like_base, normalize_weights


@merge_method(
    name="bcem",
    pretty_name="Blockwise Cubic Energy Matching",
    reference_url=None,
)
def bcem_merge(
    tensors: List[torch.Tensor],
    base_tensor: torch.Tensor,
    weight: List[float] = 1.0,
    lambda0: float = 0.25,
    iters: int = 2,
    block_size: int = 256,
    eps: float = 1e-8,
    shape_mode: int = 3,
) -> torch.Tensor:
    """Merge tensors using a blockwise cubic energy-matching barycenter.

    Parameters
    ----------
    tensors:
        Non-base model tensors.
    base_tensor:
        Tensor from the configured base model.
    weight:
        Per-model weights (one scalar per tensor). A single scalar default is
        broadcast by mergekit.
    lambda0:
        Dimensionless regularization strength. For global convexity guarantees
        (and a unique minimizer per block), values in (0, 0.49] are recommended.
    iters:
        Number of Newton iterations for the cubic optimality condition.
    block_size:
        Block size used to compute blockwise energies.
    eps:
        Numerical stability epsilon.
    shape_mode:
        Integer-coded tensor shape alignment mode.

    Returns
    -------
    torch.Tensor
        Merged tensor with the same shape/dtype as base_tensor.
    """

    if len(tensors) == 0:
        return base_tensor

    # Safe convex regime by default.
    if lambda0 < 0.0:
        lambda0 = 0.0
    if lambda0 > 0.49:
        lambda0 = 0.49

    block_size = int(max(block_size, 1))
    w = normalize_weights(weight, eps=eps)

    base_f = base_tensor.to(torch.float32)
    base_flat = base_f.reshape(-1)
    n = base_flat.numel()
    nb = (n + block_size - 1) // block_size
    pad = nb * block_size - n

    # m_flat: weighted mean delta, shape [n]
    m_flat = torch.zeros((n,), device=base_flat.device, dtype=torch.float32)
    # e_blk: weighted mean energy per block, shape [nb]
    e_blk = torch.zeros((nb,), device=base_flat.device, dtype=torch.float32)

    # Accumulate mean and energy.
    for t, wi in zip(tensors, w):
        if wi == 0.0:
            continue
        d = delta_like_base(t, base_tensor, shape_mode=shape_mode).reshape(-1)
        m_flat.add_(d, alpha=wi)

        if pad:
            d2 = torch.cat([d * d, torch.zeros((pad,), device=d.device, dtype=d.dtype)])
        else:
            d2 = d * d
        e_blk.add_(d2.reshape(nb, block_size).sum(dim=1), alpha=wi)

    # Reshape mean delta into blocks (with padding).
    if pad:
        m_pad = torch.cat([m_flat, torch.zeros((pad,), device=m_flat.device, dtype=m_flat.dtype)])
    else:
        m_pad = m_flat
    m_blk = m_pad.reshape(nb, block_size)

    # Blockwise mean energy of the mean vector.
    a_blk = (m_blk * m_blk).sum(dim=1)  # ||m||^2 per block

    # Adaptive per-block regularization.
    lam = lambda0 / (e_blk + eps)

    # Solve for scaling s per block.
    s = torch.ones((nb,), device=m_blk.device, dtype=torch.float32)
    n_iter = int(max(iters, 0))
    for _ in range(n_iter):
        s2 = s * s
        # f(s) = s - 1 + 2*lam*s*(s^2*a - e)
        f = s - 1.0 + (2.0 * lam) * s * (s2 * a_blk - e_blk)
        # f'(s) = 1 + 2*lam*(3*a*s^2 - e)
        fp = 1.0 + (2.0 * lam) * (3.0 * a_blk * s2 - e_blk)
        s = s - f / (fp + eps)

    delta_blk = s[:, None] * m_blk
    delta_flat = delta_blk.reshape(-1)[:n]
    out = base_f + delta_flat.reshape(base_f.shape)
    return out.to(dtype=base_tensor.dtype)
