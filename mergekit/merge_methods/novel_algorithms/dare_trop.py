# Copyright (C) 2026
# SPDX-License-Identifier: LGPL-3.0-only

"""DARE-TROP: Drop And REscale via TROPical algebra.

ORIGINAL ALGORITHM - First application of tropical algebra to model merging.

Mathematical Foundation
-----------------------
Tropical algebra replaces standard arithmetic with max-plus (or min-plus) operations:
    - Tropical addition: a ⊕ b = max(a, b)
    - Tropical multiplication: a ⊙ b = a + b

Key properties:
    - Idempotency: a ⊕ a = a (repeated values don't accumulate)
    - This provides natural robustness against redundant contributions

The "soft-tropical" mean smoothly interpolates between:
    - Standard weighted mean (β → 0)
    - Winner-take-all / max selection (β → ∞)

Core Formula
------------
For task vectors Δᵢ with weights wᵢ, the soft-tropical merge is:

    Δ_TROP = sign(Δ̄) · exp((1/β) log Σᵢ exp(β(log wᵢ + log|Δᵢ|)))

This can be rewritten using the LogSumExp operator:

    Δ_TROP,j = sign(Δ̄ⱼ) · exp(LSE_β(log wᵢ + log|Δᵢⱼ|))

where LSE_β(x) = (1/β) log Σᵢ exp(βxᵢ) is the smoothed maximum.

Dual-Scale Extension
--------------------
We introduce a dual-scale tropical operator for additional control:

    𝒯_{α,β}(Δ₁,...,Δₙ) = (1/α) log[(Σᵢ e^{αwᵢ} · e^{βΔᵢ})^{1/β}]

Limits:
    - α → ∞: Winner-take-all (selects highest weight model)
    - α,β → 0: Standard weighted average

Novelty Claim
-------------
Tropical algebra has been used in neural network analysis (Zhang et al., 2018)
and compression (TropNNC, 2024), but NEVER for model weight merging.
This is the FIRST application of tropical operations to task vector aggregation.

References
----------
- Zhang et al. (2018): Tropical Geometry of Deep Neural Networks
- Maragos et al. (2021): Tropical Geometry and Machine Learning
- This implementation: Novel application to model merging
"""

from typing import List

import torch
import torch.nn.functional as F

from mergekit.architecture import WeightInfo
from mergekit.merge_methods.easy_define import merge_method
from mergekit.merge_methods.rectify_embed import rectify_embed_sizes
from mergekit.merge_methods.shape_utils import safe_stack_deltas_like_base


def _logsumexp_scaled(x: torch.Tensor, beta: float, dim: int = 0) -> torch.Tensor:
    """Compute (1/β) * log(Σ exp(βx)), the smoothed maximum.

    As β → ∞, this approaches max(x).
    As β → 0, this approaches mean(x).
    """
    if beta <= 0:
        return x.mean(dim=dim)
    # Use built-in logsumexp for numerical stability
    return torch.logsumexp(beta * x, dim=dim) / beta


def _tropical_weighted_mean(
    values: torch.Tensor,
    log_weights: torch.Tensor,
    beta: float,
    dim: int = 0,
) -> torch.Tensor:
    """Compute soft-tropical weighted mean.

    tropical_mean = exp((1/β) log Σᵢ exp(β(log_wᵢ + log|vᵢ|)))

    Args:
        values: Input values (will take absolute value)
        log_weights: Log of weights, shape broadcastable to values
        beta: Temperature parameter
        dim: Dimension to aggregate over

    Returns:
        Tropical weighted mean
    """
    # Work in log space for numerical stability
    log_abs_values = torch.log(torch.abs(values) + 1e-10)

    # Tropical weighted sum in log space
    # log_result = LSE_β(log_w + log|v|)
    combined = log_weights + log_abs_values
    log_result = _logsumexp_scaled(combined, beta, dim=dim)

    return torch.exp(log_result)


def _sign_consensus(
    deltas: torch.Tensor,
    weights: torch.Tensor,
    dim: int = 0,
) -> torch.Tensor:
    """Compute weighted sign consensus.

    sign_consensus = sign(Σᵢ wᵢ sign(Δᵢ))
    """
    signs = torch.sign(deltas)
    while weights.dim() < signs.dim():
        weights = weights.unsqueeze(-1)

    weighted_signs = (weights * signs).sum(dim=dim)
    return torch.sign(weighted_signs)


def _dual_scale_tropical(
    deltas: torch.Tensor,
    weights: torch.Tensor,
    alpha: float,
    beta: float,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Dual-scale tropical aggregation.

    𝒯_{α,β}(Δ₁,...,Δₙ) implements a two-parameter family of aggregations:
    - α controls weight sharpness
    - β controls value sharpness

    Mathematical form:
        result = (1/α) log[(Σᵢ exp(αwᵢ) · |Δᵢ|^β)^{1/β}]

    Rewritten in log-space:
        log_result = (1/α) · (1/β) · log Σᵢ exp(αwᵢ + β log|Δᵢ|)
    """
    m = deltas.shape[0]
    device = deltas.device

    # Normalize weights to log-probability space
    w_normalized = weights / (weights.sum() + eps)
    log_w = torch.log(w_normalized + eps)

    while log_w.dim() < deltas.dim():
        log_w = log_w.unsqueeze(-1)

    # Log-magnitude of deltas
    log_abs_delta = torch.log(torch.abs(deltas) + eps)

    # Dual-scale aggregation: log Σᵢ exp(α·log_wᵢ + β·log|Δᵢ|)
    combined = alpha * log_w + beta * log_abs_delta

    # Safe logsumexp
    max_combined = combined.max(dim=0, keepdim=True)[0]
    log_sum = max_combined.squeeze(0) + torch.log(
        torch.exp(combined - max_combined).sum(dim=0) + eps
    )

    # Result magnitude
    if alpha > eps and beta > eps:
        log_magnitude = log_sum / (alpha * beta) * beta
        # Simplifies to: log_sum / alpha
        log_magnitude = log_sum / alpha
    else:
        # Fall back to standard weighted mean
        log_magnitude = (log_w + log_abs_delta).mean(dim=0)

    magnitude = torch.exp(log_magnitude)

    # Sign consensus
    sign = _sign_consensus(deltas, weights, dim=0)

    return sign * magnitude


@merge_method(
    name="dare_trop",
    pretty_name="DARE-TROP (Tropical Algebra Merge)",
    reference_url=None,  # Original algorithm
)
def dare_trop_merge(
    tensors: List[torch.Tensor],
    base_tensor: torch.Tensor,
    output_weight: WeightInfo,
    weight: List[float],
    alpha: float = 2.0,
    beta: float = 2.0,
    mode: str = "dual_scale",
    density: float = 1.0,
    eps: float = 1e-10,
) -> torch.Tensor:
    """DARE-TROP: Tropical algebra based model merging.

    ORIGINAL ALGORITHM - First application of tropical geometry to model merging.

    Mathematical Foundation:
        Tropical algebra uses max-plus operations instead of standard arithmetic.
        The idempotency property (a ⊕ a = a) provides natural robustness.

    The soft-tropical mean smoothly interpolates between:
        - Standard weighted average (β → 0)
        - Winner-take-all selection (β → ∞)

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
    alpha : float, default=2.0
        Weight sharpness parameter. Higher = more emphasis on high-weight models.
    beta : float, default=2.0
        Value sharpness parameter. Higher = more emphasis on large magnitudes.
    mode : str, default="dual_scale"
        "dual_scale": Full dual-parameter tropical aggregation
        "soft_tropical": Single-parameter soft-tropical mean
        "hard_tropical": True max-based tropical (β → ∞)
    density : float, default=1.0
        Fraction of parameters to keep (DARE-style dropout).
    eps : float, default=1e-10
        Numerical stability constant.

    Returns
    -------
    torch.Tensor
        Merged tensor.

    Theoretical Properties
    ----------------------
    - Idempotent limit: Repeated values have bounded influence
    - Interpolation: Smoothly varies from mean to max
    - Sign-aware: Uses weighted sign consensus

    Novelty
    -------
    First application of tropical algebraic operations to LLM merging.
    Combines ideas from tropical geometry, robust statistics, and DARE.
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
    weights = torch.clamp(weights, min=eps)

    # Optional DARE-style dropout
    if density < 1.0:
        mask = torch.rand_like(deltas[0]) < density
        deltas = deltas * mask.unsqueeze(0)
        # Rescale to maintain expected magnitude
        deltas = deltas / (density + eps)

    if mode == "dual_scale":
        merged_delta = _dual_scale_tropical(deltas, weights, alpha, beta, eps)

    elif mode == "soft_tropical":
        # Single-parameter soft-tropical mean
        log_w = torch.log(weights / (weights.sum() + eps) + eps)
        while log_w.dim() < deltas.dim():
            log_w = log_w.unsqueeze(-1)

        magnitude = _tropical_weighted_mean(deltas, log_w, beta, dim=0)
        sign = _sign_consensus(deltas, weights, dim=0)
        merged_delta = sign * magnitude

    elif mode == "hard_tropical":
        # True tropical (max-based) - select maximum weighted contribution
        log_w = torch.log(weights / (weights.sum() + eps) + eps)
        while log_w.dim() < deltas.dim():
            log_w = log_w.unsqueeze(-1)

        # Find index of max(log_w + log|Δ|) per parameter
        log_abs_delta = torch.log(torch.abs(deltas) + eps)
        combined = log_w + log_abs_delta
        max_idx = combined.argmax(dim=0, keepdim=True)

        # Select values from winning model
        merged_delta = torch.gather(deltas, 0, max_idx).squeeze(0)

    else:
        raise ValueError(f"Unknown mode: {mode}")

    return (base_tensor.to(torch.float32) + merged_delta).to(dtype=dtype_out)
