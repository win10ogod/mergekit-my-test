# Copyright (C) 2026
# SPDX-License-Identifier: LGPL-3.0-only

"""Shape-robust tensor alignment utilities for merge methods.

This module provides deterministic, *base-shape preserving* alignment primitives.

Design goals
-----------
1. **Never change the output architecture**: the merged tensor must always have
   the same shape as the chosen `base` tensor.
2. **Deterministic best-effort for mild heterogeneity**: if an incoming tensor
   has a different shape, only the largest common *prefix* sub-tensor is used.
   Everything outside the overlap is treated as zero-delta (or copied from base
   for aligned tensors).
3. **Quiet by default**: shape-mismatch handling should not spam logs. Optional
   warnings can be enabled per-call.

Notes
-----
- This is intentionally conservative. It does *not* attempt to upsample,
  downsample, interpolate, or reparameterize tensors. For heterogeneous
  architectures, the "common submatrix" approach is the safest assumption-free
  fallback.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import logging
import torch


_WARNED_KEYS: set[str] = set()


def _common_shape(a: torch.Size, b: torch.Size) -> torch.Size:
    if len(a) != len(b):
        # Rank mismatch: treat overlap along the minimum rank only.
        n = min(len(a), len(b))
        return torch.Size([min(int(a[i]), int(b[i])) for i in range(n)])
    return torch.Size([min(int(x), int(y)) for x, y in zip(a, b)])


def _prefix_slices(shape: torch.Size) -> Tuple[slice, ...]:
    return tuple(slice(0, int(s)) for s in shape)


def _normalize_weight_name(name: str) -> str:
    # Normalize layer indices to avoid per-layer spam when warn_mode="pattern".
    # Example: model.layers.12.self_attn.k_proj.weight -> model.layers.N.self_attn.k_proj.weight
    import re

    return re.sub(r"\b\d+\b", "N", name)


def _warn_once(key: str, fmt: str, *args) -> None:
    if key in _WARNED_KEYS:
        return
    _WARNED_KEYS.add(key)
    logging.warning(fmt, *args)


def delta_with_common_submatrix(
    *,
    base: torch.Tensor,
    other: torch.Tensor,
    weight_name: str,
    model_label: str,
    mode: str = "common_submatrix",
    out_dtype: torch.dtype = torch.float32,
    warn: bool = False,
    warn_mode: str = "pattern",
) -> torch.Tensor:
    """Compute (other - base) as a delta tensor shaped like `base`.

    If shapes match, this is simply `other - base` in `out_dtype`.

    If shapes differ and mode == "common_submatrix", the delta is computed only
    on the largest common prefix sub-tensor. The remainder is zero, ensuring
    that `base + delta` preserves the base shape.

    Parameters
    ----------
    base:
        Base tensor (target shape).
    other:
        Tensor to be merged into base (may have a different shape).
    weight_name:
        Parameter name (for optional logging).
    model_label:
        A short human-readable label for the tensor source (for optional logging).
    mode:
        "common_submatrix" or "error".
    out_dtype:
        Output dtype for the delta (float32 recommended).
    warn:
        If True, emit an *optional* warning when a mismatch is handled.
    warn_mode:
        Controls de-duplication keying when warn=True:
        - "pattern": normalize digits in weight_name (default)
        - "name": use exact weight_name
        - "full": include model_label and overlap
        - "none": no de-duplication (always warn)
    """

    if tuple(other.shape) == tuple(base.shape):
        return other.to(dtype=out_dtype) - base.to(dtype=out_dtype)

    if mode == "error":
        raise RuntimeError(
            f"Tensor size mismatch for {weight_name}: base={tuple(base.shape)}, other={tuple(other.shape)}"
        )
    if mode != "common_submatrix":
        raise ValueError(f"Unknown mode: {mode!r}")

    # Compute overlap.
    common = _common_shape(base.shape, other.shape)
    if len(common) != base.ndim:
        # If rank differs, fall back to overlap on the minimum rank, and only
        # fill that prefix; this is rare for real LLM checkpoints.
        # Build slices for the common rank and ignore extra dims.
        sl = _prefix_slices(common)
        delta = torch.zeros_like(base, dtype=out_dtype)
        # Use explicit slicing only if ranks are compatible at runtime.
        delta[sl] = other.to(dtype=out_dtype)[sl] - base.to(dtype=out_dtype)[sl]
    else:
        sl = _prefix_slices(common)
        delta = torch.zeros_like(base, dtype=out_dtype)
        delta[sl] = other.to(dtype=out_dtype)[sl] - base.to(dtype=out_dtype)[sl]

    if warn:
        if warn_mode == "none":
            key = f"{weight_name}|{model_label}|{tuple(common)}|{len(_WARNED_KEYS)}"
        elif warn_mode == "name":
            key = f"{weight_name}|{tuple(common)}"
        elif warn_mode == "pattern":
            key = f"{_normalize_weight_name(weight_name)}|{tuple(common)}"
        elif warn_mode == "full":
            key = f"{weight_name}|{model_label}|{tuple(common)}"
        else:
            raise ValueError(f"Unknown warn_mode: {warn_mode!r}")

        _warn_once(
            key,
            "Using common submatrix of size %s for %s (%s)",
            tuple(common),
            weight_name,
            model_label,
        )

    return delta


def safe_delta_like_base(
    other: torch.Tensor,
    base: torch.Tensor,
    *,
    weight_name: str,
    model_name: Optional[str] = None,
    mode: str = "common_submatrix",
    out_dtype: torch.dtype = torch.float32,
    warn: bool = False,
    warn_mode: str = "pattern",
) -> torch.Tensor:
    """Backwards-compatible wrapper used by custom merge methods."""

    return delta_with_common_submatrix(
        base=base,
        other=other,
        weight_name=weight_name,
        model_label=str(model_name) if model_name is not None else "model",
        mode=mode,
        out_dtype=out_dtype,
        warn=warn,
        warn_mode=warn_mode,
    )


def safe_stack_deltas_like_base(
    tensors: Sequence[torch.Tensor],
    base: torch.Tensor,
    *,
    weight_name: str,
    model_names: Optional[Sequence[str]] = None,
    mode: str = "common_submatrix",
    out_dtype: torch.dtype = torch.float32,
    warn: bool = False,
    warn_mode: str = "pattern",
) -> torch.Tensor:
    """Stack deltas aligned to the base shape.

    Returns a float32 tensor of shape (m, *base.shape).
    """

    deltas: List[torch.Tensor] = []
    for idx, t in enumerate(tensors):
        mn = None
        if model_names is not None and idx < len(model_names):
            mn = str(model_names[idx])
        deltas.append(
            safe_delta_like_base(
                t,
                base,
                weight_name=weight_name,
                model_name=mn,
                mode=mode,
                out_dtype=out_dtype,
                warn=warn,
                warn_mode=warn_mode,
            )
        )
    return torch.stack(deltas, dim=0)


def align_to_base(
    other: torch.Tensor,
    base: torch.Tensor,
    *,
    shape_mode: int = 3,
) -> torch.Tensor:
    """Align `other` to `base.shape` as float32.

    Supported shape_mode (int-coded)
    --------------------------------
    0: strict (raise if mismatch)
    1: common_submatrix (copy overlap, zero elsewhere)
    2: common_submatrix (alias of 1)
    3: common_submatrix (default)

    This intentionally does not attempt interpolation or pooling.
    """

    if tuple(other.shape) == tuple(base.shape):
        return other.to(dtype=torch.float32)
    if shape_mode == 0:
        raise RuntimeError(
            f"Tensor size mismatch: base={tuple(base.shape)}, other={tuple(other.shape)}"
        )

    # Common-subtensor copy.
    out = torch.zeros_like(base, dtype=torch.float32)
    common = _common_shape(base.shape, other.shape)
    sl = _prefix_slices(common)
    out[sl] = other.to(torch.float32)[sl]
    return out


def delta_like_base(
    other: torch.Tensor,
    base: torch.Tensor,
    *,
    shape_mode: int = 3,
) -> torch.Tensor:
    """Compute (aligned_other - base) as float32 with base shape."""

    aligned = align_to_base(other, base, shape_mode=shape_mode)
    return aligned - base.to(dtype=torch.float32)


def weighted_sum_(
    out: torch.Tensor,
    tensors: Iterable[torch.Tensor],
    weights: Sequence[float],
) -> torch.Tensor:
    """In-place weighted sum: out += sum_i weights[i] * tensors[i].

    Assumes `out` is float32.
    """

    for t, w in zip(tensors, weights):
        if float(w) == 0.0:
            continue
        out.add_(t, alpha=float(w))
    return out


def normalize_weights(weights: Sequence[float], eps: float = 1e-8) -> List[float]:
    s = float(sum(float(w) for w in weights))
    if s == 0.0:
        return [1.0 / len(weights)] * len(weights)
    inv = 1.0 / (s + eps)
    return [float(w) * inv for w in weights]
