# Copyright (C) 2026
# SPDX-License-Identifier: LGPL-3.0-only

"""SVD-CSG (Consensus Spectral Gating) merge method.

This merge method operates in *task-vector space* relative to a base model.
For a given tensor, it:

1) forms per-model deltas (task vectors) relative to the base tensor,
2) computes a small Gram matrix between those deltas,
3) performs a spectral gating transform in the low-dimensional subspace spanned
   by the deltas,
4) maps the gated coefficients back to a merged delta, and
5) adds the merged delta to the base tensor.

The implementation is intentionally data-free and gradient-free.
"""

from typing import Any, Dict, List, Optional, Tuple

import torch
from typing_extensions import override

from mergekit.architecture import WeightInfo
from mergekit.common import ImmutableMap, ModelReference
from mergekit.graph import Task
from mergekit.merge_methods.base import (
    ConfigParameterDef,
    MergeMethod,
    MergeTensorInput,
)
from mergekit.merge_methods.rectify_embed import rectify_embed_sizes
from mergekit.merge_methods.shape_utils import safe_delta_like_base


def _sorted_eigh_desc(mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Eigen-decomposition of a symmetric matrix, sorted by descending eigenvalue."""
    # torch.linalg.eigh returns ascending order
    evals, evecs = torch.linalg.eigh(mat)
    order = torch.argsort(evals, descending=True)
    return evals[order], evecs[:, order]


class SvdCsgMergeTask(Task[torch.Tensor]):
    tensors: MergeTensorInput
    tensor_parameters: ImmutableMap[ModelReference, ImmutableMap[str, Any]]
    base_model: Optional[ModelReference]
    weight_info: WeightInfo

    # global params
    normalize_weights: bool
    lambda_: float
    alpha: float
    beta: float
    rho: float
    eps: float
    min_singular_value: float

    def uses_accelerator(self) -> bool:
        return True

    def arguments(self) -> Dict[str, Task]:
        return {"tensors": self.tensors}

    @torch.no_grad()
    def execute(
        self, tensors: Dict[ModelReference, torch.Tensor], **_kwargs
    ) -> torch.Tensor:
        keys: List[ModelReference] = list(tensors.keys())
        if not keys:
            raise RuntimeError("No tensors provided to SVD-CSG merge task")

        # Choose base model
        base_model = self.base_model or keys[0]
        if base_model not in tensors:
            raise RuntimeError(
                f"Base model {base_model} missing for tensor {self.weight_info.name}"
            )

        # Keep a stable ordering: base first, then others in original order.
        ordered_keys: List[ModelReference] = [base_model] + [
            k for k in keys if k != base_model
        ]
        ordered_tensors: List[torch.Tensor] = [tensors[k] for k in ordered_keys]

        # Rectify embedding sizes (common submatrix) if needed.
        rectify_embed_sizes(self.weight_info, ordered_tensors)

        # Update base tensor after possible rectification.
        base_t = ordered_tensors[0]
        base_dtype = base_t.dtype
        device = base_t.device

        # Note: Some users attempt to merge models with minor architectural
        # differences (non-embedding tensors with mismatched shapes). To keep
        # merges well-defined and runnable, we operate on the overlapping
        # sub-tensor and leave the remaining entries equal to the base.

        # Collect deltas and weights for non-base models
        delta_models: List[ModelReference] = []
        deltas: List[torch.Tensor] = []
        weights: List[float] = []

        for k, t in zip(ordered_keys[1:], ordered_tensors[1:]):
            delta_models.append(k)
            # Compute a delta of base_t.shape even if t.shape differs.
            deltas.append(
                safe_delta_like_base(
                    t,
                    base_t,
                    weight_name=self.weight_info.name,
                    model_name=str(k),
                )
            )
            weights.append(float(self.tensor_parameters[k]["weight"]))

        # If there are no deltas, return the base tensor.
        if not deltas:
            return base_t

        # Normalize weights if requested.
        w = torch.tensor(weights, dtype=torch.float32, device=device)
        if self.normalize_weights:
            w_sum = w.sum()
            if torch.isfinite(w_sum) and w_sum.abs() > self.eps:
                w = w / w_sum

        # Baseline merged delta (task arithmetic / linear on deltas)
        # delta0 = sum_i w_i * delta_i
        delta0 = torch.zeros_like(base_t, dtype=torch.float32)
        for wi, di in zip(w, deltas):
            delta0.add_(di, alpha=float(wi))

        # Flatten deltas into (k, m) for Gram computation (k is small).
        flat_deltas = torch.stack([d.reshape(-1) for d in deltas], dim=0)
        # Gram = D^T D in column-stacked convention, equivalently (k,m) @ (m,k)
        gram = flat_deltas @ flat_deltas.t()  # (k, k)

        # Eigen-decomposition: gram = V diag(sigma^2) V^T
        evals, V = _sorted_eigh_desc(gram)
        # singular values
        sig = torch.sqrt(torch.clamp(evals, min=0.0))

        # Optional: mask tiny singular values to avoid numerical blow-up
        # (still keeps method well-defined when deltas are nearly collinear).
        sig_safe = torch.where(sig > self.min_singular_value, sig, sig.new_full((), self.min_singular_value))

        # Spectral coordinates of baseline weights
        # z = V^T w
        z = V.t() @ w
        # c = sig * z (elementwise)
        c = sig * z

        # Directional consensus q_j in [-1, 1] (definition specific to this method)
        # q_j = (sum_i w_i V_{i,j}) / (sum_i w_i |V_{i,j}| + eps)
        absV = V.abs()
        denom = (absV.t() @ w).clamp_min(self.eps)
        numer = (V.t() @ w)
        q = numer / denom

        # Consensus gate u_j = (|q_j| + eps)^beta
        u = (q.abs() + self.eps).pow(self.beta)

        # Singular emphasis s_j = (sig_j / (mean(sig) + eps))^alpha
        sig_mean = sig.mean().clamp_min(self.eps)
        s = (sig / sig_mean).clamp_min(self.eps).pow(self.alpha)

        g = u * s

        # Gated spectral coefficients
        c_hat = c * g

        # Map back to coefficients over original deltas:
        # a = V (c_hat / sig)
        a = V @ (c_hat / sig_safe)

        # Synthesized merged delta in tensor space: delta1 = sum_i a_i * delta_i
        delta1 = torch.zeros_like(base_t, dtype=torch.float32)
        for ai, di in zip(a, deltas):
            delta1.add_(di, alpha=float(ai))

        # Norm matching: scale delta1 to match delta0's L2 norm, partially controlled by rho.
        n0 = torch.linalg.vector_norm(delta0)
        n1 = torch.linalg.vector_norm(delta1)
        if torch.isfinite(n0) and torch.isfinite(n1) and n0 > 0:
            scale = (n0 / (n1 + self.eps)).pow(self.rho)
            delta1.mul_(scale)

        # Final output
        out = base_t.to(dtype=torch.float32) + (self.lambda_ * delta1)
        return out.to(dtype=base_dtype)

    def group_label(self) -> Optional[str]:
        return self.tensors.group_label()


class SvdCsgMerge(MergeMethod):
    """Consensus Spectral Gating merge.

    Configuration parameters:

    Global:
      - normalize_weights: bool (default True)
      - lambda: float (default 1.0)      # overall delta scale
      - alpha: float (default 0.5)       # singular emphasis exponent
      - beta: float (default 2.0)        # consensus gate exponent
      - rho: float (default 1.0)         # norm-match exponent
      - eps: float (default 1e-8)        # numerical stability
      - min_singular_value: float (default 1e-6)

    Per-model:
      - weight: float (required)
    """

    def name(self) -> str:
        return "svd_csg"

    @override
    def pretty_name(self) -> Optional[str]:
        return "SVD-CSG"

    @override
    def reference_url(self) -> Optional[str]:
        # Intentionally points to mergekit paper for framework context; the method is defined here.
        return "https://arxiv.org/abs/2403.13257"

    def parameters(self) -> List[ConfigParameterDef]:
        return [
            ConfigParameterDef(name="normalize_weights", required=False, default_value=True),
            ConfigParameterDef(name="lambda", required=False, default_value=1.0),
            ConfigParameterDef(name="alpha", required=False, default_value=0.5),
            ConfigParameterDef(name="beta", required=False, default_value=2.0),
            ConfigParameterDef(name="rho", required=False, default_value=1.0),
            ConfigParameterDef(name="eps", required=False, default_value=1e-8),
            ConfigParameterDef(name="min_singular_value", required=False, default_value=1e-6),
        ]

    def tensor_parameters(self) -> List[ConfigParameterDef]:
        return [ConfigParameterDef(name="weight", required=True)]

    def make_task(
        self,
        *,
        output_weight: WeightInfo,
        tensors: MergeTensorInput,
        parameters: ImmutableMap[str, Any],
        tensor_parameters: ImmutableMap[ModelReference, ImmutableMap[str, Any]],
        base_model: Optional[ModelReference],
    ) -> Task:
        return SvdCsgMergeTask(
            tensors=tensors,
            tensor_parameters=tensor_parameters,
            base_model=base_model,
            weight_info=output_weight,
            normalize_weights=bool(parameters["normalize_weights"]),
            lambda_=float(parameters["lambda"]),
            alpha=float(parameters["alpha"]),
            beta=float(parameters["beta"]),
            rho=float(parameters["rho"]),
            eps=float(parameters["eps"]),
            min_singular_value=float(parameters["min_singular_value"]),
        )
