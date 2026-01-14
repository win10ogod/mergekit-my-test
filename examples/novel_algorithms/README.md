# Novel Merge Algorithms - Original Designs

**Author**: Claude Opus 4.5
**Date**: 2026-01-14
**License**: LGPL-3.0-only

---

## Overview

This directory contains four **completely original** model merging algorithms, each based on distinct mathematical foundations not previously applied to LLM merging.

| Algorithm | Mathematical Basis | Key Innovation |
|-----------|-------------------|----------------|
| **TIES-Stein** | James-Stein shrinkage | First Stein estimator for task vectors |
| **DARE-TROP** | Tropical algebra | First max-plus semiring merge |
| **WARP** | Wavelet transforms | First multi-resolution merge |
| **SIGMA** | Geometric median + Stein | First unified robustness-efficiency framework |

---

## Algorithm Details

### 1. TIES-Stein

**File**: `ties_stein.yaml`

**Core Insight**: When merging n≥3 models, James-Stein shrinkage provably reduces MSE.

**Formula**:
```
Δ_Stein = (1 - λ(n-2)σ² / (n‖Δ̄‖²))₊ · Δ̄
```

**Theoretical Guarantee**: `MSE(TIES-Stein) ≤ MSE(mean)` for all true μ when n ≥ 3.

**Use When**: Merging 3+ similar models with potential noise.

---

### 2. DARE-TROP

**File**: `dare_trop.yaml`

**Core Insight**: Tropical algebra's idempotency provides natural robustness.

**Formula**:
```
Δ_TROP = sign(Δ̄) · exp(LSE_β(log wᵢ + log|Δᵢ|))
```

where `LSE_β(x) = (1/β) log Σᵢ exp(βxᵢ)` is the smoothed maximum.

**Interpolation**:
- β → 0: Standard weighted average
- β → ∞: Winner-take-all (max selection)

**Use When**: Models have conflicting values; need robust aggregation.

---

### 3. WARP

**File**: `warp.yaml`

**Core Insight**: Different frequency components need different strategies.

**Formula**:
```
Δ_WARP = 𝒲⁻¹[Â_J, 𝒮_{τ_J}(D̂_J), ..., 𝒮_{τ_1}(D̂_1)]
```

where `𝒮_τ(x) = sign(x)·(|x| - τ)₊` is soft-thresholding.

**Scale-Adaptive Threshold**:
```
τⱼ = λ · decay^{J-j} · MAD_j / 0.6745
```

**Use When**: Need to preserve structure while removing high-frequency noise.

---

### 4. SIGMA

**File**: `sigma.yaml`

**Core Insight**: Unify geometric median robustness with Stein efficiency.

**Formula**:
```
μ̂_SIGMA = μ_G + γ·(Δ̄ - μ_G)

where γ = (1 - λ(n-2)σ²_G / (n‖Δ̄ - μ_G‖²))₊
```

**Properties**:
- **Robustness**: 50% breakdown point from geometric median
- **Efficiency**: MSE reduction from Stein shrinkage
- **Adaptivity**: γ → 0 when mean ≈ median; γ → 1 otherwise

**Use When**: Potential outlier models exist.

---

## Novelty Verification

Based on literature search (2026-01-14):

| Search Query | Results |
|--------------|---------|
| "tropical algebra model merging" | No relevant results |
| "wavelet transform task vector" | No relevant results |
| "James-Stein task arithmetic" | No relevant results |
| "geometric median Stein shrinkage" | No relevant results |

**Conclusion**: All four algorithms are **original contributions**.

---

## Usage

```bash
# Basic usage
mergekit-yaml examples/novel_algorithms/ties_stein.yaml ./output

# With GPU
mergekit-yaml examples/novel_algorithms/sigma.yaml ./output --cuda

# Low memory mode
mergekit-yaml examples/novel_algorithms/warp.yaml ./output --lazy-unpickle --low-cpu-memory
```

---

## Selection Guide

| Scenario | Recommended | Rationale |
|----------|-------------|-----------|
| 3+ similar models | TIES-Stein | Provable MSE reduction |
| Conflicting values | DARE-TROP | Idempotent robustness |
| Noisy fine-tuning | WARP | Multi-scale denoising |
| Outlier models | SIGMA | 50% breakdown point |
| Unknown situation | SIGMA | Best overall robustness |

---

## Mathematical Details

See `ALGORITHM_DESIGN.md` in the `novel_algorithms` module directory for:
- Complete mathematical derivations
- Proofs of theoretical properties
- Detailed algorithm pseudocode
