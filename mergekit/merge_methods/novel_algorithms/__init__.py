# Copyright (C) 2026
# SPDX-License-Identifier: LGPL-3.0-only

"""Novel merge algorithms - Original designs.

This module contains four completely original merge algorithms:
1. TIES-Stein: James-Stein shrinkage for task vectors
2. DARE-TROP: Tropical algebra based merging
3. WARP: Wavelet adaptive residual pooling
4. SIGMA: Stein-inspired geometric median aggregation
"""

import mergekit.merge_methods.novel_algorithms.ties_stein
import mergekit.merge_methods.novel_algorithms.dare_trop
import mergekit.merge_methods.novel_algorithms.warp
import mergekit.merge_methods.novel_algorithms.sigma
