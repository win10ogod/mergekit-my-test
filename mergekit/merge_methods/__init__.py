# Copyright (C) 2025 Arcee AI
# SPDX-License-Identifier: LGPL-3.0-only

import mergekit.merge_methods.multislerp
import mergekit.merge_methods.nearswap
import mergekit.merge_methods.sce
import mergekit.merge_methods.orchid
import mergekit.merge_methods.cats
import mergekit.merge_methods.gibbs_tilt
import mergekit.merge_methods.house
import mergekit.merge_methods.svd_csg
import mergekit.merge_methods.cem
import mergekit.merge_methods.bcem
import mergekit.merge_methods.ease
import mergekit.merge_methods.ceres
import mergekit.merge_methods.novel_algorithms
from mergekit.merge_methods.base import MergeMethod
from mergekit.merge_methods.generalized_task_arithmetic import (
    GeneralizedTaskArithmeticMerge,
)
from mergekit.merge_methods.registry import REGISTERED_MERGE_METHODS


def get(method: str) -> MergeMethod:
    if method in REGISTERED_MERGE_METHODS:
        return REGISTERED_MERGE_METHODS[method]
    raise RuntimeError(f"Unimplemented merge method {method}")


__all__ = [
    "MergeMethod",
    "get",
    "GeneralizedTaskArithmeticMerge",
    "REGISTERED_MERGE_METHODS",
]
