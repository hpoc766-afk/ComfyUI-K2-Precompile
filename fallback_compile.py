# SPDX-License-Identifier: GPL-3.0-only
"""Small compiler boundaries: tensor arguments only, never modules or hooks.

Compilation errors deliberately propagate; there is no silent eager fallback.
"""
import functools

import torch


def _scale_add(base, value, scale):
    return base + value * scale


@functools.lru_cache(maxsize=1)
def _compiled_scale_add():
    # One wrapper for the process, not one wrapper per forward/adapter. Dynamo
    # specializes tensor metadata; no bound forward survives adapter eject.
    return torch.compile(_scale_add, fullgraph=True, dynamic=True,
                         options={"emulate_precision_casts": True})


def scale_add(base, value, scale):
    return _compiled_scale_add()(base, value, scale)
