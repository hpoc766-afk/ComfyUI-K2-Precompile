# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in ordinary BF16 LoRA up GEMM with eager-compatible rounded epilogue.

No base weight access, adapter mutation or saved hook references. Unsupported
metadata returns None; kernel errors propagate. Enabled only by explicit opt-in
until the CUDA numerical contract has been validated for the selected workload.
"""
from collections import Counter
import logging
import os

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

STATS = Counter()


@triton.jit
def _lora_up_scale_add(H, U, Base, Out, M: tl.constexpr, N: tl.constexpr,
                       R: tl.constexpr, HS: tl.constexpr, US0: tl.constexpr,
                       US1: tl.constexpr, SCALE: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                       ADD_BASE: tl.constexpr = True):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ranks = tl.arange(0, BK)
    h = tl.load(H + rows[:, None] * HS + ranks[None, :],
                (rows[:, None] < M) & (ranks[None, :] < R), 0)
    u = tl.load(U + ranks[:, None] * US1 + cols[None, :] * US0,
                (ranks[:, None] < R) & (cols[None, :] < N), 0)
    acc = tl.dot(h, u, out_dtype=tl.float32)
    # Three separate rounding boundaries: GEMM output, scale, residual add.
    delta = acc.to(tl.bfloat16).to(tl.float32)
    scaled = (delta * SCALE).to(tl.bfloat16).to(tl.float32)
    offsets = rows[:, None] * N + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    if ADD_BASE:
        base = tl.load(Base + offsets, mask, 0).to(tl.float32)
        result = (base + scaled).to(tl.bfloat16)
    else:
        result = scaled.to(tl.bfloat16)
    tl.store(Out + offsets, result, mask)


@triton_op('k2_fullgraph::lora_up_scale_add', mutates_args=())
def up_scale_add_op(hidden: torch.Tensor, up: torch.Tensor,
                    base: torch.Tensor, scale: float) -> torch.Tensor:
    rank, width = up.shape[1], up.shape[0]
    rows = hidden.numel() // rank
    out = torch.empty_like(base)
    wrap_triton(_lora_up_scale_add)[(triton.cdiv(rows, 32), triton.cdiv(width, 64))](
        hidden, up, base, out, rows, width, rank, rank,
        up.stride(0), up.stride(1), scale, 32, 64, max(32, rank),
        num_warps=4, enable_fp_fusion=False)
    return out


@triton_op('k2_fullgraph::lora_up_scaled_delta', mutates_args=())
def up_scaled_delta_op(hidden: torch.Tensor, up: torch.Tensor,
                       scale: float) -> torch.Tensor:
    """No base dependency: graph may schedule this branch independently."""
    rank, width = up.shape[1], up.shape[0]
    rows = hidden.numel() // rank
    out = torch.empty((*hidden.shape[:-1], width), device=hidden.device, dtype=hidden.dtype)
    wrap_triton(_lora_up_scale_add)[(triton.cdiv(rows, 32), triton.cdiv(width, 64))](
        hidden, up, out, out, rows, width, rank, rank,
        up.stride(0), up.stride(1), scale, 32, 64, max(32, rank),
        ADD_BASE=False, num_warps=4, enable_fp_fusion=False)
    return out


def eligible(hidden, up, base, scale):
    return (type(scale) in (int, float)
            and hidden.dtype == up.dtype == base.dtype == torch.bfloat16
            and hidden.is_cuda and hidden.device == up.device == base.device
            and hidden.ndim >= 2 and up.ndim == 2 and base.ndim == hidden.ndim
            and hidden.is_contiguous() and base.is_contiguous()
            and hidden.shape[:-1] == base.shape[:-1]
            and hidden.shape[-1] == up.shape[1]
            and base.shape[-1] == up.shape[0]
            and hidden.shape[-1] in (16, 32, 64, 128)
            and hidden.numel() > 0 and base.numel() > 0
            and not torch.is_grad_enabled())


def up_scale_add(hidden, up, base, scale):
    """Explicit experimental entry; does not consult the production opt-in."""
    if not eligible(hidden, up, base, scale):
        STATS['unsupported'] += 1
        return None
    with torch.cuda.device(hidden.device):
        out = up_scale_add_op(hidden, up, base, float(scale))
    STATS['fused'] += 1
    if STATS['fused'] == 1:
        logging.info('[K2 LoRA up epilogue] first fused call; BF16 rank=%d width=%d rows=%d',
                     up.shape[1], up.shape[0], hidden.numel() // up.shape[1])
    return out


def try_up_scale_add(hidden, up, base, scale):
    if os.environ.get('K2_LORA_UP_EPILOGUE') != '1':
        return None
    return up_scale_add(hidden, up, base, scale)
