# SPDX-License-Identifier: GPL-3.0-only
"""Legacy loader fields select reversible module-local Krea2 fusion."""
from .local_fusion import patch_local_fusion


def patch_krea2(model, prefill_tokens=0, compile_blocks=True, *, fuse_epilogue=False, hot_lora=False):
    # Keep saved workflow fields, without padding, fullgraph or sampler changes.
    # HotLoRA is installed by the loader separately and retains its old semantics.
    if prefill_tokens < 0:
        raise ValueError('prefill_tokens must be non-negative')
    return (patch_local_fusion(model, fused=fuse_epilogue)
            if compile_blocks else model.clone())
