# SPDX-License-Identifier: GPL-3.0-only
"""Activation-local ordinary LoRA plan; never cached on a shared Linear."""
import torch


def prepare_lora_chain(module, original):
    """Return (base forward, inner-to-outer factor/scale tuples), or no plan.

    Called only while bindings are activated. All-or-nothing: unknown hooks or
    semantics retain the complete original chain, not a partially stripped one.
    """
    from comfy.weight_adapter import LoRAAdapter
    from .hot_lora import HotLoRAHook
    from .int4_epilogue import _native_projection_methods, has_hooks
    if has_hooks(module) or module.training or torch.is_grad_enabled():
        return None
    chain, seen = [], set()
    method = original
    while type(getattr(method, '__self__', None)) is HotLoRAHook:
        hook = method.__self__
        adapter = hook.adapter
        if (id(hook) in seen or hook.module is not module
                or getattr(method, '__func__', None) is not HotLoRAHook._bypass_forward
                or type(adapter) is not LoRAAdapter
                or getattr(adapter.h, '__func__', None) is not LoRAAdapter.h
                or getattr(adapter.g, '__func__', None) is not LoRAAdapter.g
                or getattr(adapter, 'is_conv', False) or len(adapter.weights) != 6
                or any(v is not None for v in adapter.weights[3:])):
            return None
        seen.add(id(hook))
        # Preserve the existing zero-multiplier bypass, including NaN factors.
        if adapter.multiplier != 0:
            up, down, alpha = adapter.weights[:3]
            if (up.ndim != 2 or down.ndim != 2
                    or up.dtype != torch.bfloat16 or down.dtype != torch.bfloat16
                    or not up.is_cuda or up.device != down.device
                    or down.shape[0] not in (16, 32, 64, 128)
                    or up.shape != (module.out_features, down.shape[0])
                    or down.shape[1] != module.in_features
                    or type(adapter.multiplier) not in (int, float)
                    or (alpha is not None and type(alpha) not in (int, float))):
                return None
            scale = (alpha / down.shape[0] if alpha is not None else 1.0) * adapter.multiplier
            chain.append((up, down, float(scale)))
        method = hook.original_forward
    if not seen or not chain or getattr(method, '__self__', None) is not module:
        return None
    # Only the installed native, read-only projection implementation is split.
    for name, code, globals_, defaults, kwdefaults in _native_projection_methods():
        candidate = method if name == 'forward' else getattr(module, name, None)
        fn = getattr(candidate, '__func__', None)
        if (getattr(candidate, '__self__', None) is not module or fn is None
                or fn.__code__ is not code or fn.__globals__ is not globals_
                or fn.__closure__ is not None or fn.__defaults__ != defaults
                or fn.__kwdefaults__ != kwdefaults):
            return None
    return method, tuple(reversed(chain))
