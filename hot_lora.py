# SPDX-License-Identifier: GPL-3.0-only
import functools
import logging

import torch

import comfy.lora
import comfy.lora_convert
import comfy.sd
from comfy.ldm.krea2.model import SingleStreamDiT
from contextvars import ContextVar
from comfy.patcher_extension import PatcherInjection, CallbacksMP, WrappersMP
from comfy.weight_adapter import LoRAAdapter
from comfy.weight_adapter.bypass import BypassForwardHook


_ENABLED = "k2_hot_lora_enabled"
_HOOKS = "k2_hot_lora_hooks"
_INJECTION = "k2_hot_lora"


_sampling = ContextVar('k2_sampling_patcher', default=None)


def _sample(executor, *args, **kwargs):
    guider = executor.class_obj
    patcher = guider.model_patcher
    # The outer wrapper has already been dispatched. Do not advertise it as
    # a transformer extension: that would disable the local attention path.
    options = guider.model_options['transformer_options']
    wrappers = options['wrappers']
    if wrappers == {WrappersMP.OUTER_SAMPLE: {_INJECTION: [_sample]}}:
        options['wrappers'] = {}
    token = _sampling.set(patcher)
    try:
        return executor(*args, **kwargs)
    finally:
        options['wrappers'] = wrappers
        _sampling.reset(token)
        if not patcher.is_injected:
            _detach(patcher, True)


def _detach(patcher, unpatch_all):
    # Comfy may detach(False) even when reloading the very same patcher.
    if not unpatch_all and patcher is _sampling.get():
        return
    for hook in patcher.get_attachment(_HOOKS) or ():
        if hook.original_forward is None:
            hook.release_weights()


# BF16 reductions selected by cuBLAS depend on row count. Intervals checked
# by test/row_gemm.py apply only to this configuration, not all Ada GPUs.
_DOWN_RANGES = {6144: ((1056, 7008), (7328, 8192)), 16384: ((2080, 4640), (4672, 8192))}


@functools.lru_cache(maxsize=8)
def _tested_down_device(device):
    props = torch.cuda.get_device_properties(device)
    return (torch.__version__ == '2.9.1+cu130' and props.multi_processor_count == 24
            and props.name == 'NVIDIA GeForce RTX 4060 Laptop GPU')


def _needs_bucket(x, down, capacity):
    rows = x.shape[1]
    if rows >= capacity:
        return False
    return not (x.dtype == torch.bfloat16 and down.shape[0] == 32 and down.is_contiguous()
                and x.is_contiguous() and _tested_down_device(x.device)
                and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                and torch.backends.cuda.preferred_blas_library() == torch._C._BlasBackend.Cublas
                and not torch.are_deterministic_algorithms_enabled()
                and capacity % 32 == rows % 32 == 0
                and any(lo <= rows <= capacity <= hi for lo, hi in _DOWN_RANGES.get(x.shape[-1], ())))


def _bucket_down(x, down, capacity):
    if not _needs_bucket(x, down, capacity):
        return torch.nn.functional.linear(x, down)
    # A bucket-backed SwiGLU prefix has a zero tail. Reuse the same allocation
    # for all adapters, while the base INT4 projection sees only the prefix.
    size = capacity * x.shape[2]
    if (x.stride() == (size, x.shape[2], 1) and x.storage_offset() == 0
            and x.untyped_storage().nbytes() == size * x.element_size()):
        full = x.as_strided((1, capacity, x.shape[2]), x.stride())
    else:
        full = torch.nn.functional.pad(x, (0, 0, 0, capacity - x.shape[1]))
    return torch.nn.functional.linear(full, down)[:, :x.shape[1]]


class HotLoRAHook(BypassForwardHook):
    bucket_rows = 0

    def __init__(self, module, adapter, multiplier):
        super().__init__(module, adapter, multiplier=multiplier)
        self.cpu_weights = tuple(w.cpu() if torch.is_tensor(w) else w for w in adapter.weights)

        self.rotated_down = None

    def release_weights(self):
        self.rotated_down = None
        self.adapter.weights = self.cpu_weights

    def _bypass_forward(self, x, *args, **kwargs):
        if self.adapter.multiplier == 0:
            return self.original_forward(x, *args, **kwargs)
        if self.can_add(x):
            return self.add_to(x, self.original_forward(x, *args, **kwargs))
        return super()._bypass_forward(x, *args, **kwargs)

    def can_add(self, x):
        from comfy import model_management as mm
        adapter = self.adapter
        return (type(adapter) is LoRAAdapter and x.is_cuda
                and not torch.is_grad_enabled() and not mm.in_training
                and getattr(adapter.h, '__func__', None) is LoRAAdapter.h
                and getattr(adapter.g, '__func__', None) is LoRAAdapter.g
                and not getattr(adapter, 'is_conv', False)
                and len(adapter.weights) == 6
                and all(v is None for v in adapter.weights[3:])
                and adapter.weights[0].ndim == adapter.weights[1].ndim == 2)

    def add_to(self, x, base, packed=None):
        from .fallback_compile import scale_add
        from .lora_up_epilogue import try_up_scale_add
        adapter = self.adapter
        if adapter.multiplier == 0:
            return base
        up, down, alpha = adapter.weights[:3]
        scale = (alpha / down.shape[0] if alpha is not None else 1.0) * adapter.multiplier
        if packed is None:
            down = down.to(dtype=x.dtype)
            if self.bucket_rows and x.ndim == 3 and x.shape[0] == 1:
                hidden = _bucket_down(x, down, self.bucket_rows)
            else:
                hidden = torch.nn.functional.linear(x, down)
        else:
            from .packed_down import packed_down
            hidden = packed_down(self, down, packed, x)
        up = up.to(dtype=x.dtype)
        out = try_up_scale_add(hidden, up, base, scale)
        if out is None:
            # Without the fused Up, preserve the original GEMM shape too.
            if self.bucket_rows and hidden.ndim == 3 and hidden.shape[1] < self.bucket_rows:
                full = torch.nn.functional.pad(hidden, (0, 0, 0, self.bucket_rows - hidden.shape[1]))
                delta = torch.nn.functional.linear(full, up)[:, :hidden.shape[1]]
            else:
                delta = torch.nn.functional.linear(hidden, up)
            out = scale_add(base, delta, scale)
        return adapter.g(out)


class HotLoRAGroup:
    def __init__(self, hooks):
        self.hooks = tuple(hooks)

    def inject(self, patcher):
        active = []
        try:
            for hook in self.hooks:
                hook.inject()
                active.append(hook)
        except Exception:
            for hook in reversed(active):
                self.release(hook)
            raise

    @staticmethod
    def release(hook):
        hook.eject()
        hook.release_weights()

    def eject(self, patcher):
        for hook in reversed(self.hooks):
            hook.eject()


def linear_target(model, key, adapter):
    if not isinstance(key, str) or not key.startswith("diffusion_model.") or not key.endswith(".weight"):
        return None
    if not isinstance(adapter, LoRAAdapter):
        return None
    up, down, alpha, mid, dora, reshape = adapter.weights
    if mid is not None or dora is not None or reshape is not None:
        return None
    try:
        target = model.model.get_submodule(key[:-len(".weight")])
    except AttributeError as error:
        raise ValueError(f"K2 LoRA key 不存在：{key}") from error
    if not hasattr(target, "in_features") or not hasattr(target, "out_features"):
        return None
    # Logical features remain valid even when INT4 storage packs the weight axes.
    if (up.ndim != 2 or down.ndim != 2 or down.shape[0] <= 0
            or up.shape[1] != down.shape[0]
            or down.shape[1] != target.in_features
            or up.shape[0] != target.out_features):
        raise ValueError(
            f"K2 LoRA A/B 维度不匹配：{key}；up={tuple(up.shape)}，"
            f"down={tuple(down.shape)}，层={target.in_features}→{target.out_features}"
        )
    return target


def load_hot_lora(model, clip, lora, strength_model, strength_clip, lora_metadata, original):
    if not isinstance(model.get_model_object("diffusion_model"), SingleStreamDiT):
        raise ValueError("LoRA 热拔插只适用于 Krea2 模型。")
    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    model_targets = set(key_map.values())
    if clip is not None:
        key_map = comfy.lora.model_lora_keys_clip(clip.cond_stage_model, key_map)
    converted = comfy.lora_convert.convert_lora(lora)
    try:
        loaded = comfy.lora.load_lora(converted, key_map)
    except KeyError as error:
        raise ValueError(f"K2 LoRA 缺少配对权重：{error}") from error
    if not loaded:
        raise ValueError("LoRA 没有匹配当前 K2 模型或文本编码器的 key。")

    hooks = []
    regular = {}
    accepted = set()
    ranks = set()
    for key, adapter in loaded.items():
        target = linear_target(model, key, adapter)
        if target is None:
            regular[key] = adapter
        else:
            accepted.add(key)
            ranks.add(adapter.weights[1].shape[0])
            hooks.append(HotLoRAHook(target, adapter, multiplier=strength_model))

    if not accepted:
        return original(model, clip, lora, strength_model, strength_clip, lora_metadata=lora_metadata)

    result = model.clone()
    # Do not touch patches_uuid for a pure bypass LoRA: base weights stay shared.
    model_keys = set(accepted)
    regular_model = {key: value for key, value in regular.items() if key in model_targets}
    if regular_model and strength_model != 0:
        model_keys.update(result.add_patches(regular_model, strength_model))
    if hooks:
        group = HotLoRAGroup(tuple(model.get_attachment(_HOOKS) or ()) + tuple(hooks))
        if not model.get_attachment(_HOOKS):
            result.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, _INJECTION, _sample)
            result.add_callback(CallbacksMP.ON_DETACH, _detach)
        result.set_attachments(_HOOKS, group.hooks)
        result.set_injections(_INJECTION, [PatcherInjection(group.inject, group.eject)])
    if lora_metadata:
        result.set_attachments("lora_metadata", lora_metadata)

    clip_keys = set()
    new_clip = None
    if clip is not None:
        new_clip = clip.clone()
        clip_keys.update(new_clip.add_patches(loaded, strength_clip))
        if lora_metadata:
            new_clip.patcher.set_attachments("lora_metadata", lora_metadata)
    for key in loaded:
        if key not in model_keys and key not in clip_keys:
            logging.warning("NOT LOADED %s", key)
    logging.info("K2 hot LoRA: %d linear hooks, ranks=%s", len(hooks), sorted(ranks))
    return result, new_clip


def install_lora_hook():
    original = comfy.sd.load_lora_for_models
    if getattr(original, "_k2_hot_lora_hook", False):
        return

    @functools.wraps(original)
    def load(model, clip, lora, strength_model, strength_clip, lora_metadata=None):
        if model is None or not model.get_attachment(_ENABLED):
            return original(model, clip, lora, strength_model, strength_clip, lora_metadata=lora_metadata)
        return load_hot_lora(model, clip, lora, strength_model, strength_clip, lora_metadata, original)

    load._k2_hot_lora_hook = True
    comfy.sd.load_lora_for_models = load


def enable_hot_lora(model):
    if not isinstance(model.get_model_object("diffusion_model"), SingleStreamDiT):
        raise ValueError("LoRA 热拔插只适用于 Krea2 模型。")
    install_lora_hook()
    result = model.clone()
    result.set_attachments(_ENABLED, True)
    return result
