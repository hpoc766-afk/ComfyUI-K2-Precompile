# SPDX-License-Identifier: GPL-3.0-only
"""Reversible Krea2 module-local fusion; Comfy owns every projection and weight.

No model-level compiler, native registry, saved forward binding, weight cache,
allocator or sampler lives here. Projection views resolve the live module call,
including HotLoRA bypass chains and Comfy's regular LoKr cast/requant patches.
"""
from contextlib import nullcontext
import functools
import logging

import torch
import torch.nn.functional as F
from comfy.ldm.krea2 import model as krea


log = logging.getLogger(__name__)


def _hooks(module):
    return bool(module._forward_hooks or module._forward_pre_hooks)


def _plain(module, method):
    return getattr(module.forward, '__func__', None) is method and not _hooks(module)


def _inference(x):
    from comfy import model_management as mm
    return x.is_cuda and not torch.is_grad_enabled() and not mm.in_training


class ProjectionView:
    """The existing projection helper needs metadata, not a saved bound forward."""
    def __init__(self, module):
        self.module = module
        self.forward_stats = {}

    def native_forward(self):
        # Never substitute module.forward: the current adapter chain owns it.
        return nullcontext()


def _projections(x, modules, fused):
    if not fused or not _inference(x):
        return [module(x) for module in modules]
    from .projection_fusion import project
    quantized = {}  # Same-call only; project clears it after custom/hooked calls.
    return [project(ProjectionView(module), x, quantized)[0] for module in modules]


def _norm_mod(module, x, scale, shift, fused):
    if fused and _inference(x) and _plain(module, krea.RMSNorm.forward):
        from .forward_kernels import norm_mod
        result = norm_mod(x, module.scale, module.eps, scale, shift)
        if result is not None:
            return result
    return (1 + scale) * module(x) + shift


def _residual(x, gate, value, fused):
    if fused and _inference(value):
        from .forward_kernels import gated_residual
        result = gated_residual(x, gate, value)
        if result is not None:
            return result
    return x + gate * value


class LocalCall:
    def __init__(self, module, original, *, fused=True):
        self.module = module
        self.original = original
        self.fused = bool(fused)
        functools.update_wrapper(self, original)

    def supported(self, x):
        # Instance hooks on this boundary still see the normal module call;
        # use the original body if its hooks/semantics are extended.
        return _inference(x) and not self.module.training and not _hooks(self.module)


class JointAttention(LocalCall):
    """B boundary: QKV/gate -> QK norm/RoPE -> FA/gate -> output projection.

    This is a local dataflow, not one mega-kernel. QKV and wo keep the live
    module/cast interface. No joint packed-GEMM or native plan is required.
    """
    def __call__(self, x, freqs=None, mask=None, transformer_options=None):
        options = {} if transformer_options is None else transformer_options
        patches = options.get('patches', {})
        if (not self.supported(x) or x.dtype not in (torch.float16, torch.bfloat16)
                or x.ndim != 3 or self.module.headdim not in (32, 64, 128, 256)
                or self.module.kvheads <= 0 or self.module.heads % self.module.kvheads
                or options.get('patches_replace')
                or options.get('optimized_attention_override') or options.get('wrappers')
                or ('block_index' in options and
                    (patches.get('attn1_patch') or patches.get('attn1_output_patch')))):
            return self.original(x, freqs, mask, transformer_options=options)
        module = self.module
        q, k, v, gate = _projections(x, (module.wq, module.wk, module.wv, module.gate), self.fused)
        pair = None
        norms = module.qknorm
        if (self.fused and freqs is not None and _plain(norms, krea.QKNorm.forward)
                and _plain(norms.qnorm, krea.RMSNorm.forward)
                and _plain(norms.knorm, krea.RMSNorm.forward)):
            from .forward_kernels import qk_post
            pair = qk_post(q, k, norms.qnorm.scale, norms.knorm.scale, freqs,
                           norms.qnorm.eps, norms.knorm.eps, module.heads, module.kvheads)
        if pair is not None:
            q, k = pair
            q = q.view(*x.shape[:2], module.heads, module.headdim).transpose(1, 2)
            k = k.view(*x.shape[:2], module.kvheads, module.headdim).transpose(1, 2)
        else:
            q = q.reshape(*x.shape[:2], module.heads, module.headdim).transpose(1, 2)
            k = k.reshape(*x.shape[:2], module.kvheads, module.headdim).transpose(1, 2)
            q, k = norms(q, k)
            if freqs is not None:
                q, k = krea.apply_rope(q, k, freqs)
        v = v.reshape(*x.shape[:2], module.kvheads, module.headdim).transpose(1, 2)
        from .KohakuKernelRouter.attention import attention
        # Use the installed ATen sigmoid and round its output before FA's
        # multiply; do not substitute the FA kernel's approximate sigmoid.
        rounded_gate = torch.sigmoid(gate)
        out = attention(q, k, v, mask, rounded_gate, True)
        return module.wo(out)  # Includes current bypass chain and regular patches.


def _pure_projection(module):
    """Only installed native projections plus known ordinary LoRA bypasses.

    This permits moving pure SiLU past the up projection, not moving or replacing
    either projection call. Arbitrary hooks/callables retain the original MLP.
    """
    from comfy.weight_adapter.bypass import BypassForwardHook
    from comfy.weight_adapter.lora import LoRAAdapter
    from .hot_lora import HotLoRAHook
    from .int4_epilogue import _native_projection_methods
    if (_hooks(module) or getattr(module, 'weight_function', ())
            or getattr(module, 'bias_function', ())
            or getattr(module, '_full_precision_mm', False)):
        return False
    original = module.forward
    seen = set()
    while type(getattr(original, '__self__', None)) in (HotLoRAHook, BypassForwardHook):
        hook = original.__self__
        if id(hook) in seen or hook.module is not module:
            return False
        seen.add(id(hook))
        if (getattr(original, '__func__', None) is not type(hook)._bypass_forward
                or type(hook.adapter) is not LoRAAdapter
                or getattr(hook.adapter, 'is_conv', False)
                or len(hook.adapter.weights) != 6
                or any(value is not None for value in hook.adapter.weights[3:])):
            return False
        original = hook.original_forward
    if getattr(original, '__self__', None) is not module:
        return False
    for name, code, globals_, defaults, kwdefaults in _native_projection_methods():
        method = original if name == 'forward' else getattr(module, name, None)
        fn = getattr(method, '__func__', None)
        if (getattr(method, '__self__', None) is not module or fn is None
                or fn.__code__ is not code or fn.__globals__ is not globals_
                or fn.__closure__ is not None or fn.__defaults__ != defaults
                or fn.__kwdefaults__ != kwdefaults):
            return False
    return True


class LocalMLP(LocalCall):
    def __call__(self, x):
        if not self.supported(x):
            return self.original(x)
        module = self.module
        if self.fused and all(_pure_projection(m) for m in (module.gate, module.up, module.down)):
            # These exact implementations cannot mutate/alias x. SiLU may cross
            # the pure up call; GPU kernel explicitly rounds SiLU before mul.
            # Both projection calls still include their actual LoRA/LoKr work.
            gate = module.gate(x)
            up = module.up(x)
            from .forward_kernels import activate_mul
            hidden = activate_mul(gate, up, 'silu')
            if hidden is None:
                hidden = F.silu(gate) * up
            return module.down(hidden)
        # Unknown extensions preserve the installed order and alias semantics.
        return self.original(x)


class LocalBlock(LocalCall):
    def __call__(self, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options=None):
        options = {} if transformer_options is None else transformer_options
        if not self.supported(x) or timestep_zero_index is not None:
            return self.original(x, vec, freqs, mask, timestep_zero_index=timestep_zero_index,
                                 transformer_options=options)
        module = self.module
        ps, ph, pg, ss, sh, sg = module.mod(vec)
        pre = _norm_mod(module.prenorm, x, ps, ph, self.fused)
        value = module.attn(pre, freqs, mask, transformer_options=options)
        x = _residual(x, pg, value, self.fused)
        post = _norm_mod(module.postnorm, x, ss, sh, self.fused)
        return _residual(x, sg, module.mlp(post), self.fused)


class LocalLast(LocalCall):
    def __call__(self, x, tvec):
        if not self.supported(x):
            return self.original(x, tvec)
        scale, shift = self.module.modulation(tvec)
        return self.module.linear(_norm_mod(self.module.norm, x, scale, shift, self.fused))


def patch_local_fusion(model, *, fused=True):
    if not fused:
        return model.clone()
    owner = model.get_model_object('diffusion_model')
    if not isinstance(owner, krea.SingleStreamDiT):
        raise ValueError('K2 local fusion requires a Krea2 SingleStreamDiT')
    result = model.clone()
    counts = {}
    supported = ((krea.Attention, JointAttention), (krea.SwiGLU, LocalMLP),
                 (krea.SingleStreamBlock, LocalBlock), (krea.LastLayer, LocalLast))
    for name, module in owner.named_modules():
        for cls, wrapper in supported:
            if not isinstance(module, cls):
                continue
            path = 'diffusion_model.' + name + '.forward'
            original = model.get_model_object(path)
            if isinstance(original, LocalCall):
                original = original.original
            # Fail open to the actual custom method, never bypass its semantics.
            if getattr(original, '__func__', None) is not cls.forward:
                continue
            result.add_object_patch(path, wrapper(module, original, fused=fused))
            counts[wrapper.__name__] = counts.get(wrapper.__name__, 0) + 1
            break
    log.info('[K2 local fusion] module-local attention B/FFN installed %s; fused=%s; '
             'Comfy retains weights, adapters, offload and sampling; no fullgraph', counts, fused)
    return result
