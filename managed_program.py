# SPDX-License-Identifier: GPL-3.0-only
"""Compile managed math while rebinding casts, LoRA and offload at each call."""
import inspect
import logging

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, StatelessSymbolicContext

from .graph_hub import GraphHub, aliases, environment, pack, unpack

log = logging.getLogger(__name__)


def call_options(kwargs):
    result = dict(kwargs)
    options = dict(result.get('transformer_options') or {})
    # UUIDs identify conditioning/patcher instances, not Krea2 math. They are
    # observable by callbacks, so only omit them when there are no callbacks.
    for name in ('patches', 'patches_replace', 'wrappers', 'optimized_attention_override'):
        if options.get(name):
            raise ValueError('K2 saved managed graph does not support transformer callback: ' + name)
    # HotLoRA detach is a patcher lifecycle event, never a DiT input.
    if options.get('callbacks'):
        from .hot_lora import _detach, CallbacksMP
        callbacks = options['callbacks']
        if set(callbacks) == {CallbacksMP.ON_DETACH} and all(
                fn is _detach for group in callbacks[CallbacksMP.ON_DETACH].values() for fn in group):
            options.pop('callbacks')
    # With callbacks excluded the DiT consumes timesteps, not the sampler schedule.
    options.pop('sample_sigmas', None)
    options.pop('uuids', None)
    options.pop('patches_uuid', None)
    result['transformer_options'] = options
    return result


class ManagedProgram:
    def __init__(self, original, bindings):
        self.original = original
        self.bindings = bindings
        self.hub = None
        self.signature = inspect.signature(original)

    def validate_traced_contract(self):
        """Reject unsupported Krea2 inline semantics before selecting a program.

        Opaque layer forwards (including hot LoRA) remain runtime bindings, not
        callable identities in the cache key. This is not a general model tracer.
        """
        from comfy.ldm.krea2 import model as krea
        from comfy.ldm.flux.layers import EmbedND
        owner = self.bindings.owner
        if not isinstance(owner, krea.SingleStreamDiT):
            return  # Small standalone managed-boundary callers have their own contract.
        from comfy import model_management
        from .full_precompile import FullGraphCall
        if torch.is_grad_enabled() or model_management.in_training:
            raise ValueError('K2 saved managed graph supports inference only')
        if (getattr(self.original, '__self__', None) is not owner
                or getattr(self.original, '__func__', None) is not krea.SingleStreamDiT.forward):
            raise ValueError('K2 managed graph requires the original DiT forward')
        inline = (krea.SingleStreamDiT, krea.Attention, krea.SwiGLU,
                  krea.SingleStreamBlock, krea.LastLayer, krea.QKNorm,
                  krea.TextFusionBlock, krea.TextFusionTransformer, torch.nn.Sequential)
        opaque = (krea.RMSNorm, EmbedND, krea.SimpleModulation,
                  krea.DoubleSharedModulation, torch.nn.GELU)
        for name, module in owner.named_modules():
            if ((hasattr(module, 'in_features') and hasattr(module, 'out_features')
                 and hasattr(module, 'weight')) or isinstance(module, opaque)):
                continue
            if module.training or module._forward_hooks or module._forward_pre_hooks:
                raise ValueError('K2 managed graph rejects training/inline hooks: ' + name)
            cls = next((cls for cls in inline if isinstance(module, cls)), None)
            if cls is None:
                # ModuleList and metadata-only modules are never called by DiT.
                if type(module).forward is not torch.nn.Module.forward:
                    raise ValueError('K2 managed graph has an unsupported inline module: ' + name)
                continue
            forward = module.forward
            if module is owner and isinstance(forward, FullGraphCall):
                forward = forward.original
            if (getattr(forward, '__self__', None) is not module
                    or getattr(forward, '__func__', None) is not cls.forward):
                raise ValueError('K2 managed graph rejects replaced inline forward: ' + name)
        for name in ('_forward', 'process_img', '_unpack_context'):
            method = getattr(owner, name)
            if (getattr(method, '__self__', None) is not owner
                    or getattr(method, '__func__', None) is not getattr(krea.SingleStreamDiT, name)):
                raise ValueError('K2 managed graph rejects replaced DiT helper: ' + name)

    def __call__(self, *args, **kwargs):
        self.validate_traced_contract()
        # Bind positional/keyword forms to one contract before computing keys.
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = dict(bound.arguments)
        extra = values.pop('kwargs', {})
        values.update(extra)
        values = call_options(values)
        if self.hub is None:
            x = values['x']
            self.hub = GraphHub(environment(x.device))
        with self.bindings.active(), self.bindings.program_scope() as entries:
            tensors = []
            tree = pack(values, tensors)
            count = len(tensors)
            dynamic_axes = {}
            x = values['x']
            if (self.bindings.prefill_tokens and x.ndim in (4, 5)
                    and min(x.shape[-2:]) >= 2
                    and x.stride() == torch.empty_like(x, device='meta', memory_format=torch.contiguous_format).stride()):
                image_index = next(i for i, tensor in enumerate(tensors) if tensor is x)
                dynamic_axes[image_index] = (x.ndim - 2, x.ndim - 1)
                # Only canonical contiguous strides scale with the image area.
                for key, item in tree[1]:
                    if key == ['str', 'x']:
                        shape, strides = item[2][2:4]
                        shape[-2:] = ['height', 'width']
                        area = x.shape[-2] * x.shape[-1]
                        for axis in range(x.ndim - 2):
                            strides[axis] = f'{strides[axis] // area}*height*width'
                        strides[-2] = 'width'
            dynamic_index = None
            context = values.get('context')
            if (isinstance(context, torch.Tensor) and context.ndim == 3
                    and context.is_contiguous() and context.shape[1] >= 2):
                dynamic_index = next(i for i, tensor in enumerate(tensors) if tensor is context)
                dynamic_axes[dynamic_index] = (1,)
                for key, item in tree[1]:
                    if key == ['str', 'context']:
                        item[2][2][1] = 'tokens'
                        item[2][3][0] = 'tokens*features'
            # Managed operators read base weights through live binding slots, not
            # state operands. Offloading those weights must not specialize FX.
            # Keep explicit operands for the optional graph-visible LoRA path.
            states = [list(entry.state) if entry.graph_lora_spec or not self.bindings.prefill_tokens
                      else [] for entry in entries]
            state_tree = pack(states, tensors)
            structure = []
            for name, module in self.bindings.owner.named_modules():
                config = {}
                for field in ('in_features', 'out_features', 'eps', 'heads', 'kvheads', 'dim',
                              'axes_dim', 'theta', 'patch', 'tdim', 'channels', 'txtdim', 'txtlayers',
                              'default_ref_method'):
                    value = getattr(module, field, None)
                    if value is None or isinstance(value, (bool, int, float, str, list, tuple)):
                        config[field] = value
                structure.append([name, type(module).__module__, type(module).__qualname__, config])
            spec = {'inputs': tree, 'states': state_tree, 'aliases': aliases(tensors), 'structure': structure,
                    'bindings': [[entry.kind, entry.width] for entry in entries],
                    'visible_lora': [list(entry.graph_lora_spec) for entry in entries],
                    'fuse': self.bindings.fuse_epilogue, 'joint': self.bindings.joint_kernels,
                    'prefill': self.bindings.prefill_tokens,
                    'prefix_attention': 2, 'bucket_layout': 3,
                    'skip_rows': ('_model_body' in self.bindings.adapters and
                                  self.bindings.adapters['_model_body'].keywords['skip_rows']),
                    'token_bucket': (int(context.shape[1])+255)//256 if dynamic_index is not None and not self.bindings.prefill_tokens else None}

            def capture(inputs):
                def forward(*flat):
                    for entry, state in zip(entries, unpack(state_tree, flat)):
                        entry.state = state
                    try:
                        return (self.original(**unpack(tree, flat)),)
                    finally:
                        for entry, state in zip(entries, states):
                            entry.state = state
                # Opaque operators resolve base storage and adapter
                # factors through the current binding at execution, never capture.
                # Fake propagation must not materialize the model.
                shape_env = None
                examples = inputs
                if dynamic_axes:
                    shape_env = ShapeEnv()
                    mode = FakeTensorMode(shape_env=shape_env)
                    examples = []
                    for index, tensor in enumerate(inputs):
                        if index in dynamic_axes:
                            sizes = [DimDynamic.STATIC] * tensor.ndim
                            for axis in dynamic_axes[index]:
                                sizes[axis] = DimDynamic.DYNAMIC
                            symbolic = StatelessSymbolicContext(dynamic_sizes=sizes)
                            fake = mode.from_tensor(tensor, symbolic_context=symbolic)
                        else:
                            fake = mode.from_tensor(tensor, static_shapes=True)
                        examples.append(fake)
                gm = make_fx(forward, tracing_mode='fake', _allow_non_fake_inputs=True)(*examples)
                # make_fx lifts torch.tensor(number) constructors. Re-express
                # literal scalar construction as an ATen factory; do not embed
                # model parameters/buffers or accept arbitrary constant tensors.
                owned = list(self.bindings.owner.parameters()) + list(self.bindings.owner.buffers())
                for node in list(gm.graph.nodes):
                    if node.op != 'get_attr':
                        continue
                    value = getattr(gm, node.target)
                    if (value.ndim != 0 or value.requires_grad
                            or any(torch._C._is_alias_of(value, tensor) for tensor in owned)
                            or any(str(user.target) != 'aten.lift_fresh_copy.default' for user in node.users)):
                        continue
                    with gm.graph.inserting_before(node):
                        literal = gm.graph.call_function(torch.ops.aten.scalar_tensor.default,
                            (value.item(),), {'dtype':value.dtype, 'device':value.device})
                        literal.meta = dict(node.meta)
                    node.replace_all_uses_with(literal)
                    gm.graph.erase_node(node)
                    delattr(gm, node.target)
                gm.recompile()
                if shape_env is not None:
                    for node in gm.graph.nodes:
                        if 'val' in node.meta:
                            node.meta['example_value'] = node.meta['val']
                log.info('[K2 managed] captured %d nodes; %d call tensors, %d state tensors',
                         len(list(gm.graph.nodes)), count, len(tensors)-count)
                return gm, examples, shape_env

            return self.hub.run(spec, tensors, capture)[0]
