# SPDX-License-Identifier: GPL-3.0-only
"""Local compiled programs, indexed by code, environment and exact input layout.

Programs contain no model weights. The caller supplies every live tensor and
owns the bindings used by opaque managed operators. Artifacts are trusted local
Torch cache files, not a portable or sandboxed model format.
"""
from collections import OrderedDict
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

import torch
from torch.fx.experimental.symbolic_shapes import ShapeEnv

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
FORMAT = 2


def layout(tensor):
    return [str(tensor.dtype), str(tensor.device), list(tensor.shape), list(tensor.stride()),
            tensor.storage_offset(), tensor.requires_grad]


def pack(value, tensors, path=()):
    if isinstance(value, torch.Tensor):
        index = len(tensors)
        tensors.append(value)
        return ['tensor', index, layout(value)]
    if value is None or type(value) in (bool, int, float, str):
        return [type(value).__name__, value]
    if type(value) in (tuple, list):
        return [type(value).__name__, [pack(item, tensors, path+(index,)) for index, item in enumerate(value)]]
    if isinstance(value, dict):
        return ['dict', [[pack(key, tensors, path+('key',)), pack(item, tensors, path+(str(key),))]
                         for key, item in value.items()]]
    raise ValueError('K2 program input is not serializable at ' + str(path) + ': ' + type(value).__qualname__)


def aliases(tensors):
    objects, storages = {}, {}
    return [[objects.setdefault(id(tensor), len(objects)),
             storages.setdefault(tensor.untyped_storage()._cdata, len(storages))]
            for tensor in tensors]


def unpack(spec, tensors):
    kind, value = spec[:2]
    if kind == 'tensor':
        return tensors[value]
    if kind == 'tuple':
        return tuple(unpack(item, tensors) for item in value)
    if kind == 'list':
        return [unpack(item, tensors) for item in value]
    if kind == 'dict':
        return {unpack(key, tensors): unpack(item, tensors) for key, item in value}
    return value


def environment(device):
    sources = {}
    # Own implementation and the model/cast/adapter code used by managed ops.
    paths = list(ROOT.glob('*.py')) + list((ROOT/'KohakuKernelRouter').glob('*.py'))
    import comfy.ops
    import comfy.ldm.krea2.model
    import comfy.weight_adapter.bypass
    paths += [Path(module.__file__) for module in
              (comfy.ops, comfy.ldm.krea2.model, comfy.weight_adapter.bypass)]
    for path in paths:
        if path.name != 'memory.md':
            sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    capability = torch.cuda.get_device_capability(device) if device.type == 'cuda' else None
    return {'format': FORMAT, 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'python': sys.implementation.cache_tag, 'platform': sys.platform,
            'capability': capability, 'sources': sources}


def toolchain():
    if os.name == 'nt' and shutil.which('cl') is None:
        from setuptools._distutils._msvccompiler import _get_vc_env
        env = _get_vc_env('x64')
        for name in ('path', 'include', 'lib', 'libpath'):
            if name in env:
                os.environ[name.upper()] = env[name]


class GraphHub:
    def __init__(self, identity, root=None, capacity=8):
        self.identity = identity
        self.root = Path(root or os.environ.get('K2_GRAPH_HUB_DIR', ROOT/'.kernel-build/graph-hub'))
        self.capacity = capacity
        self.programs = OrderedDict()
        self.compiles = self.loads = self.hits = 0
        self.events = []
        self.guard_env = ShapeEnv()

    def _guard_variant(self, spec, inputs, capture):
        if 'shape_variant' in spec:
            raise RuntimeError('K2 saved program rejected its exact input shape guards')
        log.info('[K2 hub] symbolic shape guard miss; selecting another variant')
        return self.run(dict(spec, shape_variant=[layout(tensor) for tensor in inputs]), inputs, capture)

    def run(self, spec, inputs, capture):
        signature = {'environment': self.identity, 'call': spec}
        # JSON round-trip gives tuples the same representation when loaded.
        text = json.dumps(signature, sort_keys=True, separators=(',', ':'), allow_nan=False)
        signature = json.loads(text)
        key = hashlib.sha256(text.encode()).hexdigest()[:32]
        entry = self.programs.pop(key, None)
        if entry is not None:
            artifact, guards = entry
            self.programs[key] = entry
            if guards and not self.guard_env.evaluate_guards_expression(guards, inputs):
                return self._guard_variant(spec, inputs, capture)
            self.hits += 1
        else:
            from torch._inductor.standalone_compile import CompiledArtifact, standalone_compile
            toolchain()
            folder = self.root/key
            program = folder/'program.bin'
            manifest = folder/'manifest.json'
            start = time.perf_counter()
            if manifest.is_file() and program.is_file():
                saved = json.loads(manifest.read_text(encoding='utf-8'))
                if saved['signature'] != signature or saved['sha256'] != hashlib.sha256(program.read_bytes()).hexdigest():
                    raise RuntimeError('K2 graph artifact compatibility/integrity mismatch: ' + key)
                guards = saved.get('guards')
                if guards and not self.guard_env.evaluate_guards_expression(guards, inputs):
                    return self._guard_variant(spec, inputs, capture)
                artifact = CompiledArtifact.load(path=str(program), format='binary')
                self.loads += 1
                action = 'load'
            else:
                gm, examples, shape_env = capture(inputs)
                constants = [node for node in gm.graph.nodes if node.op == 'get_attr']
                if constants:
                    details = [(node.target, tuple(getattr(gm, node.target).shape),
                                str(getattr(gm, node.target).dtype),
                                [str(user) + ':' + str(user.target) for user in node.users])
                               for node in constants]
                    raise RuntimeError('K2 managed graph captured static tensors: ' + str(details))
                if sum(node.op == 'placeholder' for node in gm.graph.nodes) != len(inputs):
                    raise RuntimeError('K2 graph lost its explicit runtime input mapping')
                from .fa_routing import lower_attention
                lower_attention(gm)
                import torch._functorch.config as aot_config
                with aot_config.patch(strict_autograd_cache=True):
                    artifact = standalone_compile(gm, examples,
                        dynamic_shapes='from_graph' if shape_env is not None else 'from_example_inputs',
                        options={'config_patches': {'triton.cudagraphs': False,
                            'emulate_precision_casts': True, 'max_fusion_size': 1,
                            'epilogue_fusion': False, 'pattern_matcher': False}})
                guards = (shape_env.produce_guards_expression(examples, ignore_static=True)
                          if shape_env is not None else None)
                if guards and not self.guard_env.evaluate_guards_expression(guards, inputs):
                    raise RuntimeError('K2 captured shape guards reject the capture input')
                self.compiles += 1
                action = 'compile'
                self.root.mkdir(parents=True, exist_ok=True)
                temporary = self.root/(key+'.tmp-'+uuid.uuid4().hex)
                temporary.mkdir()
                try:
                    artifact.save(path=str(temporary/'program.bin'), format='binary')
                    saved = {'signature': signature, 'guards':guards,
                             'sha256': hashlib.sha256((temporary/'program.bin').read_bytes()).hexdigest()}
                    (temporary/'manifest.json').write_text(json.dumps(saved, indent=1), encoding='utf-8')
                    if not folder.exists():
                        temporary.rename(folder)
                finally:
                    shutil.rmtree(temporary, ignore_errors=True)
            event = {'action': action, 'key': key, 'seconds': time.perf_counter()-start,
                     'bytes': program.stat().st_size, 'inputs': len(inputs)}
            self.events.append(event)
            log.info('[K2 hub] %s %s %.3fs %d bytes', action, key, event['seconds'], event['bytes'])
        self.programs[key] = (artifact, guards)
        while len(self.programs) > self.capacity:
            self.programs.popitem(last=False)
        return artifact(*inputs)
