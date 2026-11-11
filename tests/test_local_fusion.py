# SPDX-License-Identifier: GPL-3.0-only
"""Standard-library contracts; no installed torch, Comfy, model or GPU imports."""
import ast
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class LocalFusionContracts(unittest.TestCase):
    def load_local(self):
        name = '_local_fusion_contract'
        spec = importlib.util.spec_from_file_location(name, ROOT/'local_fusion.py')
        module = importlib.util.module_from_spec(spec)
        classes = {n: type(n, (), {'forward': lambda self, *a, **kw: None})
                   for n in ('SingleStreamDiT', 'Attention', 'SwiGLU', 'SingleStreamBlock',
                             'LastLayer', 'RMSNorm', 'QKNorm')}
        fake_torch = types.ModuleType('torch')
        fake_torch.__path__ = []
        fake_nn = types.ModuleType('torch.nn')
        fake_nn.__path__ = []
        fake_f = types.ModuleType('torch.nn.functional')
        fake_nn.functional = fake_f
        fake_torch.nn = fake_nn
        comfy = types.ModuleType('comfy'); comfy.__path__ = []
        ldm = types.ModuleType('comfy.ldm'); ldm.__path__ = []
        krea_pkg = types.ModuleType('comfy.ldm.krea2'); krea_pkg.__path__ = []
        krea = types.ModuleType('comfy.ldm.krea2.model')
        vars(krea).update(classes)
        krea_pkg.model = krea
        stubs = {'torch': fake_torch, 'torch.nn': fake_nn, 'torch.nn.functional': fake_f,
                 'comfy': comfy, 'comfy.ldm': ldm, 'comfy.ldm.krea2': krea_pkg,
                 'comfy.ldm.krea2.model': krea}
        with patch.dict(sys.modules, stubs):
            spec.loader.exec_module(module)
        return module, classes

    def test_fusion_disabled_only_clones(self):
        module, _ = self.load_local()
        model = Mock()
        result = module.patch_local_fusion(model, fused=False)
        self.assertIs(result, model.clone.return_value)
        model.clone.assert_called_once_with()
        model.get_model_object.assert_not_called()

    def test_only_supported_module_entries_are_object_patched(self):
        module, cls = self.load_local()
        owner = cls['SingleStreamDiT']()
        attn, mlp, block, last = (cls[n]() for n in
                                 ('Attention', 'SwiGLU', 'SingleStreamBlock', 'LastLayer'))
        custom = cls['Attention'](); custom.forward = lambda *a, **kw: 'custom'
        owner.named_modules = lambda: iter([('', owner), ('blocks.0', block),
            ('blocks.0.attn', attn), ('blocks.0.mlp', mlp), ('last', last), ('custom', custom)])
        objects = {'diffusion_model': owner}
        for n, m in owner.named_modules():
            if n:
                objects['diffusion_model.'+n+'.forward'] = m.forward
        clone = Mock()
        model = Mock(get_model_object=lambda key: objects[key], clone=lambda: clone)
        self.assertIs(module.patch_local_fusion(model), clone)
        paths = [c.args[0] for c in clone.add_object_patch.call_args_list]
        self.assertEqual(set(paths), {'diffusion_model.blocks.0.forward',
            'diffusion_model.blocks.0.attn.forward', 'diffusion_model.blocks.0.mlp.forward',
            'diffusion_model.last.forward'})
        self.assertNotIn('diffusion_model.forward', paths)
        self.assertNotIn('diffusion_model.custom.forward', paths)

    def test_attention_replacements_fall_back_before_any_projection(self):
        module, _ = self.load_local()
        original = Mock(return_value='original')
        attn = types.SimpleNamespace(headdim=128, kvheads=12, heads=48)
        call = module.JointAttention(attn, original)
        call.supported = lambda x: True
        x = types.SimpleNamespace(dtype='bf16', ndim=3)
        module.torch.float16, module.torch.bfloat16 = 'fp16', 'bf16'
        with patch.object(module, '_projections', side_effect=AssertionError('projected')):
            self.assertEqual(call(x, transformer_options={'patches_replace': {'x': object()}}),
                             'original')
        original.assert_called_once()

    def test_local_path_has_no_graph_runtime_dependency(self):
        for name in ('runtime.py', 'local_fusion.py'):
            tree = ast.parse((ROOT/name).read_text(encoding='utf-8'))
            imported = [n.module or '' for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
            self.assertFalse(any(any(old in item for old in
                ('managed_program', 'graph_hub', 'native_schedule', 'graph_ops', 'full_precompile'))
                for item in imported), imported)
            self.assertFalse(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == 'compile' for n in ast.walk(tree)))


if __name__ == '__main__':
    unittest.main()
