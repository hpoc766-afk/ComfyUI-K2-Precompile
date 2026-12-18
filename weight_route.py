"""Model-local INT4 identities. Never retain a device tensor or an adapter."""
from dataclasses import dataclass
from comfy import lora, model_management as mm, utils
from comfy.model_patcher import LowVramPatch
from comfy_kitchen.tensor import QuantizedTensor


def identity(w):
    if isinstance(w, QuantizedTensor):
        p = w.params
        return (tuple(w.shape), w.layout_cls, p.linear_dtype, p.convrot_groupsize,
                p.quant_group_size, p.transposed)


@dataclass(frozen=True)
class WeightRoute:
    name: str
    spec: tuple

    def check(self, weight):
        if identity(weight) != self.spec:
            raise RuntimeError(f'{self.name}: INT4 weight format or shape changed')

    def bind(self, module, changes):
        self.check(module.weight)
        funcs = module.weight_function
        if not funcs:
            return
        if len(funcs) != 1 or type(funcs[0]) is not LowVramPatch or module.bias_function:
            return  # leave third-party hooks untouched
        patch = funcs[0]
        if not ('.' + patch.key).endswith('.' + self.name + '.weight'):
            raise RuntimeError(f'{self.name}: unexpected patch {patch.key}')
        seed = utils.string_to_seed(patch.key)

        def cast(x, compute_dtype=None, want_requant=False, weight_only_quant=False):
            # Mirror ModelPatcher.patch_weight_to_device without replacing the CPU
            # parameter. The ordinary hot LoRA wrappers still run outside this call.
            w = mm.cast_to_device(module.weight, x.device, mm.lora_compute_dtype(x.device), copy=True)
            w = module.convert_weight(w, inplace=True)
            patches = patch.prepared_patches if patch.prepared_patches is not None else patch.patches[patch.key]
            w = lora.calculate_weight(patches, w, patch.key)
            w = module.set_weight(w, seed=seed, return_weight=True)
            self.check(w)
            bias = module.bias
            if bias is not None:
                bias = mm.cast_to_device(bias, x.device, x.dtype)
            return module._forward(x, w, bias)

        field = 'forward_comfy_cast_weights'
        changes.append((module, field, getattr(module, field), field in module.__dict__))
        module.forward_comfy_cast_weights = cast


def routes(owner):
    return {name: WeightRoute(name, identity(m.weight)) for name, m in owner.named_modules()
            if getattr(m, 'quant_format', None) == 'convrot_w4a4'
            and isinstance(m.weight, QuantizedTensor) and m.weight.params.linear_dtype == 'int4'
            and not m._full_precision_mm and not getattr(m, 'comfy_force_cast_weights', False)}
