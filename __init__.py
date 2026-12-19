# SPDX-License-Identifier: GPL-3.0-only
import folder_paths
import nodes
from comfy.ldm.krea2.model import SingleStreamDiT

from .hot_lora import enable_hot_lora
from .runtime import patch_krea2
from .full_precompile import patch_krea2_fullgraph
from .token_counter import K2TokenCounter
from .precision import ACTIVATION_DTYPES, patch_activation_dtype


class K2PrecompileLoader:
    # Both historical IDs serialize these nine widgets by position.
    DEPRECATED = True

    @classmethod
    def INPUT_TYPES(cls):
        dit_files = folder_paths.get_filename_list("diffusion_models")
        text_files = folder_paths.get_filename_list("text_encoders")
        vae_files = nodes.VAELoader.vae_list(nodes.VAELoader)
        dit_default = "Krea2-Turbo-int4-ConvRot-ComfyUI.safetensors"
        text_default = "qwen3-vl-4b-heretic_fp8_e4m3fn.safetensors"
        vae_default = "qwen_image_vae.safetensors"
        return {
            "required": {
                "dit_name": (dit_files, {"default": dit_default} if dit_default in dit_files else {}),
                "text_encoder_name": (text_files, {"default": text_default} if text_default in text_files else {}),
                "vae_name": (vae_files, {"default": vae_default} if vae_default in vae_files else {}),
                "precompile": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "仅局部模式使用：与「融合前向算子」同时开启时启用局部融合。完整 DiT 预编译不依赖本开关。",
                }),
                "prefill_tokens": ("INT", {
                    "default": 5120, "min": 0, "max": 65536, "step": 1,
                    "tooltip": "完整 DiT 图的图文联合 Token 容量，含参考图。超出容量报错；仅局部融合时使用实际长度。",
                }),
            },
            "optional": {
                "hot_lora": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "保留普通线性LoRA可逆低秩旁路及原始hook；LoKr仍由Comfy权重补丁处理。",
                }),
                "full_precompile": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "编译完整 DiT 前向，自动启用图文预填充与图内融合。兼容的分辨率与文本长度可共用同一容量的图。不编译文本编码器、VAE 或采样器。",
                }),
                "fuse_epilogue": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "仅局部模式需同时开启precompile；完整图模式自动启用。融合RMSNorm/调制、QK后处理、门控残差及受支持MLP激活乘；LoRA投影保留原调用。",
                }),
                "activation_dtype": (list(ACTIVATION_DTYPES), {
                    "default": "auto",
                    "tooltip": "DiT激活精度：auto沿用ComfyUI；fp16/bf16独立选择激活精度，保留INT4、INT8、FP8等权重存储和量化计算。",
                }),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    RETURN_NAMES = ("模型", "文本编码器", "变分自编码器")
    FUNCTION = "load"
    CATEGORY = "Krea2"
    DESCRIPTION = "加载 Krea2 模型，支持完整 DiT 预编译、跨分辨率复用、填充跳过、LoRA 热插拔及局部融合。"
    EXPERIMENTAL = True

    def load(self, dit_name, text_encoder_name, vae_name, precompile, prefill_tokens, hot_lora=False, full_precompile=False, fuse_epilogue=False, activation_dtype="auto"):
        model, = nodes.UNETLoader().load_unet(dit_name, "default")
        if not isinstance(model.get_model_object("diffusion_model"), SingleStreamDiT):
            raise ValueError("DiT 文件不是 Krea2 模型，请选择 K2 主干权重。")
        model = patch_activation_dtype(model, activation_dtype)
        clip, = nodes.CLIPLoader().load_clip(text_encoder_name, type="krea2")
        vae, = nodes.VAELoader().load_vae(vae_name)
        if full_precompile:
            if prefill_tokens <= 0:
                raise ValueError('完整 DiT 预编译需要正数 prefill_tokens')
            model = patch_krea2_fullgraph(model, fuse_epilogue=True, prefill_tokens=prefill_tokens)
        elif precompile:
            model = patch_krea2(model, prefill_tokens, compile_blocks=True,
                                fuse_epilogue=fuse_epilogue, hot_lora=hot_lora)
        if hot_lora:
            model = enable_hot_lora(model)
        return model, clip, vae


class Krea2Loader(K2PrecompileLoader):
    DEPRECATED = False
    FUNCTION = "load_mode"
    RETURN_NAMES = ("MODEL", "CLIP", "VAE")
    DESCRIPTION = "Load Krea2, its text encoder and VAE. Choose full DiT compilation for repeated sampling."
    SEARCH_ALIASES = ["K2", "Kohaku", "K2 模型加载器", "K2 Precompile"]

    @classmethod
    def INPUT_TYPES(cls):
        legacy = super().INPUT_TYPES()
        files = legacy["required"]
        return {"required": {
            "dit_name": files["dit_name"],
            "text_encoder_name": files["text_encoder_name"],
            "vae_name": files["vae_name"],
            "execution_mode": (["Standard", "Local", "Full"], {
                "default": "Standard",
                "tooltip": "Standard: ComfyUI. Local: fuse individual operations. Full: compile and reuse the DiT graph.",
            }),
            "prefill_tokens": ("INT", {
                "default": 5120, "min": 1, "max": 65536, "step": 1,
                "tooltip": "Full mode only. Include image, text and reference tokens. Use the token counter to estimate capacity.",
            }),
            "hot_lora": ("BOOLEAN", {
                "default": False,
                "tooltip": "Switch linear LoRAs without merging weights. LoKr uses ComfyUI patches.",
            }),
            "activation_dtype": (list(ACTIVATION_DTYPES), {
                "default": "auto", "tooltip": "Change DiT activation precision only, not weight storage.",
            }),
        }}

    def load_mode(self, dit_name, text_encoder_name, vae_name, execution_mode,
                  prefill_tokens, hot_lora, activation_dtype):
        local = execution_mode == "Local"
        return self.load(dit_name, text_encoder_name, vae_name, precompile=local,
                         prefill_tokens=prefill_tokens, hot_lora=hot_lora,
                         full_precompile=execution_mode == "Full", fuse_epilogue=local,
                         activation_dtype=activation_dtype)


NODE_CLASS_MAPPINGS = {
    "Krea2Loader": Krea2Loader,
    "K2PrecompileLoader-2": K2PrecompileLoader,
    "K2PrecompileLoader": K2PrecompileLoader,  # legacy class_type kept as a compatibility alias
    "K2TokenCounter": K2TokenCounter,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2Loader": "Krea2 Loader · Kohaku",
    "K2PrecompileLoader-2": "K2 Loader 2 (Legacy)",
    "K2PrecompileLoader": "K2 Loader (Legacy)",
    "K2TokenCounter": "Krea2 Token Counter",
}
WEB_DIRECTORY = "./web"
