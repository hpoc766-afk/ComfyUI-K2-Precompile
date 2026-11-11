# SPDX-License-Identifier: GPL-3.0-only
import folder_paths
import nodes
from comfy.ldm.krea2.model import SingleStreamDiT

from .hot_lora import enable_hot_lora
from .runtime import patch_krea2
from .token_counter import K2TokenCounter
from .precision import ACTIVATION_DTYPES, patch_activation_dtype


class K2PrecompileLoader:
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
                    "tooltip": "旧字段名：本开关与fuse_epilogue均为true时启用局部融合，否则原计算；不编译完整DiT，不接管权重或采样生命周期。",
                }),
                "prefill_tokens": ("INT", {
                    "default": 5120, "min": 0, "max": 65536, "step": 1,
                    "tooltip": "已弃用的兼容字段；局部融合使用实际token长度，不执行预填充。",
                }),
            },
            "optional": {
                "hot_lora": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "保留普通线性LoRA可逆低秩旁路及原始hook；LoKr仍由Comfy权重补丁处理。",
                }),
                "full_precompile": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "已停用的旧整图字段；设为true将明确报错，请使用局部融合。",
                }),
                "fuse_epilogue": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "必须同时开启precompile；两开关均true才启局部融合，任一false保原计算。融合RMSNorm/调制、QK后处理、门控残差及受支持MLP激活乘；LoRA投影保留原调用。",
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
    CATEGORY = "K2/模型加载"
    DESCRIPTION = "加载K2模型，使用Comfy权重与采样生命周期，支持模块级联合注意力和可逆局部融合。"
    EXPERIMENTAL = True

    def load(self, dit_name, text_encoder_name, vae_name, precompile, prefill_tokens, hot_lora=False, full_precompile=False, fuse_epilogue=False, activation_dtype="auto"):
        if full_precompile:
            raise ValueError('full_precompile已停用；请关闭旧整图选项，使用模块级局部融合。')
        model, = nodes.UNETLoader().load_unet(dit_name, "default")
        if not isinstance(model.get_model_object("diffusion_model"), SingleStreamDiT):
            raise ValueError("DiT 文件不是 Krea2 模型，请选择 K2 主干权重。")
        model = patch_activation_dtype(model, activation_dtype)
        clip, = nodes.CLIPLoader().load_clip(text_encoder_name, type="krea2")
        vae, = nodes.VAELoader().load_vae(vae_name)
        if precompile:
            model = patch_krea2(model, prefill_tokens, compile_blocks=True,
                                fuse_epilogue=fuse_epilogue, hot_lora=hot_lora)
        if hot_lora:
            model = enable_hot_lora(model)
        return model, clip, vae


NODE_CLASS_MAPPINGS = {
    "K2PrecompileLoader-2": K2PrecompileLoader,
    "K2PrecompileLoader": K2PrecompileLoader,  # legacy class_type kept as a compatibility alias
    "K2TokenCounter": K2TokenCounter,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "K2PrecompileLoader-2": "K2 模型加载器-2",
    "K2PrecompileLoader": "K2 模型加载器",
    "K2TokenCounter": "K2 Token 计数器",
}
WEB_DIRECTORY = "./web"
