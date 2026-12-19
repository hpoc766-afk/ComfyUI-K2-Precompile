# ComfyUI-K2-Precompile · Kohaku

面向 **Krea2** 的 ComfyUI 模型加载器。一次加载主干模型、文本编码器和 VAE，接回原来的采样器即可。适合连续出图、经常换分辨率或切换 LoRA 的工作流。

**核心功能：完整 DiT 预编译、跨分辨率复用、跳过无效填充、LoRA 热插拔。** 在 RTX 4060 Laptop 8 GB 上，使用 5120 Token 容量和 Rank 32 LoRA，1024×1024 的 8 步采样实测 **14.55 秒**，1008×688 为 **9.15 秒**。这是预热后的采样时间，不含首次编译、文本编码和 VAE 解码。

[快速开始](#快速开始) · [性能实测](#性能实测) · [支持范围](#支持范围) · [容量怎么选](#容量怎么选) · [常见问题](#常见问题)

## 能做什么

- **换尺寸、换提示词，尽量不重编译。** 把整个去噪主干（DiT）编译成一张图。同一容量内，兼容的图片宽高和文本长度可以变化。编译结果保存在本机，重启后也可以复用。
- **容量留有余量，不必每步都算满。** Kohaku FlashAttention 跳过整块无效区域；INT4 投影、输入量化、MLP、归一化、位置编码和残差等按有效区域计算。边界保留必要的对齐和遮罩。
- **切换、叠加普通线性 LoRA。** 不需要把 LoRA 合并进主模型。同一次采样临时解除挂载时，避免来回搬运权重；真正卸载时释放显存副本。LoKr 仍走 ComfyUI 的权重补丁路径。
- **配合低显存卸载。** 权重由 ComfyUI 在内存和显存之间调度。插件记录受支持的 ConvRot INT4 层应采用的计算方式，避免仅因权重换了位置就绕过 INT4 激活量化。

## 快速开始

在 **ComfyUI 根目录**执行，安装后重启。已安装的用户只需更新原目录，不要保留两份插件。

```bash
git clone https://github.com/hpoc766-afk/ComfyUI-K2-Precompile.git custom_nodes/ComfyUI-K2-Precompile
```

需要支持 Krea2 和 LoRA 旁路的 ComfyUI，以及能在该环境运行的 PyTorch、Triton 和 comfy-kitchen。完整图模式使用 PyTorch Inductor；Windows 请准备 Visual Studio C++ 生成工具和 Windows SDK。插件不会自动下载权重或升级依赖。

| 放入 ComfyUI 的目录 | 实测使用的文件（示例） |
|---|---|
| `models/diffusion_models/` | `Krea2-Turbo-int4-ConvRot-ComfyUI.safetensors` |
| `models/text_encoders/` | `qwen3-vl-4b-heretic_fp8_e4m3fn.safetensors` |
| `models/vae/` | `qwen_image_vae.safetensors` |
| `models/loras/` | 可选，适配 Krea2 的 LoRA |

1. 搜索 `Krea2`，添加 **Krea2 模型加载器 · Kohaku**，选择三个权重。加载器和计数器跟随 ComfyUI 的界面语言，支持中文和英文。
2. 将 `MODEL` 接到 LoRA 加载器或采样器，`CLIP` 接文本编码，`VAE` 接解码。无需更换 KSampler。
3. 连续出图时，**运行模式选「整图预编译」，Token 容量先设为 `5120`，激活精度保持「自动」。** 如需切换普通 LoRA，打开「LoRA 热插拔」，在本节点之后加载 LoRA。
4. 整图模式首次采样会编译，耗时可能明显长于后续出图。控制台的 `[K2 hub] compile` 表示新编译，`[K2 hub] load` 表示从磁盘加载。

| 运行模式 | API 值 `execution_mode` | 什么时候用 |
|---|---|---|
| 标准（默认） | `Standard` | 使用 ComfyUI 常规计算，不预编译 |
| 局部融合 | `Local` | 合并部分算子，不编译整张图 |
| 整图预编译 | `Full` | 连续生成，启用图内融合、缓存复用和填充跳过 |

只有整图模式使用 Token 容量。`hot_lora` 和 `activation_dtype` 独立设置。整图只编译 DiT 前向，不编译文本编码器、采样循环或 VAE。

**旧工作流无需改线。** `K2PrecompileLoader` 和 `K2PrecompileLoader-2` 保留原参数与顺序。旧版 `full_precompile` 开启即为整图模式；关闭时，`precompile` 和 `fuse_epilogue` 同时开启才是局部融合。新工作流使用 `Krea2Loader`。

## 性能实测

**对照方式：** 两组都已开启完整 DiT 预编译和 Attention 填充跳过，只改变其余主干是否跳过填充。下表衡量这一步带来的额外收益，**不是与原生 ComfyUI 的对比**。发布代码在这组测量后收紧了 LoRA 快速路径的后端限制，六组数据没有全部重跑。

| Token 容量 | 分辨率 | LoRA | 主干按满容量计算 | 主干跳过填充 | 耗时下降 |
|---:|---|---|---:|---:|---:|
| 4160 | 1024×1024 | 无 | 12.04 s | **11.89 s** | 1.22% |
| 4160 | 1024×1024 | Rank 32 | 14.46 s | **14.41 s** | 0.36% |
| 5120 | 1024×1024 | 无 | 13.81 s | **12.41 s** | 10.18% |
| 5120 | 1024×1024 | Rank 32 | 16.18 s | **14.55 s** | 10.08% |
| 5120 | 1008×688 | 无 | 10.43 s | **7.49 s** | 28.20% |
| 5120 | 1008×688 | Rank 32 | 13.29 s | **9.15 s** | 31.14% |

**怎么读这张表？** 相同图片放进更大的桶，不会因此变快。跳过填充的价值在于：可以用一个容量覆盖多种尺寸，同时减少小图为大图预留空间付出的计算成本。接近满桶时收益很小，百分之一左右的差异也可能受运行波动影响。

- **环境：** Windows，RTX 4060 Laptop 8 GB，Python 3.12，PyTorch 2.9.1+cu130，Krea2 Turbo ConvRot INT4，BF16 激活，Batch 1。
- **方法：** 真实 ComfyUI KSampler，Euler / `kl_optimal`，8 步，CFG 1，固定种子 316，文本 28 Token。两种模式各预热一次，再按 A、B、B、A 交替采样，分别取两次均值。百分比按未舍入时间计算。Rank 32 LoRA 强度为 0.66。
- **LoRA 选项：** 测量时在启动 ComfyUI 前设置了 `K2_LORA_UP_EPILOGUE=1`，启用可选的 BF16 LoRA 输出融合，默认不启用。PowerShell 可用 `$env:K2_LORA_UP_EPILOGUE = '1'`，然后从同一窗口启动 ComfyUI。实验性 `K2_LORA_PACKED_DOWN` 保持关闭，它可能改变输出。

### 两阶段工作流与结果一致性

- **2096×896，容量 8000：** 第一阶段 7 步，3 个 LoRA 加 1 个 LoKr；第二阶段 5 步，切换到 2 个 LoRA。图像 7336 加文本 456，共 7792 Token，主干对齐到 7808 行，已经接近满桶。一次预热交替对照中，两个采样节点合计 **69.42 → 68.33 秒**，含节点内的加载和切换，不含文本编码、解码和保存。另一轮为 **69.66 → 69.54 秒**，不宜据此预期稳定的大幅加速。
- **正确性：** 表中开关两组的采样结果逐值一致。两阶段工作流另做了对照，两阶段输出均逐值一致，最终 PNG 与此前只开启 Attention 跳过的参考逐像素一致。该结论仅针对这些对照，不代表所有模型、驱动或原生路径均逐值相同。
- **缓存复用：** 5120 容量下，重启进程并更换输入顺序，覆盖 1024×1024、832×1216、1216×832、1008×688 和两种文本长度。无 LoRA 和 Rank 32 两组各 40 次 DiT 调用，均为 **磁盘加载 1 次、内存命中 39 次、新编译 0 次**。

## 支持范围

| 项目 | 支持与限制 |
|---|---|
| 模型 | 面向 ComfyUI 的 Krea2 `SingleStreamDiT` 推理。重点验证 Turbo ConvRot INT4，不是通用模型编译器。 |
| 显卡与系统 | 实测 Windows + NVIDIA RTX 4060 Laptop 8 GB。其他 GPU、系统和 PyTorch 版本未做同等验证。8 GB 是实测环境，不是所有工作流的显存保证。 |
| 精度 | `auto` 跟随 ComfyUI；可选 `fp16` / `bf16` 控制 DiT 激活，不转换权重文件，不更改文本编码器和 VAE 精度。 |
| LoRA | 热插拔面向普通线性 LoRA；完整采样以 Rank 32 为主。可选 BF16 输出融合接受符合条件的 Rank 16/32/64/128。为避免舍入变化，未验证配置的部分 LoRA 乘法保留完整行数。 |
| LoKr 和其他适配器 | 不符合热插拔条件的权重交给 ComfyUI 处理。已验证 LoKr 混用，不意味着切换没有加载成本。 |
| 批量与参考图 | 主干跳过针对单张推理。多张批量、特定参考图模式或额外钩子可能保留完整计算；不承诺与单张同等收益。 |
| 第三方扩展 | 替换 DiT 前向、Attention 或注入 Transformer 回调的节点可能与完整图冲突。完整图失败会报错，不会悄悄改走另一条路径。可改选「局部融合」或「标准」。 |

## 容量怎么选

`prefill_tokens` 是每条序列的**图像、文本及参考图 Token 总上限**，不是提示词长度。完整图要求正数；超过上限会报错，不会截断输入。局部模式按实际长度运行。

在 `Krea2` 分类添加 **Krea2 Token 计数器**，接同一份提示词和 latent，运行后查看「建议容量」。点击容量数字即可复制。它只做本地分词和尺寸统计，不加载模型，不自动修改容量。正负文本取较长者，不相加。计数器面向普通纯文本，参考图和额外嵌入需另行考虑。

例如，1024×1024 图像占 4096 Token，加上 28 个文本 Token 为 4124。只用这类输入可选 **4160**；经常换尺寸或写更长的提示词，可选 **5120**。建议按常用输入的上限留少量余量，不要为每张图都改容量。

## 常见问题

**为什么又编译了？** 同一容量不等于所有输入都能共用一张图。更换容量、精度、模型结构、插件源码或运行环境，以及输入布局不满足已有图的条件，都可能触发新编译。首次调用某些 GPU 算子也可能有额外准备时间。

**缓存在哪里？** 默认在插件目录的 `.kernel-build/graph-hub/`，可用 `K2_GRAPH_HUB_DIR` 指定可写目录。缓存保存编译程序，不打包模型权重。只使用自己生成、可信的本机缓存，不要从陌生来源下载编译产物。

**想看实现？** [加载器](__init__.py) · [完整图与动态形状](managed_program.py) · [图缓存](graph_hub.py) · [填充与跳过](graph_model.py) · [Kohaku Attention](KohakuKernelRouter/attention.py) · [LoRA 热插拔](hot_lora.py) · [INT4 权重路径](weight_route.py)

## 许可证

项目自有代码采用 [GNU GPL v3](LICENSE)。Kohaku 相关代码保留 [KohakuMoss License](third_party/KohakuMoss/LICENSE)；comfy-kitchen 和 CUTLASS 的归属见 `third_party/` 与 [NOTICE](NOTICE)。仓库不分发模型权重、私人工作流或编译缓存。
