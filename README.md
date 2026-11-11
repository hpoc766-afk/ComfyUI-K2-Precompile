# ComfyUI-K2-Precompile · Kohaku 局部融合（实验）

用于 ComfyUI 的 **K2 模型加载器**，分类 `K2/模型加载`，输出 MODEL、CLIP、VAE。当前加载器提供可逆的模块级局部融合，不再从节点进入 managed/native 完整图 runtime。**本版本未证明加速或数值等价**，请按实验候选使用。

## 安装

```bash
git clone https://github.com/hpoc766-afk/ComfyUI-K2-Precompile.git custom_nodes/ComfyUI-K2-Precompile
```

只保留一份插件，重启 ComfyUI。需要支持 Krea2、ModelPatcher、`PatcherInjection`、LoRA bypass 的兼容 ComfyUI，以及 PyTorch、Triton、comfy-kitchen。权重由用户自行安装；本节点不下载模型或自动升级依赖。

## 开关与旧工作流兼容

旧 `K2PrecompileLoader` 和兼容名称 `K2PrecompileLoader-2` 指向同一个类，不是两套实现，不需要新建 sampler 节点。

| 字段 | 当前行为 |
|---|---|
| `precompile` | 旧字段名，UI 显示局部融合；必须与 `fuse_epilogue` **均为 true** 才安装局部融合 |
| `fuse_epilogue` | 与上项组成二态开关；任一 false 保留原计算，不隐含单独 FA 模式 |
| `full_precompile` | **已停用且不向后兼容**：true 在加载权重前明确报错；旧工作流必须改 false |
| `prefill_tokens` | 仅兼容接受，不 padding、不限制实际 token 长度；负值仍拒绝 |
| `hot_lora` | 保留普通线性 LoRA 可逆低秩旁路；并不表示启用完整图或程序缓存 |
| `activation_dtype` | `auto` / `fp16` / `bf16`，与权重存储格式分开；不改变 TE/VAE 精度 |

默认两个融合开关均关闭。启用局部融合后首次 Triton 调用可能 JIT；不需要为这条路径构建 native 整图执行器。无 hook 的受支持 ConvRot INT4 投影可以共享本次调用的输入量化；其他投影保留原模块调用。

## 当前计算边界

- **Attention B** 是整个模块数据流：当前 Q/K/V/gate 投影 → QK RMSNorm/RoPE → GQA Kohaku FA 和 gate → 当前输出投影。它是多个算子/内核，不是一个 mega-kernel。GQA FA 不复制 K/V heads。
- 主 block / last layer 可用 RMSNorm＋modulation、门控残差；支持的 MLP 使用显式低精度舍入的 SiLU×乘法融合。
- 普通 HotLoRA 的实际 module 调用与 adapter 内部 down/up 保留；LoKr 仍由 Comfy 原权重补丁及 cast/requant 处理。未知自定义 MLP callable/hook 保留原段。QKNorm 及子 norm hooks 保留原调用；attention patches、replacement、override 等在投影前选择原 attention。
- 模型加载、反量化/权重准备、DynamicVRAM/offload、临时权重释放、conditioning、采样循环及 VAE 仍由 Comfy 负责。插件不另建权重池，不接管 sampler，不缓存旧 LoRA 输出或权重。
- **未接入** normalized packed inputquant chain；未使用 packed joint GEMM。日志里的安装数量不是实际融合命中计数，没有真实 FFN 动态命中统计。

实现入口：[runtime.py](runtime.py)、[local_fusion.py](local_fusion.py)；融合内核：[forward_kernels.py](forward_kernels.py)、[Kohaku FA](KohakuKernelRouter/attention.py)；受支持投影共享量化：[projection_fusion.py](projection_fusion.py)。旧 fullgraph/native 源码保留作历史/开发用途，不是当前节点的承诺或默认路径。

## 实测状态与限制

固定 Krea2 ConvRot INT4、多 LoRA/LoKr、两段采样、2096×896 工作流的四次正常请求：

| 模式 | 完整请求秒数 | 第一段进度 s/it | 第二段进度 s/it |
|---|---:|---:|---:|
| 原计算 R1 | 106.24 | 7.34 | 5.61 |
| 原计算 R2（官方释放后） | 102.03 | 7.24 | 5.54 |
| 局部融合 R3 | 116.20 | 8.19 | 5.88 |
| 局部融合 R4（官方释放后） | 108.79 | 8.16 | 6.05 |

**没有加速证据。** 两组来自不同时段/进程；s/it 是归档进度显示值，不是独立测得的 DiT 热态时间。参考和融合各自重复均 nonexact，当前数值等价/确定性未证明，不设臆造容差。后续四次单前向观测尝试均未执行原始 DiT，未产生有效 trace，因此没有 kernel 时间或实际搬运量的测量成果。临时采集驱动不随本次发布，也不能把其离线修复测试当 GPU 验证。

历史 `1993915` / `152cfa5` 的 4050-token 微基准仅供背景：

| 历史模式 | 热态单次 DiT forward 中位数 |
|---|---:|
| 已含 Kohaku FA 的 BF16 native 图 | 1359.132 ms |
| 缓冲复用/搬运重叠 | 1206.690 ms |
| 再加 norm/mod/inputquant | 1175.027 ms |
| 独立 FP16 记录 | 1150.637 ms |

历史使用真实权重但合成 latent/context，3952 图像＋98 文本 token，batch 1、28 主 block、RTX 4060 Laptop 8 GB、VBAR headroom 1536 MiB；不含采样、TE/VAE、当前多适配器配置。当前工作流为 7336 图像 token，精确文本 token 未捕获，不能从桶估算。**历史约 1 秒不是当前 sampler 一步或整张图时间。** 详情保留于 [历史后端路由](docs/backend-routing.md)、[历史 I/O](docs/io-input-quant.md)、[原始 BF16 数据](docs/benchmarks/io-input-quant-4050.json)、[原始 FP16 数据](docs/benchmarks/fp16-4050-forward.json)，均不证明本版本性能或正确性。

## Token 计数器

独立 `K2TokenCounter` 节点使用本地 Krea2 tokenizer 与 latent 形状，不加载模型。支持纯文本正/负提示词与 token 对齐参考；不把参考容量作为额外 padding。见 [token_counter.py](token_counter.py)。

## 检查

仅静态/标准库合同，不导入真实 Torch/Comfy、不运行模型或 GPU kernel：

```bash
python scripts/check_source.py
python -m unittest discover -s tests -p "test_*.py"
```

CI 不代替真实模型数值/性能验收。仓库旧 `verify_*.py` 为历史显式 GPU/模型实验入口，部分针对已停用的整图/预填充接口，**不是当前推荐验收命令，不要作为静态测试自动运行**。

## 许可证

自有代码采用 [GNU GPL v3](LICENSE)。Kohaku 复用文件保留 [KohakuMoss 许可](third_party/KohakuMoss/LICENSE)；comfy-kitchen 和 CUTLASS 归属在 `third_party/`。模型及旁路 API 基于 ComfyUI，见 [NOTICE](NOTICE)。不分发模型权重、私人工作流或提示词。
