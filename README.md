<p align="center">
  <img src="assets/cover.png" alt="mini-engine — Windows-native GPU inference" width="100%">
</p>

<p align="center"><strong>简体中文</strong> · <a href="README.en.md">English</a></p>

# mini-engine

面向 Windows 11 单 GPU 的 Qwen 文本推理引擎，提供命令行生成、交互式对话和 Python 连续批处理。引擎实现模型前向、请求调度、缓存和 CUDA Graph，数值算子由 [dandan-ops](https://github.com/dandan20031031/dandan-ops) 提供。

| 模型 | 已支持的推理路径 |
|---|---|
| Qwen3-0.6B | FP16/BF16，Paged KV Cache、完整块 Prefix Cache、分块与 ragged prefill、投影融合、decode CUDA Graph、单请求 prompt-lookup 投机解码 |
| Qwen3.6-35B-A3B GPTQ INT4 | BF16 激活，Gated DeltaNet 状态与分页 KV 分池管理，routed experts 从 CPU 按需搬到 GPU，支持连续批处理、分段 decode CUDA Graph 和单请求 greedy MTP |

Qwen3.6 当前支持文本推理，连续批处理通过 Python 调用，混合状态 Prefix Cache 仍在开发路线中。历史 HTTP/SSE 服务和引擎自带 CUDA 算子已从当前版本移除。

## 学习手册

想读懂这个推理引擎，可以从 Layers 章的 dandan_ops 算子开始，跟着源码走完 Qwen3 Dense 和 Qwen3.6 MoE 两条路线，再动手验证分页缓存、连续批处理、CUDA Graph 和投机解码。[从算子到推理引擎](HowToApproachMiniEngine.md)

## 安装

已验证环境为 Windows 11、RTX 5080（SM120）、Python 3.13、PyTorch 2.9.1+cu128、Transformers 5.24.1 和 dandan-ops CUDA 契约 v4。从源码构建算子库需安装 CUDA Toolkit 12.8 和 Visual Studio 2022 C++ Build Tools。以下命令使用 PowerShell。

```powershell
git clone https://github.com/dandan20031031/myvllm-mini-engine.git
Set-Location myvllm-mini-engine
. .\scripts\enter_project.ps1

python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip setuptools wheel ninja
.\.venv\Scripts\python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -e ".[model,dev]" "transformers==5.24.1"

$env:CUDA_HOME = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
$env:TORCH_CUDA_ARCH_LIST = '12.0'  # RTX 5080
.\.venv\Scripts\python -m pip install --no-build-isolation "dandan-ops @ git+https://github.com/dandan20031031/dandan-ops.git@d4a0d176a55a1396891404cbf59c9369aa9ac2e1"
```

按实际安装位置调整 `CUDA_HOME`。已有匹配的 v4 CUDA 构建时，可直接装入同一个虚拟环境。环境脚本会把缓存与临时文件放在项目内。[算子契约](reports/OPERATOR_CONTRACT.md)

## 本地推理

### Qwen3-0.6B 对话

```powershell
.\.venv\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', local_dir='models/Qwen3-0.6B')"

.\.venv\Scripts\python -m mini_engine --model .\models\Qwen3-0.6B --chat `
  --device cuda --dtype bf16 --fuse-projections --cuda-graph --max-new-tokens 128 --local-files-only
```

输入 `/clear` 清空对话，输入 `/exit` 退出。单轮生成可将 `--chat` 换成 `--prompt "解释一下 KV Cache"`。Graph 首次遇到对应形状时会捕获，后续生成复用。

### Qwen3.6 GPTQ 生成

将已验证的 checkpoint 下载到 `models/Qwen3.6-35B-A3B-GPTQ-Int4`。[palmfuture GPTQ INT4 权重](https://huggingface.co/palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4/tree/00a66983516f8f8057741221277eed4141c9e431)

```powershell
.\.venv\Scripts\python -m mini_engine --model .\models\Qwen3.6-35B-A3B-GPTQ-Int4 `
  --expert-slots 512 --raw-prompt --prompt "The capital of France is" --max-new-tokens 48 --cuda-graph
```

`--expert-slots` 控制 GPU 专家缓存容量，KV 页数由 `--num-blocks` 控制。加上 `--speculative mtp` 可为单请求 greedy 生成启用 MTP，每轮草拟一个 token，模型目录需包含 `mtp.safetensors`。CLI 输出包含专家命中和 Graph 重放统计。

### Python 连续批处理

从 `mini_engine.model` 导入 `NativeQwen3Runner` 或 `NativeQwen36Runner`，通过 `from_pretrained()` 加载后调用 `runner.create_batch_runtime(use_cuda_graph=True)`。runtime 负责请求队列、prefill/decode 和资源回收。退出时先关闭 runtime，再关闭 runner。[架构说明](reports/ARCHITECTURE.md) · [批处理基准](benchmarks/README.md)

## 验证与性能

```powershell
$env:MINI_ENGINE_TEST_CUDA = '1'
.\.venv\Scripts\python -m pytest -q
```

2026-11-28 的 Qwen3.6 GPTQ 记录使用 RTX 5080、2,560 个 GPU 专家槽、5-token 提示、48-token greedy 输出和冷专家缓存。两次预热后，无插桩的普通 Graph 平均 TPOT 为 36.80 ms/token，MTP + Graph 为 25.24 ms/token，两条路径的输出 token 一致。长上下文和连续批处理有独立测量。

- [Qwen3.6 性能与复现](reports/PROFILING.md#qwen36-单卡性能结项)
- [系统验证与历史 Qwen3 评测](reports/VALIDATION_AND_BENCHMARKS.md)
- [基准脚本与参数](benchmarks/README.md)
- [技术报告与实验数据](reports/README.md)
- [开发路线与支持范围](DEVELOPMENT_PLAN.md)

项目代码采用 [Apache-2.0](LICENSE)，模型权重遵循各自的许可。推理机制与架构参考了 [vLLM](https://github.com/vllm-project/vllm)、[Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 和 [MiniVLLM](https://github.com/Wenyueh/MinivLLM)。
