<p align="center">
  <img src="assets/cover.png" alt="mini-engine — Windows-native GPU inference" width="100%">
</p>

<p align="center"><a href="README.md">简体中文</a> · <strong>English</strong></p>

# mini-engine

A single-GPU Qwen text inference engine for Windows 11. It supports command-line generation, interactive chat, and continuous batching through Python. The engine implements model forward passes, scheduling, caching, and CUDA Graphs. [dandan-ops](https://github.com/dandan20031031/dandan-ops) provides the compute operators.

| Model | Supported inference paths |
|---|---|
| Qwen3-0.6B | FP16/BF16, paged KV cache, full-block prefix caching, chunked and ragged prefill, fused projections, decode CUDA Graphs, and single-request prompt-lookup speculation |
| Qwen3.6-35B-A3B GPTQ INT4 | BF16 activations, separate Gated DeltaNet state and paged KV pools, on-demand CPU-to-GPU expert offload, continuous batching, segmented decode CUDA Graphs, and single-request greedy MTP |

Qwen3.6 supports text inference and continuous batching through Python. Hybrid-state prefix caching is on the roadmap. The current release removes the former HTTP/SSE service and engine-owned CUDA operators.

## Learning guide

Start with the dandan_ops operators, then trace Qwen3 Dense and Qwen3.6 MoE through the source. Hands-on exercises cover paged caching, continuous batching, CUDA Graphs, and speculative decoding. [From operators to the inference engine (Simplified Chinese)](HowToApproachMiniEngine.md)

## Installation

The validated setup uses Windows 11, an RTX 5080 (SM120), Python 3.13, PyTorch 2.9.1+cu128, Transformers 5.24.1, and dandan-ops CUDA contract v4. Building the operator library requires CUDA Toolkit 12.8 and Visual Studio 2022 C++ Build Tools. Run the following in PowerShell.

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

Set `CUDA_HOME` to your toolkit path. If you already have a compatible v4 CUDA build, install it in the same virtual environment. The environment script keeps caches and temporary files inside the checkout. [Operator contract](reports/OPERATOR_CONTRACT.md)

## Local inference

### Qwen3-0.6B chat

```powershell
.\.venv\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', local_dir='models/Qwen3-0.6B')"

.\.venv\Scripts\python -m mini_engine --model .\models\Qwen3-0.6B --chat `
  --device cuda --dtype bf16 --fuse-projections --cuda-graph --max-new-tokens 128 --local-files-only
```

Use `/clear` to reset the conversation and `/exit` to quit. For one-shot generation, replace `--chat` with --prompt "Explain KV caching". Graph capture runs on the first use of a shape, and subsequent generation can reuse it.

### Qwen3.6 GPTQ generation

Download the validated checkpoint into `models/Qwen3.6-35B-A3B-GPTQ-Int4`. [palmfuture GPTQ INT4 checkpoint](https://huggingface.co/palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4/tree/00a66983516f8f8057741221277eed4141c9e431)

```powershell
.\.venv\Scripts\python -m mini_engine --model .\models\Qwen3.6-35B-A3B-GPTQ-Int4 `
  --expert-slots 512 --raw-prompt --prompt "The capital of France is" --max-new-tokens 48 --cuda-graph
```

`--expert-slots` controls GPU expert cache capacity, and `--num-blocks` sets the KV page budget. Add `--speculative mtp` for single-request greedy MTP with one draft token per round. The checkpoint directory must contain mtp.safetensors. CLI output includes expert cache hits and Graph replay statistics.

### Continuous batching in Python

Import `NativeQwen3Runner` or `NativeQwen36Runner` from mini_engine.model, load the model with from_pretrained(), and call runner.create_batch_runtime(use_cuda_graph=True). The runtime handles request queuing, prefill, decode, and resource reclamation. Close the runtime before closing the runner. [Architecture](reports/ARCHITECTURE.md) · [Batch benchmarks](benchmarks/README.md)

## Validation and performance

```powershell
$env:MINI_ENGINE_TEST_CUDA = '1'
.\.venv\Scripts\python -m pytest -q
```

The 2026-11-28 Qwen3.6 GPTQ run used an RTX 5080, 2,560 GPU expert slots, a 5-token prompt, 48 greedy output tokens, and a cold expert cache. After two warmups, uninstrumented mean TPOT was 36.80 ms/token with standard Graph decode and 25.24 ms/token with MTP + Graph. Both paths produced identical token IDs. Long-context and continuous-batch measurements are reported separately.

- [Qwen3.6 performance and reproduction](reports/PROFILING.md#qwen36-单卡性能结项)
- [System validation and historical Qwen3 benchmarks](reports/VALIDATION_AND_BENCHMARKS.md)
- [Benchmark scripts and options](benchmarks/README.md)
- [Technical reports and measurements](reports/README.md)
- [Roadmap and supported scope](DEVELOPMENT_PLAN.md)

Project code uses [Apache-2.0](LICENSE). Model weights follow their respective licenses. The inference mechanisms and architecture draw on [vLLM](https://github.com/vllm-project/vllm), [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm), and [MiniVLLM](https://github.com/Wenyueh/MinivLLM).
