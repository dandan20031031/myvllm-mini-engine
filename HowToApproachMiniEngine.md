# 从算子到推理引擎

沿着 `mini-engine` 的实际代码从算子入手，分别组装 Qwen3 Dense 和 Qwen3.6 MoE，再接入分页缓存、连续批处理、CUDA Graph 和投机解码。每一步都有源码入口、张量形状和动手练习。章节组织参考 MiniVLLM 的分步实现指南。[MiniVLLM 学习指南](https://github.com/Wenyueh/MinivLLM/blob/main/HowToApproachvLLM_zh.md)

- [第 0 步 跑通最小入口](#第-0-步-跑通最小入口)
- [第 1 步 Layers 与 dandan-ops 算子](#第-1-步-layers-与-dandan-ops-算子)
- [第 2 步 Qwen3 Dense](#第-2-步-qwen3-dense)
- [第 3 步 Qwen3.6 MoE](#第-3-步-qwen36-moe)
- [第 4 步 缓存与连续批处理](#第-4-步-缓存与连续批处理)
- [第 5 步 CUDA Graph 与投机解码](#第-5-步-cuda-graph-与投机解码)
- [第 6 步 数值验收与性能测量](#第-6-步-数值验收与性能测量)

## 第 0 步 跑通最小入口

按 README 配好 Windows PowerShell 环境、`dandan-ops` CUDA v4 与模型权重。先跑 Qwen3-0.6B 的 16-token 生成，再用 Qwen3.6 合成模型跟读两种 token mixer。合成模型练习无需下载 35B checkpoint。[环境与真实权重](README.md)

```powershell
.\.venv\Scripts\python -m mini_engine --model .\models\Qwen3-0.6B --prompt "Explain KV caching" --dtype bf16 --max-new-tokens 16 --local-files-only
.\.venv\Scripts\python -m pytest -q tests/test_native_qwen36.py -k "teacher_forced and cpu"
```

从 `__main__.py` 追到 runner。Dense 由 Transformers 加载权重，再交给 `NativeQwen3`。CLI 识别本地 `config.json` 中的 `qwen3_5_moe` 系列配置后，走 `NativeQwen36Runner`，由原生 loader 读 safetensors 并转换 GPTQ 专家权重。两条路线都经历分词、prefill、首 token 采样、多轮 decode 和资源回收。[CLI](mini_engine/__main__.py) · [Runner](mini_engine/model/native_runner.py) · [GPTQ loader](mini_engine/model/load_qwen36.py)

## 第 1 步 Layers 与 dandan-ops 算子

`mini_engine/ops.py` 定义模型与数值实现的接口。读一个算子时，先看模型层的数据流，再读引擎 adapter 怎样转换布局，最后找库的 CUDA 路由和 PyTorch 参考实现。引擎自己管理 KV 页、专家槽和 Graph 生命周期。[算子适配层](mini_engine/ops.py) · [完整算子契约](reports/OPERATOR_CONTRACT.md) · [dandan-ops v4 源码](https://github.com/dandan20031031/dandan-ops/tree/d4a0d176a55a1396891404cbf59c9369aa9ac2e1/dandan_ops)

约定 `T` 为本轮 token 数，`B` 为请求数，`H` 为 hidden size，`I` 为中间维，`V` 为词表大小。`Hq`、`Hkv` 和 `D` 分别为 query 头数、KV 头数和头宽。

### 1.1 两条路径共用的算子

| 层或操作 | dandan-ops 接口 | 输入、输出与调用位置 |
|---|---|---|
| Embedding | `embedding` | `ids[T]` 查表 `weight[V,H]` 得到 `[T,H]`。模型最后用 LM head 把 hidden 投到词表空间。 |
| 线性投影 | `gemm(..., weight_transposed=True)` | `[T,K] × [N,K]ᵀ → [T,N]`。QKV、O projection、MLP、router 和 LM head 都通过 `DandanLinear` 使用它。 |
| 投影融合 | `gemm` | `FusedLinear` 先沿输出维拼权重，一次 GEMM 后按各投影的宽度 split。Dense QKV 和 Gate/Up 使用这条路径。 |
| RMSNorm | `rms_norm` | 沿最后一维计算 `x / sqrt(mean(x²) + eps) × weight`。用于 Dense 层输入、Q/K per-head norm 和末端 norm。 |
| 残差 | `residual_add`、`residual_rms_norm` | Dense 在 attention 后用融合接口同时取得归一化结果和残差和。前者送入 MLP，后者用于最终残差。 |
| SwiGLU | `silu_and_mul` | `SiLU(gate) × up`，输出 `[T,I]` 再做 down projection。Dense MLP 和两类专家都用它。 |
| RoPE | `rope` | 用绝对位置对应的角度旋转 Q/K，V 保持原样。Dense 旋转整个 head，Qwen3.6 full attention 只转前 64 维。 |
| Packed prefill | `prepare_varlen_attention` → `flash_attention_varlen` | `Q[Tq,Hq,D]` 和 `K/V[Tk,Hkv,D]`。plan 记录各请求的 Q 长度、KV 长度和 query 起点。有历史时，引擎先从物理页 gather KV。 |
| Paged decode | `prepare_paged_attention` → `paged_attention` | `Q[B,Hq,D]`、分层 KV 页和分页 plan。根据页表和有效长度直接读历史 KV。K/V 写槽由 `KVCachePool` 管理。 |
| 采样 | `sample` | `[B,V] → [B]`。本手册用 greedy 固定比较口径，普通 decode Graph 可以把 greedy 采样纳入图。 |

先跟 GEMM 和 elementwise，再打开 Dense 的 `Attention._forward_prefill_batch` 和 `forward_decode_batch`，对照同一个 Q 投影如何走不同的 attention 接口。[GEMM](https://github.com/dandan20031031/dandan-ops/blob/d4a0d176a55a1396891404cbf59c9369aa9ac2e1/dandan_ops/functional.py) · [Elementwise](https://github.com/dandan20031031/dandan-ops/blob/d4a0d176a55a1396891404cbf59c9369aa9ac2e1/dandan_ops/elementwise.py) · [Attention](https://github.com/dandan20031031/dandan-ops/blob/d4a0d176a55a1396891404cbf59c9369aa9ac2e1/dandan_ops/attention/api.py) · [Dense forward](mini_engine/model/native_qwen3.py)

**练习 1** 对拍 Gate/Up 合并与 SwiGLU。该例走 CPU 参考路由，无需模型权重。先手算 GEMM 输出宽度，再运行以确认最终形状 `[3,12]`。

```powershell
@'
import torch
import torch.nn.functional as F
import dandan_ops as ops

torch.manual_seed(0)
x = torch.randn(3, 8)
gate_w = torch.randn(12, 8)
up_w = torch.randn(12, 8)

gate, up = ops.gemm(
    x, torch.cat((gate_w, up_w)), weight_transposed=True, backend="torch"
).chunk(2, dim=-1)
actual = ops.silu_and_mul(gate, up, backend="torch")
expected = F.silu(x @ gate_w.T) * (x @ up_w.T)
torch.testing.assert_close(actual, expected)
print(actual.shape)
'@ | .\.venv\Scripts\python -
```

### 1.2 Qwen3.6 新增的算子

| 层或操作 | dandan-ops 接口 | 输入、输出与调用位置 |
|---|---|---|
| Zero-centered RMSNorm | `rms_norm_zero_centered` | 归一化后乘 `1 + weight`，用于 decoder 和 full attention 的 Q/K norm。 |
| GDN 输出门控 | `rms_norm_gated` | `norm(x) × weight × SiLU(z)`，输出送入 GDN 的 O projection。 |
| Sigmoid 门控 | `sigmoid_mul` | `x × sigmoid(gate)`，用于 full attention 输出与共享专家输出。 |
| GDN prefill | `gdn_causal_conv`、`gdn_chunk_prefill` | depthwise causal conv 加 SiLU 后做分块 gated delta 更新，续块携带卷积尾部，递推算子原地更新 FP32 state。 |
| GDN decode | `gdn_conv_update`、`gdn_recurrent` | 消费当前 token 和已有状态，更新 BF16 卷积尾部与 FP32 recurrent state。 |
| 路由 | `moe_router_topk` | logits `[T,E]` 变成专家 ID `[T,k]`（int32）和路由权重 `[T,k]`（FP32），选中的权重归一化。 |
| 路由分组与还原 | `moe_permute`、`moe_combine` | 将 `T×k` 条路由按专家分组，取得 offsets 和逆置换。按原路由顺序与权重合并，恢复 `[T,H]`。 |
| Routed expert 计算 | `moe_ffn`、`grouped_gemm_w4a16` | 前者用于 BF16 专家模型图。真实 GPTQ 走后者，通过 slot map 取 INT4 权重，激活为 BF16。 |
| GPTQ 转换 | `from_gptq` | 将 `qweight/scales/qzeros` 转成库的 packed INT4 布局。引擎先校验连续分组的 `g_idx`，再传入对应格式的 zero-point 偏移。 |

从两个 token、三个专家、top-2 开始画 `moe_permute`。例如两个 token 的选择分别为 `[2,0]` 和 `[2,1]`，按专家号排序后的路由行数为 `1,1,2`，offsets 为 `[0,1,2,4]`。合并时沿逆置换找回各 token 的路由，再乘各自权重。[GDN 算子](https://github.com/dandan20031031/dandan-ops/blob/d4a0d176a55a1396891404cbf59c9369aa9ac2e1/dandan_ops/gdn.py) · [MoE 算子](https://github.com/dandan20031031/dandan-ops/blob/d4a0d176a55a1396891404cbf59c9369aa9ac2e1/dandan_ops/moe.py) · [GPTQ 转换](https://github.com/dandan20031031/dandan-ops/blob/d4a0d176a55a1396891404cbf59c9369aa9ac2e1/dandan_ops/quantization.py)

### 1.3 从 Python 接口追到 CUDA

从 `gemm_execution_info` 看 `implementation` 和 `reason`。同一个 GEMM 接口会根据形状、dtype、架构、对齐和配置选路。CUDA 路径可追到 `torch.ops.dandan_ops.hgemm` 或 `hgemm_tma`，再从绑定表进入对应 CUDA 源码。对 attention 重复这个过程，观察 `flash_attention_varlen_execution_info` 与 `paged_attention_execution_info` 怎样消费不同的 plan。比较性能时先确认实际路由。[GEMM 分派](https://github.com/dandan20031031/dandan-ops/blob/d4a0d176a55a1396891404cbf59c9369aa9ac2e1/dandan_ops/functional.py) · [Attention 分派](https://github.com/dandan20031031/dandan-ops/blob/d4a0d176a55a1396891404cbf59c9369aa9ac2e1/dandan_ops/attention/api.py) · [C++ 注册](https://github.com/dandan20031031/dandan-ops/blob/d4a0d176a55a1396891404cbf59c9369aa9ac2e1/dandan_ops/csrc/bindings.cpp)

## 第 2 步 Qwen3 Dense

Qwen3-0.6B 有 28 层，`H=1024`、`I=3072`、`Hq=16`、`Hkv=8`、`D=128`。一层的数据流如下。Q 的投影宽度为 2048，K/V 各 1024，每两个 Q 头共享一组 KV。O projection 把 attention 的 2048 维输出映射回 1024。[Qwen3-0.6B 配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) · [模型层源码](mini_engine/model/native_qwen3.py)

```text
x → RMSNorm → Q/K/V → Q/K RMSNorm → RoPE → Attention → O projection
  → 残差相加与 RMSNorm → Gate/Up → SwiGLU → Down → 残差相加
```

用 `T=3` 跟一次 `_project_qkv`，得到 `Q[3,16,128]` 和 `K/V[3,8,128]`。融合后的 QKV 权重为 `[4096,1024]`，Gate/Up 权重为 `[6144,1024]`。在模型末端跟 `logits_rows`，它先选择需要的 hidden 行，再算 LM head。正常生成通常只取 prompt 末行，批处理还可能保留 Prefix 边界行。[投影融合测试](tests/test_projection_fusion.py) · [选择性 logits 测试](tests/test_ragged_model.py)

Prefill 一次消费整段 prompt 或一个 chunk，并为所有新位置写 KV。Decode 消费已经采样、还没进 cache 的 token。若 prompt 有 5 个 token，prefill 写位置 0 到 4，末行 logits 采样出第一个输出。下一轮才会把这个输出写到位置 5。生成结束后，最后输出无需再写 KV，所以单请求页预算按 `prompt_tokens + max_new_tokens - 1` 计算。[单请求生成循环](mini_engine/model/native_runner.py)

**练习 2** 运行投影和 packed 模型测试，重点检查 QKV 融合的输出顺序、不同请求的隔离，以及选择性 logits 是否保持指定行序。

```powershell
.\.venv\Scripts\python -m pytest -q tests/test_projection_fusion.py tests/test_ragged_model.py
```

## 第 3 步 Qwen3.6 MoE

项目验证的 Qwen3.6-35B-A3B GPTQ 文本配置有 40 层、hidden size 2048。`layer_types` 将 token mixer 分成 30 层 Gated DeltaNet 和 10 层 gated full attention。两类层后面都接 MoE FFN，每 token 从 256 个 routed experts 取 8 个，再计算一个共享专家。专家中间维为 512。[已测 checkpoint](https://huggingface.co/palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4/tree/00a66983516f8f8057741221277eed4141c9e431) · [Hybrid 模型源码](mini_engine/model/native_qwen36.py)

```text
x → Zero-centered RMSNorm
  → Gated DeltaNet 或 Gated Full Attention → 残差相加
  → Zero-centered RMSNorm
  → 归并后的 routed experts + gated shared expert → 残差相加
```

### 3.1 对照两个 token mixer

**Gated Full Attention** Q projection 按 head 打包 Q 与 gate，拆出两个 `[T,16,256]`。K/V 为 `[T,2,256]`，每 8 个 query 头共享一个 KV 头。Q/K 做 zero-centered norm，前 64 维应用 RoPE。写入新 KV 后走 varlen prefill 或 paged decode，attention 输出乘 sigmoid gate 再过 O projection。

**Gated DeltaNet** 跟 `GatedDeltaNet._prefill` 与 `_decode_rows`。Q、K 各 16 头，V 有 32 头，头宽均为 128。卷积输入 qkv 共 8192 通道，kernel 长 4，所以每层、每请求持有 `[8192,3]` 的 BF16 卷积尾部。递推状态为 `[32,128,128]` FP32。卷积输出分成 Q/K/V，递推用 K/V 修正历史状态，再用 Q 读取输出。续块需要此前三行卷积输入和上次的 recurrent state。batch decode 先按状态槽取出活跃行，再写回其原槽。[Full attention 与 GDN](mini_engine/model/native_qwen36.py) · [HybridCache 布局](mini_engine/cache/hybrid.py)

**练习 3** 比较整段与分块 prefill、交错 decode 后的 logits、KV 与 GDN 状态。随后用固定 token 的同权重 Transformers 对照，检查逐步误差。

```powershell
.\.venv\Scripts\python -m pytest -q tests/test_native_qwen36.py -k "cpu and (mixed_cache or teacher_forced)"
```

### 3.2 从 router 追到 GPTQ expert

1. `SparseMoE.route` 把 hidden 投影为 `[T,256]`，再执行 top-8。
2. `moe_permute` 对路由行分组。`ExpertOffloadManager` 以 `(layer_id, expert_id)` 查 GPU slot，缺失时从 CPU 权重按批 staging 并 H2D。活跃专家超过本轮容量时分轮执行，拷贝与计算事件约束槽位复用。
3. `_project_experts` 第一次 W4A16 计算拼接的 Gate/Up，经 `silu_and_mul` 后第二次 W4A16 计算 Down。两次共享本轮 offsets 和 slot map。`moe_combine` 加权还原 token 行，再与 gated shared expert 输出相加。
4. GPTQ 实测 group size 为 128。对 `W[N,K]`，库的 packed 布局沿 K 每个 int32 放八个 4-bit 值，scales 和 zero points 沿 K 每组一项，反量化值为 `(q - zero) × scale`。共享专家、attention、GDN 等文本权重用 BF16。`--expert-slots` 调整 GPU 专家缓存，`--resident-expert-layers` 可指定层常驻。

先用同一份 INT4 权重验证全驻留与 offload，再看槽位扫描的 hit/miss、H2D 字节和 TPOT。槽位数和路由分布都影响搬运量。[MoE 层](mini_engine/model/native_qwen36.py) · [专家管理](mini_engine/model/expert_offload.py) · [GPTQ loader](mini_engine/model/load_qwen36.py) · [槽位扫描数据](reports/data/qwen36_expert_slots_20261127.json)

**练习 4** 沿测试挑一个小槽位场景，手算每轮活跃专家、需要补载的槽和输出行。跑完测试后区分量化权重的参考对拍和 offload 本身的对拍。

```powershell
.\.venv\Scripts\python -m pytest -q tests/test_gptq_bridge.py tests/test_load_qwen36.py tests/test_expert_offload.py tests/test_qwen36_int4.py
```

## 第 4 步 缓存与连续批处理

`block_size=4`，某请求页表为 `[5,2]`，逻辑位置 6 落在逻辑页 1，对应物理页 2、页内位置 2、展开写槽 `2×4+2=10`。K、V 各保存成 `[layer, physical_page, token_in_page, kv_head, head_dim]`。沿 `PrefillBatch.slot_mapping` 追到 `KVCachePool.write_slots`，再找 decode 的页表读取。[页分配](mini_engine/cache/block_manager.py) · [KV 写槽](mini_engine/cache/kv_cache.py) · [PrefillBatch](mini_engine/engine/batch.py)

| 预算 | Qwen3 Dense | Qwen3.6 MoE |
|---|---|---|
| BF16 KV payload 每 token | `2×28×8×128×2 bytes = 112 KiB` | `2×10×2×256×2 bytes = 20 KiB` |
| GDN 状态每请求 | 无 | 约 1.41 MiB 卷积尾部 + 60 MiB FP32 recurrent state |
| Prefix Cache | 共享完整只读 KV 页，可缓存边界 logits | 当前状态槽和已写入 KV 页归请求独占，混合状态 Prefix 复用列在开发路线 |

这里的数字只含张量 payload。总显存还需叠加权重、空闲页、专家槽、Graph scratch 和工作区。Dense Prefix 的缓存引用和请求引用分开，淘汰缓存项只撤销缓存引用。混合 Prefix 需要在同一 token 边界恢复 KV、卷积和 recurrent state。[PrefixCache](mini_engine/cache/prefix_cache.py) · [缓存管理器](mini_engine/cache/manager.py) · [开发路线](DEVELOPMENT_PLAN.md)

从 `runner.create_batch_runtime()` 创建会话，沿 `runtime.scheduler.add_request()` 和 `runtime.step()` 跟一次调度。`GenerationRequest` 持有 token 历史和进度，`Scheduler` 先给 decode 分配预算，再用剩余预算推进 prefill。runtime 分别执行两个阶段。Hybrid manager 加查一个 GDN 状态槽，完成、取消或异常后再释放并清零。退出时先关 runtime 再关 runner。[请求状态](mini_engine/engine/request.py) · [调度器](mini_engine/engine/scheduler.py) · [Runtime](mini_engine/engine/runtime.py) · [批处理调用示例](benchmarks/benchmark_native_batch.py)

**练习 5** 画出 A 在 decode、B 在分块 prefill 的一轮，标出各自位置、预算、新写槽和采样时机。通过测试查看释放请求后哪些页还由 Prefix Cache 引用。

```powershell
.\.venv\Scripts\python -m pytest -q tests/test_cache_manager.py tests/test_ragged_runtime.py tests/test_runtime_lifecycle.py
```

## 第 5 步 CUDA Graph 与投机解码

Dense decode bucket 固定 batch 行数、页表宽度和缓冲区地址。捕获前准备 plan 与 scratch KV 页，replay 前更新 token、position、页表和有效长度。padding 行写 scratch，活跃行用自己的页。prefill 和 CPU 调度在图外。Qwen3.6 还需要 scratch 状态槽，并把 decode 拆成多个 Graph 段。默认 offload 路径由 CPU 在段间管理专家加载。全常驻层及实验路径中的部分命中专家可纳入 Graph。[Dense Graph](mini_engine/engine/cuda_graph.py) · [Hybrid Graph](mini_engine/engine/hybrid_cuda_graph.py) · [专家 offload 性能分析](reports/PROFILING.md#qwen36-单卡性能结项)

| 路径 | Draft 来源 | 目标验证和回退 |
|---|---|---|
| Dense prompt lookup | 在 token 历史匹配最长后缀 n-gram，提议之后出现过的 token | eager 验证 draft 前缀。首处不匹配用目标 token 纠正，截断额外 KV。CLI 参数为 `--speculative prompt_lookup`。 |
| Qwen3.6 MTP | checkpoint 的 MTP 层读取主模型 hidden state 和 token embedding，每轮草拟一个 token | 验证 `[pending, draft]` 两位置，可用分段 Graph。拒绝时恢复处理完 pending 后的卷积和递推状态，并回收超出边界的 KV。 |

**练习 6** 读 Dense 的拒绝测试和混合模型的回退测试，分别标出已输出、已写入 cache、仍待验证的 token。用真实权重比较时先核对 token IDs，再看 draft 接受率、主模型调用次数和 TPOT。接近并列的 logits 对浮点舍入敏感，应记录每次对照使用的输入和输出 token。[投机循环](mini_engine/speculative.py) · [MTP 层](mini_engine/model/qwen36_mtp.py)

```powershell
.\.venv\Scripts\python -m pytest -q tests/test_speculative.py
.\.venv\Scripts\python -m pytest -q tests/test_native_qwen36.py -k "mtp_rejection and cpu"
```

用真实 Qwen3.6 权重走同一个短提示。两次都启用 Graph，只切换 MTP，对比 `token_ids` 和第二次的 `stats`。MTP 需要模型目录内的 `mtp.safetensors`。

```powershell
$model = '.\models\Qwen3.6-35B-A3B-GPTQ-Int4'
$common = @('--model', $model, '--expert-slots', '512', '--raw-prompt',
            '--prompt', 'The capital of France is', '--max-new-tokens', '8', '--cuda-graph')
$baseline = (.\.venv\Scripts\python -m mini_engine @common) | ConvertFrom-Json
$mtp = (.\.venv\Scripts\python -m mini_engine @common --speculative mtp) | ConvertFrom-Json
($baseline.token_ids -join ',') -eq ($mtp.token_ids -join ',')
$mtp.stats
```

## 第 6 步 数值验收与性能测量

按算子、模型和整条推理链三层验证。第一层对拍 shape 和数值，第二层用同权重与固定 token 对拍 logits、KV 或 GDN 状态，第三层再测真实生成。先运行 CUDA 回归。两条基准分别观测 Dense eager 与 Graph、MoE 的 GPU 专家槽位预算。

```powershell
$env:MINI_ENGINE_TEST_CUDA = '1'
.\.venv\Scripts\python -m pytest -q

.\.venv\Scripts\python -m benchmarks.benchmark_chat_graph --model .\models\Qwen3-0.6B --max-new-tokens 64 --ignore-eos --output benchmarks\results\study_dense_graph.json
.\.venv\Scripts\python -m benchmarks.benchmark_qwen36 --model .\models\Qwen3.6-35B-A3B-GPTQ-Int4 --expert-slots 512 1024 --max-new-tokens 16 --output benchmarks\results\study_moe_slots.json
```

| 指标 | 如何读结果 |
|---|---|
| TTFT | 从计时起点到首个输出 token。长 prompt 重点观察 prefill、历史 KV gather 和专家冷加载。 |
| TPOT | 首 token 之后平均每个输出 token 的时间。用实际输出长度计算，分开首次 Graph capture 和稳态 replay。 |
| 输出吞吐 | 实际输出 token 数除以执行窗口。固定请求数、输入长度和输出预算再比较。 |
| 资源与质量 | Dense 记录 Prefix 命中、页数与 KV 对拍。MoE 记录专家命中、H2D 字节、显存、状态回收和 MTP 回退。 |

Dense Graph 报告先看 `status`。若为 `comparison_not_validated`，依次检查 `first_calls.outputs_match`、`warmup`、`pairs` 和 `capture_during_measured_requests`。本手册验收中，用 `Explain KV caching.` 生成 64 token 的一次 FP16 检查里，首次 eager 和 Graph 的 token IDs 有差异，预热与计时轮一致，脚本仍拒绝给出吞吐倍率。排查时保留这份失败记录，再用固定 token 检查首次分歧处。

固定 checkpoint、输入 token、dtype、设备和预热策略。冷与热专家缓存、单请求与连续批处理分别记录。已有历史数据按各自测量日期和具体代码路径解读。[基准脚本](benchmarks/README.md) · [系统验证](reports/VALIDATION_AND_BENCHMARKS.md) · [性能分析](reports/PROFILING.md)

学完后，尝试用源码回答三个问题。为什么 prefill 就能产出第一个 token，为什么 Dense 的 Prefix Cache 不能直接用于 GDN，以及为什么默认的专家 H2D 留在 Graph 段之间。
