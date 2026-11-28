# 算子契约（engine ↔ dandan_ops）

更新于 2026-11-26。**dandan_ops 是引擎的唯一计算底座**。引擎负责模型图、缓存、调度、CUDA Graph 与权重加载。

## 1. 边界

- `mini_engine/ops.py` 是唯一导入 `dandan_ops` 的模块；`model/`、`engine/` 不出现 matmul/softmax/attention/norm。
- 缺少算子抛 `MissingOperator`（契约名 + 签名），不回落 torch。
- **KV scatter 由引擎负责**：dandan_ops 明确把页分配、所有权和写入留给引擎；`KVCachePool` 用 slot `index_copy_` 完成，不是数值 kernel。
- 引擎不再提供 CPU reference；测试直接用 dandan_ops 自带的 torch 参考路由（`backend='torch'`），CPU 也能跑。

## 2. 选择

`--ops-backend {auto,dandan}`（默认 `auto`）。两者都解析为 `DandanOps`；`ref` 已删除并显式报错。启动时 `backend_report()` 输出 `ops_backend`、`dandan_ops` 指纹和 `missing_operators`。

## 3. 当前 dense 契约（已实现）

| 契约 | dandan_ops | 调用 |
|---|---|---|
| linear | `gemm(a[M,K], b[N,K], weight_transposed=True)` | `DandanLinear` / LM head / 融合投影；`[tokens,out]` |
| embedding | `embedding(weight[vocab,H], ids[T])` | `[T,H]`，int32/int64 |
| rms_norm | `rms_norm(x, weight, eps)` | `[T,H]` |
| residual_add | `residual_add(x, residual)` | `[T,H]` |
| residual_rms_norm | `residual_rms_norm(x, residual, weight, eps)` | `(norm, summed)` |
| silu_and_mul | `silu_and_mul(gate, up)` | `[T,I]` |
| rope | `rope(q[T,Hq,D], k[T,Hkv,D], cos[T,rot/2], sin[T,rot/2])` | split-half；`rotary_dim` 可选（Qwen3.6 partial=0.25 用） |
| attention_prefill_dense | `flash_attention(q[1,Hq,T,D], k[1,Hkv,S,D], v, causal=True, query_start)` | 单请求 prefill / suffix |
| attention_prefill_varlen | `flash_attention_varlen(q[Tq,Hq,D], k[Tk,Hkv,D], v, plan)` | packed prefill；`plan=prepare_varlen_attention(q_lengths, kv_lengths, query_starts)`；引擎按请求 gather 历史 KV 后拼成 dense packed |
| attention_decode_paged | `paged_attention(q[B,Hq,D], k_cache, v_cache, plan)` | `plan=prepare_paged_attention(block_tables, context_lens, num_blocks, block_size)` |
| sample | `sample(logits[B,vocab], temperature, top_k, top_p)` | greedy 在图内安全；非 greedy 走库内 torch 路由 |

几何约束（由库校验）：head_dim ∈ {64,128,256}；CUDA 需要 SM80+、FP16/BF16；KV 布局 `[layer,page,block,kv_head,head_dim]`；`block_tables` 未用列为 `-1`。

## 4. 引擎侧的处理

- **decode plan**：`DandanOps.prepare_decode` 在每步/每个 Graph bucket 外创建或更新 `PagedAttentionPlan`；capture 期间不更新。`DecodeGraphBucket` 在 capture 前准备固定 plan，replay 前用 host metadata 更新，图内只读计划缓冲。
- **KV 写入**：`KVCachePool.write / write_slots / write_batch` 用 `index_copy_`；capture 期间跳过 D2H 校验（`_capturing()`）。
- **rope**：引擎把单请求的 `[T,1,rot/2]` 压成 `[T,rot/2]` 再交给库。
- **varlen prefill**：引擎对 `start>0` 的请求用 `cache.gather` 拼历史 KV；这是数据搬运，不参与数值。

## 5. Qwen3.6-35B-A3B 文本模型图

算子库 v4 提供下列接口，BF16 MoE 和 GDN 路径已用于 eager 文本模型图。量化加载与专家 offload 的验收见 [开发路线](../DEVELOPMENT_PLAN.md)。

| 契约 | 说明 |
|---|---|
| `paged_attention` / `rope` | 复用 D256、GQA 16:2 与 `PagedAttentionPlan`。引擎透传 `rotary_dim=64` |
| `rms_norm_zero_centered` / `rms_norm_gated` / `sigmoid_mul` | 分别接 Qwen3.6 的 zero-centered norm、GDN 输出 norm 与 sigmoid 门控 |
| `moe_router_topk` → `moe_permute` → `moe_combine` | 目标 256 experts、top-8。router 返回 int32 IDs 和 FP32 权重。permute 返回 BF16 `[T·k,K]`、int32 offsets `[E+1]` 与逆置换。combine 用逆置换和 FP32 权重归并，可加共享专家输出 |
| `grouped_gemm_w4a16` | BF16 packed activations，权重槽为 `packed[S,N,ceil(K/8)]`、`scales/zeros[S,N,ceil(K/g)]`，分别用 int32、FP32 和 int32。`slot_map[E]` 为 int32，执行中的专家映射到有效 GPU 槽。gate/up 和 down 共用本轮映射 |
| `gdn_causal_conv` / `gdn_chunk_prefill` | 前者在每段左侧补零，续块由引擎拼上卷积历史并裁掉前置输出。后者原地更新 FP32 recurrent state。eager 模型按 host query offsets 对每个请求分别执行 GDN prefill |
| `gdn_conv_update` / `gdn_recurrent` | decode 原地更新连续的 BF16 conv state 与 FP32 recurrent state。引擎用 `HybridCache` 管理槽位。batch decode 收集任意顺序的请求状态，并在计算后写回 |
| `QuantizedLinear` / `from_gptq` | CUDA W4A16 已在库侧提供。GPTQ 接入前校验分组顺序、pack 轴和 `qzeros` 约定。当前转换器拒绝标准连续分组 `g_idx=arange(K)//group_size`，需先修正转换器，或在 loader 校验等价后省略 `g_idx` |

专家 offload 在引擎侧管理 CPU 权重、GPU 槽位和搬运事件。算子根据设备端 offsets 和 slot map 消费已就绪的槽位。`moe_combine` 的 FP32 加权归并与 HF eager 的舍入点可能不同，接入验收单独比较 router 权重、专家输出和最终 logits。

## 6. 版本

算子库负责校验自身 Python 包与二进制是否配套。引擎按模型检查 Python API 和实际 CUDA 注册，依赖报告记录扩展返回的契约版本。本机通过 v4 验收。Qwen3.6 图在构造时检查所需 Python API，在创建 CUDA cache 时检查 GPU 和 CUDA 注册。
