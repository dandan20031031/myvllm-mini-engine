# 推理引擎架构与实现

当前覆盖 Windows 11 单 GPU 上的 Qwen3-0.6B 和 Qwen3.6-35B-A3B GPTQ。引擎管理模型图、缓存、调度和 CUDA Graph，`dandan_ops` 提供数值算子。下文调用链以 dense Qwen3 为例。[运行命令](../README.md) · [开发路线](../DEVELOPMENT_PLAN.md) · [验证报告](VALIDATION_AND_BENCHMARKS.md)

## 调用链与代码入口

```text
启动: __main__.main -> cli -> RunnerConfig -> NativeQwen3Runner.from_pretrained

CLI / Chat -> NativeQwen3Runner.generate_incremental -> NativeQwen3 / DecodeGraphBucket

batch / 实验脚本 -> NativeBatchRuntime.step -> Scheduler
                              |                 |
                         NativeQwen3        GenerationRequest
                              |                 |
                         KVCachePool <- KVCacheManager -> BlockManager / PrefixCache

共同后端: mini_engine.ops -> dandan_ops
```

两条生成路径共享模型、KV与算子实现：CLI/Chat直接执行单请求循环，batch/实验脚本经调度runtime执行；不能把示意图理解为所有入口已收敛到同一个执行循环。Python调用以`NativeQwen3Runner`和它创建的batch runtime为执行入口。

| 入口 | 职责 |
|---|---|
| `mini_engine/config.py`、`cli.py` | RunnerConfig静态约束、共享启动参数与转换；不执行模型加载或请求调度 |
| `mini_engine/__main__.py` | 应用参数、启动/退出 |
| `mini_engine/ops.py` | 解析 dandan_ops 接口、校验设备能力和算子注册，缺失算子时抛出 `MissingOperator` |
| `mini_engine/model/native_runner.py` | 加载、硬件/后端能力校验、单请求生成、创建batch会话、Chat Graph生命周期 |
| `mini_engine/model/outputs.py` | 原生增量生成的结果值类型 |
| `mini_engine/model/native_qwen3.py` | Embedding、Q/K RMSNorm、RoPE、GQA、SwiGLU及prefill/decode/suffix forward |
| `mini_engine/cache/` | 物理页引用、完整prefix索引、`KVCacheManager`容量策略与KV tensor |
| `mini_engine/engine/request.py`、`scheduler.py`、`runtime.py` | 请求状态、token预算与调度策略、decode优先执行、采样与回收 |
| `mini_engine/engine/batch.py` | PrefillBatch的packed query边界、绝对位置、页表/写槽与共享页校验 |
| `mini_engine/engine/cuda_graph.py` | 固定形状bucket、scratch页、capture/replay、paged plan |
| `mini_engine/speculative.py` | 单请求greedy投机、提案与验证、KV逻辑回退 |

### 启动与接口边界

启动参数由`add_runner_arguments()`统一注册，经`runner_config_from_args()`生成不可变`RunnerConfig`，再由`runner_kwargs()`转换为既有`from_pretrained()`参数。配置仅校验静态组合；CUDA设备、算子库版本及模型head_dim等能力检查继续在runner/backend执行。CLI保留提示长度、输出预算和投机参数。

`IncrementalGenerationResult`位于`model/outputs.py`。Transformers参考适配器仅保留验收脚本使用的`generate()`，权重加载流程不变。CLI直接运行单请求生成；批处理由runner创建的batch runtime执行，不经过独立服务进程。

本地 Qwen3.6 GPTQ 由 `NativeQwen36Runner` 和独立的 checkpoint 加载器启动。Full Attention 使用分页 KV，Gated DeltaNet 使用独立的卷积尾部和 recurrent state 槽。连续批处理的准入同时检查页和状态槽，分段 Graph 在图外处理专家补载。单请求 MTP 拒绝草稿时恢复 GDN 状态，并回收超出提交边界的 KV 写入。[Qwen3.6 模型执行与状态所有权](../DEVELOPMENT_PLAN.md#qwen36-35b-a3b-接入与单卡性能结项)

2026-10-26整理移除未进入真实Chat/调度路径的早期`LLMEngine`/`EngineConfig`门面，不保留同名空壳。原Python调用方改用`from mini_engine.model import NativeQwen3Runner`，由`from_pretrained()`加载，单请求使用`generate_incremental()`，调度执行使用`create_batch_runtime()`；按下文资源边界关闭会话。CLI启动入口保持不变，底层`Scheduler`、cache与原生模型仍可直接用于测试/实验。

2026-11-25删除HTTP/SSE服务层（原`mini_engine/serving/`、`mini_engine/server.py`及其测试和负载客户端），项目收敛为CLI与Python batch runtime两条入口；历史报告中的HTTP/SSE结果保留原有测量日期和范围。

文档入口收敛为README、开发路线与主题报告，重复项目总览、阶段Markdown和一次性迁移快照退出活动目录。整理前的工作区原字节备份于忽略的`build/archive/structure_cleanup_20261026`；Git仍保留历史实现与实验来源。主题报告和支持既有结论的JSON保留原有证据范围，不因文件减少而重算或升级性能结论。

## 三层模块边界（Sequence / KV / Scheduler）

请求状态、KV容量策略与调度策略拆成三个模块，依赖方向单向：`Scheduler -> Sequence/KV`，`Executor(runtime) -> Scheduler/Model/KV`；KV层不反向依赖调度器或模型。接口与vLLM V1的职责划分对应，但类名和调用范围按单GPU项目收敛。

| 模块 | 文件 | 职责 | vLLM V1对应 |
|---|---|---|---|
| Sequence | `engine/request.py` | 状态机、token历史、`num_computed_tokens`/`num_scheduled_tokens`、块表句柄 | `Request`（V0 `Sequence`/`SequenceGroup`） |
| KV | `cache/block_manager.py` | 物理页、引用计数、按需增长/截断 | `BlockPool`、`BlockAllocator` |
| KV | `cache/prefix_cache.py` | 完整token块索引与LRU pin | prefix caching allocator的hash索引 |
| KV | `cache/manager.py` | `get_computed_blocks`、`allocate_slots`、`ensure_free/evict`、`free` | `KVCacheManager`（引用计数与淘汰策略） |
| KV | `cache/kv_cache.py` | `[layer, block, token, head, dim]` tensor | `KVCache` |
| Scheduler | `engine/scheduler.py` | token预算、decode优先、准入预留、`SchedulerOutput` | `Scheduler` + `SchedulerOutput` |
| Executor | `engine/runtime.py` | 模型forward、采样、Graph、异常回收 | `Executor`/`GPUModelRunner` |

边界规则：

- Scheduler只调用`KVCacheManager`，不直接持有`PrefixCache`，也不修改`request.block_ids`；块表由manager经`set_block_table`写入。
- Prefix查询与LRU淘汰原先通过`runtime`向`scheduler`注入`prepare_request`/`evict_cache`回调实现，形成双向耦合；现在统一由KV manager持有，runtime与scheduler共享同一个manager，`Scheduler`不再有回调字段，关闭会话也不需恢复钩子。
- `Runtime`不再自行做prefix判定，`admit_prefix()`只转调`get_computed_blocks()`；KV边界只有一处。会话传入的`PrefixCache`必须与manager同一`BlockManager`，否则在构造时拒绝。
- Sequence不导入cache/scheduler/model；调度与执行都只通过其方法读写状态。
- 仍保留的耦合：`SchedulerOutput`以请求元组表示工作，runtime读取`prefill_start/end`；调度器在准入失败时抛`MemoryError`并决定错误语义；尚无preemption/recompute与CPU-GPU overlap。后续若要接入统一混合批次或抢占，只需要替换`Scheduler`和`SchedulerOutput`，KV层与Sequence层不改动。

### 算子边界

模型图与数值实现已完全分离：[`ops.py`](../mini_engine/ops.py) 是唯一导入`dandan_ops`的模块，`model/`与`engine/`只调用`self.ops.<op>`，不出现matmul/softmax/attention；引擎自有kernel、torch reference与参考量化实现已于2026-11-25删除。

dense契约：`gemm`、`embedding`、`rms_norm`、`residual_add`、`residual_rms_norm`、`silu_and_mul`、`rope`、`flash_attention`、`flash_attention_varlen`、`paged_attention`、`sample`。缺算子抛`MissingOperator`并给签名，不回落torch；dandan_ops自带`backend='torch'`参考路由，CPU测试也走库内参考。

分页decode使用`prepare_paged_attention`产生的`plan`：runtime每步在capture外创建/更新，`DecodeGraphBucket`在capture前准备固定plan、replay前用host metadata更新，图内只读计划缓冲。packed prefill由引擎按请求gather历史KV，再调用`flash_attention_varlen`。KV页写入是引擎拥有的数据搬运（`KVCachePool` slot `index_copy_`），capture期间跳过D2H校验。完整签名、布局与下一阶段MoE/GDN契约见[算子契约](OPERATOR_CONTRACT.md)。

## KV所有权、Prefix与调度

KV布局为 `[layer, physical_block, token_in_block, kv_head, head_dim]`。`BlockManager`管理allocate/attach/grow/pin/unpin/truncate，`KVCachePool`保存tensor；请求引用与Prefix Cache引用独立。LRU淘汰只撤销缓存pin，活跃请求持有的页继续有效。

Prefix仅共享完整block。部分命中从 `position=prefix_len` 计算suffix；完全命中且有对应边界logits时跳过forward。非对齐prompt保存最后一个完整block末尾那一行logits；不能把整个prompt末尾logits挂在较短的prefix key上。admission重新查询缓存，避免等待期间淘汰导致旧页号失效；替换entry先pin新页再unpin旧页。完整共享页不写回。

每轮先执行decode，再用剩余 `max_num_batched_tokens` 预算推进prefill；`prefill_chunk_size`限制单请求chunk。decode超预算时轮转。调度器按请求最大KV需求做保守虚拟预留，物理页按需分配；永久超容量请求报错，暂时不足等待。最终输出token不再送回模型，KV需求为 `prompt_len + max_new_tokens - 1`。EOS、取消和执行/采样异常均释放请求引用。

模型接口 `model(suffix_ids, cache, block_ids, position=n)` 默认返回 `[suffix_length, vocab_size]`。当输入为单 token 且 `position > 0` 时使用 paged decode。Prefill 与多 token suffix 复用 packed 路径，按请求 gather 历史 KV，再调用 dandan_ops 的 varlen attention。

## Ragged Prefill与选择性LM head

同轮多个chunk不补齐到最大prompt长度，而是拼成`[total_query_tokens, hidden_size]`执行Embedding、投影、Norm和MLP。attention仍按请求分界：一个请求只能看到自己的历史KV，以及当前chunk中不晚于query绝对位置的key。不同prefix长度不改变这一隔离规则。

```text
Scheduler.prefill ranges -> NativeBatchRuntime.prefill_step
                                    |
                       PrefillBatch.from_sequences
                                    |
           NativeQwen3.forward_prefill_batch / B1 public forward
                                    |
           packed Embedding -> QKV/Norm/RoPE -> flat KV scatter
                                    |
              gather KV per request -> dandan_ops varlen attention
                                    |
                    packed O projection / Residual / MLP
                                    |
             selected query rows -> final Norm / LM head -> Prefix / sampling
```

`engine/batch.py`将CPU调度结果转为一次执行的只读metadata。构造前在host校验请求数量、token/页范围、容量、重复写槽和共享页写入；允许完整只读prefix页共享，禁止任一请求写本批其他请求引用的页。公开模型入口校验metadata与cache/model匹配，逐层CUDA调用使用可信metadata，避免逐层device-to-host检查。

| Metadata | 形状与含义 |
|---|---|
| input_ids / positions | `[T]`；真实query token及逐请求绝对位置，不使用flatten后的全局序号作RoPE位置 |
| cu_seqlens_q | `[B+1]`；每请求在packed Q中的起止，`T=sum(query_lengths)` |
| query_starts / context_lens | `[B]`；本轮前已有KV长度与本轮后总长度，后者等于start+query length |
| block_tables / slot_mapping | `[B,max_blocks]`与`[T]`；读历史的逻辑页表，以及新KV的物理写槽 |
| host tuples | query_lengths、query_offsets、starts、block_ids；用于结果映射与dense reference，不把Q边界误当历史KV边界 |

对请求r的新query i，位置为`starts[r]+i`，写槽为`block_tables[r, position//block_size]*block_size + position%block_size`。引擎`KVCachePool.write_slots`一次提交所有新K/V；packed prefill按请求gather已有KV后拼成dense packed，交给`dandan_ops.flash_attention_varlen`，由库应用各自的绝对causal上界。

decode使用`dandan_ops.paged_attention`与持久`PagedAttentionPlan`，直接读物理页。显式dense/`cuda`/`math`等旧prefill分支已删除；`--ops-backend`只接受`auto|dandan`，旧`--*-backend`参数仍被接受但不再选择实现。

选择性输出通过`logits_rows`指定packed query行，先选hidden rows再执行final Norm和LM head。CLI普通生成只需prompt末行；runtime取完成prompt的末行与本轮最新完整Prefix边界行的并集，保留行号到请求的映射。空选择仍执行decoder与KV写入，但跳过final Norm/LM head；未完成prompt不采样，启用Prefix时中间chunk仍可能为边界缓存计算logits。精确Prefix命中没有新query，留在packed batch外直接使用已缓存logits。

`forward_prefill_batch(batch, cache, logits_rows=...)`通过Module调用进入公开forward，保留模型hook；B1保留原单请求hook/position语义。旧`forward(input_ids, cache, block_ids, position=...)`默认完整logits不变，reference和投机验证继续使用；不具备新batch接口的外部reference runner仍走兼容执行协议。packed阶段发生无法归因的异常时中止本轮相关chunks并释放请求引用；已共享的prefix页只读。

正确性、资源归还与三路径forward消融见[验证报告](VALIDATION_AND_BENCHMARKS.md)和[ragged摘要](data/ragged_prefill_summary.json)。消融分别固定B1完整logits、B1末行logits、packed末行logits；仅测预建metadata后的forward，不等同于TTFT或生成TPS。Graph仍只覆盖decode，本轮未把ragged prefill捕获进图。FP16合批的严格逐元素KV阈值仍未通过，多请求时间仅作探索，不发布正式倍率；短输出一致不能证明batch invariance，选择性LM head也未观察到稳定延迟收益。

## CUDA Graph与投影融合

Graph bucket固定batch size、block table宽度和tensor地址，与KV物理block是不同概念。`DecodeGraphManager`选择能容纳活跃请求的bucket；replay更新metadata后重放decode forward。CPU调度和请求进出仍在图外；新建batch Graph和单请求Chat Graph均捕获greedy采样，非greedy batch采样使用logits在图外处理。

CLI/Chat默认eager，显式`--cuda-graph`进入`generate_incremental(use_cuda_graph=True)`。先运行prefill并采样首token；若还需decode，再通过`_chat_bucket()`延迟capture，后续调用`replay_metadata(..., sample=True)`得到图内argmax token。`item()`只传回token用于EOS与文本处理，不再额外逐token进行device-wide同步。首轮EOS或只生成1 token时不capture；首次capture开销计入该请求的total/TPOT，热启动benchmark单独排除首次调用。

单请求一次预留`prompt_len + max_new_tokens - 1`所需物理页，跨页decode不需grow或修改表。runner保留B1 manager和一页独立scratch，跨Chat轮次与`/clear`复用bucket；每次请求的live页在finally释放，CLI退出调用`close()`同步并释放Graph与scratch。`/clear`清空消息历史；多轮仍会重新prefill完整消息，不表示会话KV复用。

每个bucket持有固定GPU metadata和pinned CPU staging。token/position合并为一次H2D copy，block table内容不变时跳过其H2D；活跃行减少或表变短时补齐scratch与-1。下一次复用host staging前等待上次H2D event；跨stream使用等待旧stream完成。输出仍为固定buffer视图。batch runtime直接提交Python metadata，不再先构造临时GPU token/position/table再拷入bucket。`profile_native_batch.py`同时标记旧`replay`和新`replay_metadata`入口。

capture本身也会写KV，必须使用与live页分离的scratch页；每个inactive slot的第0列指向不同物理页，padding context_len为1。Graph返回固定logits buffer的视图，跨replay保存或对拍时需clone。切换后端/权重需重新capture。公开入口保留metadata检查，可信Graph路径只跳过会同步到CPU的检查；CUDA launch错误检查已恢复并通过capture/replay回归，旧阶段“关闭launch检查”的说明不再适用。

Dense Qwen3 的投影融合沿输出维拼接 Q/K/V 或 Gate/Up 权重，一次 dandan_ops GEMM 后 split。Q/K norm、RoPE、KV 写入和 SiLU×Up 仍分别执行。

## 算子后端（dandan_ops）

引擎不再编译或保留自有CUDA kernel、torch reference与参考量化实现。`dandan_ops`独立安装、按需导入，提供：

| 类别 | 当前实现 |
|---|---|
| Linear | `gemm`（FP16/BF16，cuBLAS/HGEMM，按形状选择route）；引擎只负责`[out,in]`权重与投影融合 |
| Elementwise/data | `rms_norm`、`residual_add`、`residual_rms_norm`、`silu_and_mul`、`embedding`、`rope`（split-half，支持partial rotary） |
| Attention | `flash_attention`（dense prefill/suffix）、`flash_attention_varlen`（packed prefill）、`paged_attention`（decode + plan）；head_dim 64/128/256、GQA、SM80+ |
| Sampling | `sample`；greedy在图内安全，非greedy走库内torch路由 |
| 量化 | Qwen3.6 加载 GPTQ INT4 routed experts，dandan_ops v4 提供 grouped W4A16；其他文本权重以 BF16 加载 |
| KV写入 | **引擎负责**：`KVCachePool`用slot `index_copy_`写页；dandan_ops只读cache |

启动时`backend_report()`记录`ops_backend`、dandan_ops源码/二进制SHA256与`missing_operators`；`validate_dandan_runtime`要求CUDA、FP16/BF16、SM80+。CPU开发/测试使用库内`backend='torch'`路由，不需要引擎参考实现。历史kernel性能与数值结论保留在[验证报告](VALIDATION_AND_BENCHMARKS.md)，不代表当前实现。

## Greedy投机解码

`prompt_lookup()`匹配历史后缀的最长ngram，同长度优先最近位置，复制其后已有token。`generate_speculative()`先正常prefill输出首token，再将 `[pending_token, draft...]` 一次送目标模型；接受连续匹配草稿，首处拒绝输出纠正token，全接受则输出bonus。无命中退回普通greedy；草稿长度受剩余输出预算限制，为纠正/bonus预留位置。

拒绝后仅保留pending和已接受草稿的逻辑KV前缀；`truncate`归还完整尾页，保留页内旧内容由后续forward覆盖，attention不得读取逻辑长度之外。EOS、长度上限和异常清理同样生效。`AcceptanceBudget`使用最近8个有提案轮次的接受比例调整预算，没有模型置信度信号。

目前为单请求eager、无额外draft模型；未接随机分布校正、batch/Graph投机或训练型draft。多token验证成本和浮点舍入均需独立评估，不能从greedy短样例推导通用质量与收益。

## 资源生命周期

资源按执行会话明确关闭：

| 所有者 | 创建与清理边界 |
|---|---|
| runner | 持有模型、BlockManager和KV tensor；单请求finally释放live请求页，runner.close同步并清理Chat Graph/scratch |
| batch runtime | 持有本会话scheduler与KV manager状态；close先同步设备，再abort waiting/running、清除Prefix pin、退休自有Graph bucket、释放自建scratch |
| 外部Graph调用方 | 显式传入的Graph manager和padding页为借用；runtime不整体清空外部manager或释放外部页，仅退休绑定本会话自有scratch的bucket并恢复被暂替的旧bucket |
| 入口 | CLI入口finally关闭runner；benchmark与validation脚本在计时或断言范围之外关闭runner和runtime |

runtime.close可重复调用，关闭后不再接受step；它不销毁runner的模型权重和KV tensor。外部仍持有的退休bucket引用不能继续replay。共享manager/allocator不得由两个runtime并发使用，复用runner前须先关闭前一会话；CUDA kernel执行完毕才可完成清理。启动中途失败也走入口finally，创建batch会话失败时释放已分配的自有scratch。

`benchmark_native_batch.py`、`profile_native_batch.py`与`validate_system_extensions.py`也采用相同关闭接口，不再操作Graph scratch的内部owner名称。benchmark重复间仍清空Prefix以固定工作量，最终close在计时之外；profiler先退出插桩上下文、恢复方法和hook，再关闭runtime。注入构造、分词、执行错误的回归验证了这些边界。

## 与Nano-vLLM、MiniVLLM的主要对照

两者同时作为**架构、源码与性能对照对象**。功能对照基于固定提交的实际执行分支；性能另按模型、硬件、dtype、KV预算、输入token、采样与计时边界验收，不能从README吞吐或同名功能推导速度结论。2026-11-25起本项目数值算子改由dandan_ops提供；下表“本项目”列描述引擎结构，kernel级描述与旧性能数据属于引擎自有kernel时期。

2026-10-26重新核对本项目`fe61183`与下列固定源码。新增Ragged Prefill、选择性LM head及目录精简已纳入比较，不再使用“本项目尚无ragged”的旧结论。上游GitHub README已重新读取，但远端HEAD查询受网络/限流影响，所以下表是固定版本审计，不声明覆盖滚动最新版。Mini的upstream、Windows分支和未提交工作树分别记录。

| 对照版本 | 固定依据与本地差异 |
|---|---|
| Nano-vLLM upstream | [`bb823b3e`](https://github.com/GeeeekExplorer/nano-vllm/commit/bb823b3e06983d71485a8e1f23715ebd87d98ef8)，本地`nano-vllm`的`origin/main`快照；不是滚动latest声明 |
| Nano-vLLM本地 | `7074c1885c2e2e233822556cddde23044da40e82`，在上述版本上添加CPU测试、延迟导入和类型导入调整；GPU模型、attention和runner未改，不代表已适配Windows |
| MiniVLLM upstream | [`00db3b477`](https://github.com/Wenyueh/MinivLLM/commit/00db3b477f33be1de91400483ae7d210c4d61868)；源码依据`git show REV:path`，不使用该checkout中未提交的Windows/Graph改动冒充upstream |
| MiniVLLM本地Windows分支 | [`59466f60`](https://github.com/dandan20031031/MinivLLM/commit/59466f60ac82d388b2cfd8d9805a2090c33fd7a1)，增加gloo单进程回退、Windows/sm_120依赖与Graph修复；不是upstream原样执行。该checkout的README另有未提交编辑，不纳入源码结论 |
| 本项目 | `fe61183f853a8187fce667fdd3c0a8acff20d235`；包含packed/paged prefill、选择性LM head和目录精简，原生入口为NativeQwen3Runner与closeable NativeBatchRuntime |

### 按实际计算与资源路径比较

| 对照点 | Nano-vLLM固定版本 | MiniVLLM固定版本 | 本项目当前实现 |
|---|---|---|---|
| 模型执行与投影 | 自有Qwen3 forward，默认合并QKV与Gate/Up；[`Qwen3模型`](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/models/qwen3.py#L42) | 自有Qwen3/Llama模型和合并投影；[`模型入口`](https://github.com/Wenyueh/MinivLLM/blob/00db3b477f33be1de91400483ae7d210c4d61868/src/myvllm/engine/model_runner.py#L29) | 原生dense Qwen3；QKV、Gate/Up融合可选，保留未融合与reference对拍路径 |
| 权重加载 | 直接逐safetensors文件/参数加载，参数上的loader处理融合和TP；[`loader`](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/utils/loader.py#L12) | 直接读safetensors，但先收集CPU权重字典，再映射/拼接；[`loader`](https://github.com/Wenyueh/MinivLLM/blob/00db3b477f33be1de91400483ae7d210c4d61868/src/myvllm/utils/loader.py#L54) | HF加载浮点模型后通过meta/assign复用参数storage；尚无独立低峰值分片加载器 |
| Prefill与decode attention | Triton写KV；prefill调用外部FlashAttention varlen，decode调用其paged KV接口；[`Attention.forward`](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/attention.py#L59) | 自有Triton varlen prefill与paged decode；[`Attention.forward`](https://github.com/Wenyueh/MinivLLM/blob/00db3b477f33be1de91400483ae7d210c4d61868/src/myvllm/layers/attention.py#L493)；不是调用相同外部FlashAttention库 | Windows CUDA paged decode与flat KV写入；CUDA prefill已直接读paged历史，其他后端逐请求dense attention；不等同外部varlen Flash |
| Ragged与chunked prefill | flatten多个请求，准备cu_seqlens和绝对位置；每轮仅首条序列允许被token预算切块，prefix时提供block tables；[`prepare_prefill`](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L129) | 支持多请求flatten的varlen prefill；调度仍要求整条prompt满足token预算，所读版本无chunk进度协议；[`prepare_prefill`](https://github.com/Wenyueh/MinivLLM/blob/00db3b477f33be1de91400483ae7d210c4d61868/src/myvllm/engine/model_runner.py#L265) | chunk进度接入PrefillBatch，投影/MLP合批；CUDA attention按请求边界直接paged执行，显式dense后端仍逐请求attention；完整Prefix命中留在batch外 |
| 调度与显存压力 | prefill优先，有prefill则该轮不decode；decode缺页时preempt并回队重算；[`Scheduler`](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L30) | prefill优先、prefill/decode分轮，decode压力下抢占；另有永久超容量/无进度保护；[`Scheduler`](https://github.com/Wenyueh/MinivLLM/blob/00db3b477f33be1de91400483ae7d210c4d61868/src/myvllm/engine/scheduler.py#L21) | decode优先，剩余预算推进prefill；按最坏输出增长做保守准入，淘汰Prefix pin；无安全preemption/recompute |
| Prefix真实语义 | chained xxhash、token复核与页引用；释放请求后可保留空闲页hash供后续复用；最后一block不直接当完整命中；[`BlockManager`](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py#L35) | 有hash/refcount结构，但释放页时清token_ids，完成请求不能成为后续warm prefix；prefill只处理本轮新K/V，不能据metadata字段宣称完整paged prefix复用已验收；[`释放与约束`](https://github.com/Wenyueh/MinivLLM/blob/00db3b477f33be1de91400483ae7d210c4d61868/src/myvllm/engine/block_manager.py#L59) | 独立PrefixCache、完整block tuple索引、LRU/refcount；缓存边界logits，精确命中可跳过forward；当前是线性最长前缀查找 |
| CUDA Graph边界 | 按batch分桶捕获transformer hidden-state forward；LM head、随机采样在图外；[`run_model/capture`](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L195) | upstream与Windows固定提交均为hidden-state Graph，LM head/采样在图外；Windows提交修正bucket选取、padding slot和capture初始化；[`Windows修复`](https://github.com/dandan20031031/MinivLLM/blob/59466f60ac82d388b2cfd8d9805a2090c33fd7a1/src/myvllm/engine/model_runner.py#L354) | batch与block表宽度分桶；捕获完整decode logits并可包含greedy sampling，固定metadata与独立scratch；prefill、CPU调度仍在图外 |
| Prefill的LM head行数 | 每请求仅取最后hidden row再投影词表；[`ParallelLMHead`](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/embed_head.py#L56) | 同样选择cu_seqlens_q标识的末行；[`ParallelLMHead`](https://github.com/Wenyueh/MinivLLM/blob/00db3b477f33be1de91400483ae7d210c4d61868/src/myvllm/layers/embedding_head.py#L70) | 生成已选择末行与必要Prefix边界行；空选择不执行LM head；默认完整logits继续供reference和投机验证 |
| 采样 | temperature softmax/exponential随机采样，所读SamplingParams明确拒绝greedy；[`采样约束`](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/sampling_params.py#L4) | 同类compiled随机采样，所读版本也拒绝temperature=0；[`采样约束`](https://github.com/Wenyueh/MinivLLM/blob/00db3b477f33be1de91400483ae7d210c4d61868/src/myvllm/sampling_parameters.py#L4) | greedy与Torch temperature/top-k/top-p；CUDA采样仅greedy。公平比较需明确采样适配，不能混用不同模式再比较输出一致性 |
| 量化与服务范围 | 所读源码为浮点离线generate、TP与共享内存worker；未见INT4/FP8量化执行或OpenAI/SSE服务路径 | 所读源码为浮点离线引擎、Qwen3/Llama与TP；未见对应量化执行或OpenAI/SSE服务路径 | dandan W4A16实际计算、其他低比特reference；单GPU，batch runtime支持取消/异常回收，另有单请求greedy prompt lookup投机 |
| Windows与依赖 | spawn启动，但TP1也无条件NCCL；强制Triton和flash-attn；[`runner`](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L26)、[`依赖`](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/pyproject.toml#L14) | upstream同样无条件NCCL，依赖含vllm；Windows分支增加gloo单进程回退和triton-windows/cu128配置，未移除Triton；[`upstream`](https://github.com/Wenyueh/MinivLLM/blob/00db3b477f33be1de91400483ae7d210c4d61868/src/myvllm/engine/model_runner.py#L26)、[`Windows依赖`](https://github.com/dandan20031031/MinivLLM/blob/59466f60ac82d388b2cfd8d9805a2090c33fd7a1/pyproject.toml#L7) | Windows原生MSVC/Ninja CUDA，不依赖NCCL、Linux、WSL或Triton；dandan_ops是可选独立库 |

上述对照不把“源码中存在分支”等同“已完成本机性能验收”。Nano-vLLM本地CPU测试提交不解决NCCL/attention依赖；MiniVLLM的upstream、Windows提交、其他Graph/benchmark工作树也不能合并成一个未注明版本的结果。性能测试记录被测commit、dirty diff、平台适配、后端与图内范围；对照依赖单独隔离，不作为本引擎新增运行依赖。

2026-10-26另核对Mini主checkout的未提交改动：它新增`capture_logits`，单卡默认把LM head也放进Graph，随机采样仍在图外。该工作树不是干净upstream或`59466f60`，不能用它的行为覆盖上表固定版本，也不能笼统声称“所有本机Mini Graph均不含LM head”。`MinivLLM-pr:46b8bf86`与`MinivLLM-bench:0ded3fd2`也是基于upstream的并列提交，未自动合并Windows、Graph和实验改动。

精度适配同样属于执行契约。Mini固定源码的默认构造是FP32；直接将默认dtype改为FP16会让`base=1e6`的RoPE inverse frequency计算溢出。当前环境CPU探测为FP32时64/64频率非零，FP16时仅1/64；其FP32 cos/sin cache还会把未编译rotary输出提升为FP32。需要独立适配和teacher-forced验收，不能只以checkpoint或启动参数标记FP16。该探测没有修改Mini代码或验证其完整模型质量。

本次定位：Nano强调极简离线推理和TP执行；Mini沿用相近引擎结构并自行实现Triton attention；本项目强调Windows原生CUDA、单卡batch执行、可选W4A16、Prefix边界语义和资源关闭。系统功能覆盖较广，仍需强化高性能prefill、压力下的并发利用率、量化质量与可比较的端到端数据。

### 源码对照后的落地与继续优化

1. **Prefill选择性词表投影已落地**：保留默认完整logits接口，生成选择末行和必要Prefix边界行。继续分别计量行选择与合批收益，评估不同上下文、batch与词表投影尺寸；不从减少行数直接推导端到端倍率。
2. **CUDA ragged/paged prefill已落地**：使用flatten queries、cu_seqlens、绝对位置和KV slots，直接读取历史页。其他后端仍逐请求dense attention；后续按profiling评估CUDA tile/融合、算子库varlen支持与更广形状，不把所有后端都标为相同覆盖。
3. **控制比较变量**：两者均有投影融合、不同Graph范围和随机采样；先统一模型/dtype、token工作量、缓存冷暖与可解释的采样模式。性能结果放在验证报告；这里的架构取舍不替代benchmark。

## 与vLLM、SGLang的框架及源码对照

2026-10-25按项目范围调整：两者只作结构与代码设计参考，主要架构及性能对照对象为Nano-vLLM与MiniVLLM。以下是源码阅读结论，不是安装、移植、运行或速度验证；不比较代码行数，也不将同名功能视为同等覆盖。

为避免main漂移，固定所读版本：vLLM [`5f63ea46`](https://github.com/vllm-project/vllm/commit/5f63ea461ccd567ece6f50dd3701430c0f321039)，SGLang [`773cb938`](https://github.com/sgl-project/sglang/commit/773cb938fe9484a8f7e7e46fb1b1fe96412c59ed)。本地依据为阶段29提交`66dc76d`；后续源码变更需重新核对路径与配置分支。

### 先看职责分工

vLLM V1把请求处理、EngineCore调度、Executor/Worker和ModelRunner分层；Executor也有单进程实现，不应理解为只能多卡。SGLang Python SRT围绕TokenizerManager、Scheduler、ScheduleBatch/ForwardBatch、ModelRunner组织工作，normal/overlap是不同执行模式。进程与通信设计服务于更大的模型、设备和部署范围；我们的单GPU执行保持同进程，先借鉴接口边界。[vLLM架构说明](https://docs.vllm.ai/en/latest/design/arch_overview/)、[SGLang服务入口](https://github.com/sgl-project/sglang/blob/773cb938fe9484a8f7e7e46fb1b1fe96412c59ed/python/sglang/srt/entrypoints/engine.py#L892)

| 对照点 | vLLM所读实现 | SGLang所读实现 | 本项目当前实现与取舍 |
|---|---|---|---|
| 请求执行 | [`EngineCore.step/step_with_batch_queue`](https://github.com/vllm-project/vllm/blob/5f63ea461ccd567ece6f50dd3701430c0f321039/vllm/v1/engine/core.py#L657) 经Executor执行，支持非阻塞调用与在途批次 | [`Scheduler.event_loop_normal/overlap`](https://github.com/sgl-project/sglang/blob/773cb938fe9484a8f7e7e46fb1b1fe96412c59ed/python/sglang/srt/managers/scheduler.py#L1995) 管接收、选批、执行与结果处理 | [`NativeBatchRuntime.step`](../mini_engine/engine/runtime.py) 由调用方同步推进runtime；没有CPU调度与GPU批次执行的完整overlap |
| 调度模型 | [`Scheduler.schedule`](https://github.com/vllm-project/vllm/blob/5f63ea461ccd567ece6f50dd3701430c0f321039/vllm/v1/core/sched/scheduler.py#L677) 以已计算token与目标token进度统一分配工作，并处理抢占/恢复 | [`PrefillAdder`](https://github.com/sgl-project/sglang/blob/773cb938fe9484a8f7e7e46fb1b1fe96412c59ed/python/sglang/srt/managers/schedule_policy.py#L584) 管输入/chunk/KV等预算，ScheduleBatch支持内存检查与retract | [`Scheduler.schedule`](../mini_engine/engine/scheduler.py) 显式区分decode与prefill，虚拟预留最坏输出增长；设计简单、准入保守，无安全preemption/recompute |
| 执行批次 | [`GPUModelRunner._prepare_inputs`](https://github.com/vllm-project/vllm/blob/5f63ea461ccd567ece6f50dd3701430c0f321039/vllm/v1/worker/gpu_model_runner.py#L1924) 构造扁平token/query与持久batch metadata | [`ScheduleBatch`](https://github.com/sgl-project/sglang/blob/773cb938fe9484a8f7e7e46fb1b1fe96412c59ed/python/sglang/srt/managers/schedule_batch.py) 准备extend/decode，再转换为执行用ForwardBatch | [`PrefillBatch`](../mini_engine/engine/batch.py)打包query chunks、绝对位置及页表，CUDA直接paged prefill；decode与prefill仍分开，dense attention后端仍逐请求执行 |
| KV与Prefix索引 | [`KVCacheManager`](https://github.com/vllm-project/vllm/blob/5f63ea461ccd567ece6f50dd3701430c0f321039/vllm/v1/core/kv_cache_manager.py#L264) 用block hash和coordinator管理命中、分配与cache groups | [`RadixCache.match_prefix`](https://github.com/sgl-project/sglang/blob/773cb938fe9484a8f7e7e46fb1b1fe96412c59ed/python/sglang/srt/mem_cache/radix_cache.py#L364) 用树段与锁引用管理共享前缀；[`ReqToTokenPool`](https://github.com/sgl-project/sglang/blob/773cb938fe9484a8f7e7e46fb1b1fe96412c59ed/python/sglang/srt/mem_cache/memory_pool.py#L375) 分离请求地址与KV存储 | [`KVCacheManager`](../mini_engine/cache/manager.py) 是调度器唯一使用的容量策略面：`get_computed_blocks`/`allocate_slots`/`evict`/`free`；其下[`BlockManager`](../mini_engine/cache/block_manager.py)管页所有权，[`PrefixCache`](../mini_engine/cache/prefix_cache.py)用完整token tuple、线性最长前缀扫描与LRU。完整命中已实际跳过，不等于hash APC或RadixAttention实现 |
| Graph策略 | [`CudagraphDispatcher`](https://github.com/vllm-project/vllm/blob/5f63ea461ccd567ece6f50dd3701430c0f321039/vllm/v1/cudagraph_dispatcher.py#L233) 按FULL/PIECEWISE/NONE、token数和uniform decode等条件选择模式 | [`DecodeCudaGraphRunner`](https://github.com/sgl-project/sglang/blob/773cb938fe9484a8f7e7e46fb1b1fe96412c59ed/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py#L844) 管eligibility、load_batch与执行；[`FullCudaGraphBackend`](https://github.com/sgl-project/sglang/blob/773cb938fe9484a8f7e7e46fb1b1fe96412c59ed/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py#L99) 管capture/replay | [`DecodeGraphBucket`](../mini_engine/engine/cuda_graph.py) 只覆盖一token decode，按batch和块表宽度分桶；固定metadata和独立scratch，支持greedy capture；prefill不在图中 |
| 采样与后端契约 | [`Sampler`](https://github.com/vllm-project/vllm/blob/5f63ea461ccd567ece6f50dd3701430c0f321039/vllm/v1/sample/sampler.py#L129) 配合SamplingMetadata、独立采样接口及拒绝采样模块 | [`ModelRunner.init_attention_backends`](https://github.com/sgl-project/sglang/blob/773cb938fe9484a8f7e7e46fb1b1fe96412c59ed/python/sglang/srt/model_executor/model_runner.py#L1096) 与attention registry分离prefill/decode后端能力 | [`ops.py`](../mini_engine/ops.py) 是唯一算子边界；dandan_ops的`sample`仅greedy在图内安全，非greedy走库内torch路由。dtype/head_dim/Graph能力由库校验，不回落引擎实现 |

路径随版本变化：该vLLM提交同时存在经典`worker/gpu_model_runner.py`与新`worker/gpu/model_runner.py`分支，新Graph描述还涉及query长度与microbatch，不能把两条runner串成同一调用链。该SGLang提交的Graph代码已拆到`model_executor/runner/`及`runner_backend/`，不继续引用旧版`model_executor/cuda_graph_runner.py`。[vLLM新Graph模块](https://github.com/vllm-project/vllm/blob/5f63ea461ccd567ece6f50dd3701430c0f321039/vllm/v1/worker/gpu/cudagraph_utils.py#L71)

一个值得解释的具体差异：在所读vLLM默认APC分支中，`get_computed_blocks()`将可命中长度限制在末token之前，以重新计算输出logits；我们给完整block边界缓存`next_logits`，在精确边界命中时可直接采样。它有额外logits存储成本，只适用于当前单模型/固定权重与对应缓存语义，不能据此宣称优于所有APC方案。[vLLM对应分支](https://github.com/vllm-project/vllm/blob/5f63ea461ccd567ece6f50dd3701430c0f321039/vllm/v1/core/kv_cache_manager.py#L264)

### 当前改进重点

1. **先补数值边界**：逐层定位FP16合批的KV误差，扩展teacher-forced和较长生成，明确预设阈值与任务质量；在此之前不发布多请求正式倍率。
2. **按热点优化 prefill**。分别测量历史 KV gather、varlen attention、投影、metadata 和 LM head 的成本，再验收完整生成。
3. **减少执行重复**：Chat与batch保留必要入口，逐步共享输入准备、采样与异常协议，不再新增教学门面或多进程Executor。dandan升级后重新验收dtype/布局/Graph，不沿用旧权重或路由的capture。
4. **受控比较后再扩范围**：补Nano-vLLM/MiniVLLM共同离线计量；索引、overlap与preemption先有profile证据及取消/资源协议，再决定实现。多GPU、PD、低精度KV和训练型draft保持后置，路线详见[开发方案](../DEVELOPMENT_PLAN.md)。

现有continuous batching、Prefix和Graph已形成单卡闭环，但尚无Radix索引或overlap scheduler。工业源码只作设计参考，不要求安装vLLM/SGLang，也不引入Linux、WSL或Triton运行依赖。
