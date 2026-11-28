# 开发路线与工程约定

当前支持 Windows 11 单 GPU 上的 dense Qwen3 和 Qwen3.6-35B-A3B GPTQ 文本推理，提供单请求和 Python 连续批处理。功能与启动见 [README](README.md)，实现见 [架构报告](reports/ARCHITECTURE.md)，已有证据见 [验证报告](reports/VALIDATION_AND_BENCHMARKS.md)。

## 当前基线

- 原生Qwen3模型图、Paged KV Cache、连续批处理与batch decode；全部数值算子由`dandan_ops`提供。
- decode优先的chunk调度；PrefillBatch打包query，packed prefill交给dandan_ops的varlen attention。
- decode使用dandan_ops的paged attention + `PagedAttentionPlan`；引擎按请求gather已有KV供packed prefill。
- 选择性LM head保留末行和必要Prefix边界；默认完整logits接口继续供reference/投机验证。
- 单请求与batch decode Graph、固定metadata、独立scratch、投影融合；paged plan在capture外准备。
- 引擎自有kernel、torch reference与参考量化实现已删除；`mini_engine/ops.py`是唯一算子入口。
- 引擎按模型检查算子能力和 CUDA 注册。Qwen3.6 使用 BF16 激活、GPTQ INT4 routed experts，单请求与 Python 连续批处理均支持分段 decode Graph。
- runner 和 runtime 各自管理资源生命周期，prefill 在 Graph 外执行。
- 请求状态（Sequence）、KV容量策略（`KVCacheManager`）与调度（`Scheduler`）分层，runtime与scheduler共享同一manager，不再互相注入回调。

FP16合批的严格逐元素KV阈值仍未通过。短生成一致和FP32对照仅支持舍入差异解释，不能宣称batch invariance完成；多请求探索时间不发布正式加速倍率。选择性LM head减少额外显存，但尚未观察到稳定延迟收益。原始观察、阈值与限制保留在[ragged摘要](reports/data/ragged_prefill_summary.json)。

2026-11-02完成一轮数值门禁与小batch decode优化：诊断新增固定参考token的teacher-forced对拍、首个超限层/步与top-2 margin；拒绝了改变归约树并导致KV超限的初版。最终路径在固定FP16/BF16、两prompt×64输出的旧/新模型对照中，逐步logits与新KV完全一致；组件和完整生成收益分别记录。原FP16 ragged问题仍未解决，见[本轮验证](reports/VALIDATION_AND_BENCHMARKS.md)与[结构化记录](reports/data/decode_numerical_round_20261102.json)。

## Qwen3.6-35B-A3B 接入与单卡性能结项

目标为 Windows 单卡、文本、BF16 激活、小 batch 与 greedy 性能验收。模型 `qwen3_5_moe` 的文本配置有 40 层 MoE，每层 256 个 routed experts 取 top-8，外加 1 个 shared expert。Attention 按 `layer_types` 分成 30 层 Gated DeltaNet 与 10 层 gated full attention。Full attention 用 GQA 16:2、head_dim 256，按配置对前 64 维应用 RoPE。官方基座使用 `rope_type=default`，因此首版直接遵循模型配置。262,144 是模型配置上限，实际运行上限由 KV 预算及目标长度的验证结果决定。`A_log`、`dt_bias` 和各 projection 随权重加载。 [官方配置](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/config.json) · [Transformers 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)

已用本地 palmfuture GPTQ INT4 group-128 权重完成 RTX 5080 实测。Routed experts 保留在主存并按需搬到 GPU，其他文本权重以 BF16 驻留 GPU。已记录单请求槽位扫描、2,048-token 提示、staging 对照和连续批处理。 [专家槽位复测](reports/data/qwen36_expert_slots_20261127.json) · [staging 对照](reports/data/qwen36_staging_20261127.json) · [连续批处理](reports/data/qwen36_continuous_batch_20261127.json)

2026-11-28 完成当前 RTX 5080 单请求短上下文性能阶段。2,560 槽下，MTP + Graph 为已测最快配置。GPU 查槽实验保留为普通 Graph 的可选路径。进一步降低延迟需针对逐层专家补载立项，长上下文与多请求性能按各自负载验收。 [实测与复现](reports/PROFILING.md#qwen36-单卡性能结项)

| 阶段 | 交付 | 验收条件 |
|---|---|---|
| P0 算子契约与 checkpoint 预检 | `ops.py` 按模型验证 Python 接口和 CUDA 注册。在 v4 上验证，并检查了已选 checkpoint 的分片和专家打包格式 | dense CPU/CUDA 回归通过。加载器按照 GPTQ 或 GPTQ v2 识别 zero-point 编码，并校验连续的 `g_idx` |
| P1 Hybrid 模型与缓存 | 按 `model_type` 分发，从外层配置读取 `text_config`。构造保留 3 GDN + 1 Full Attention 拓扑的 BF16 小模型，按层组合 MoE、共享专家和缓存。先走单请求 eager，再覆盖 packed prefill 与 batch decode | 共享同一份小模型权重，与固定版本 HF 参考逐层和 teacher-forced 对拍。比较 logits、router、KV、卷积尾部与 recurrent state。覆盖整段/分块、prefill→decode、交错请求、取消后槽位复用与容量耗尽 |
| P2 专家 CPU offload | 按 `(layer_id, expert_id)` 管理专家槽，保护同轮已驻留的专家，活跃专家超容量时分轮。每层回读一次路由 offsets，按至多 16 个 miss 批量 staging。关闭时等待 GPU 完成并释放权重与缓冲区 | 同一份 INT4 权重的全驻留与 offload 逐元素一致。批量与逐槽 staging 对拍，覆盖跨轮、部分批次和槽复用 |
| P3 真实权重与单请求复测 | 本地 CLI 按模型配置分发到 GPTQ runner。基准入口以相同提示和预热条件比较专家槽预算 | 记录 prompt/output token 数、峰值显存、TTFT、TPOT、专家命中率、H2D 字节和分段耗时。长提示单独记录 |
| P4 连续批处理 | Python runner 接入混合缓存的准入、回收和批执行。同一请求的 GDN 状态槽绑定已写入的 KV 页，续算时允许追加页 | CPU/CUDA 覆盖双请求交错、取消和槽位复用。使用连续批处理基准记录 B=1/2/4 的 TTFT、TPOT 与吞吐 |
| P5 Decode Graph 与 MTP | 普通分桶 decode 和单请求 greedy MTP 双位置验证支持分段 Graph。拒绝时恢复 GDN 状态并回收 KV 写入 | 实测短提示生成 token 一致，合成测试覆盖 Graph padding 和 MTP 拒绝回退 |
| 后置 Hybrid Prefix | 在同一 token 边界保存 KV 页和 GDN 状态快照 | 验证命中续算、内存预算及重复长前缀负载的收益 |

### 模型执行与状态所有权

- **模型图**。单请求、packed prefill、batch decode 复用同一组模型层和 MoE 算子。Full attention 接 Q/K zero-centered norm、partial RoPE 与输出 gate。先按 checkpoint 语义加载独立投影。QKV 和 shared expert gate/up 融合放到数值对拍通过后。routed expert 的 gate/up 在加载时按算子布局拼接，计算走 grouped GEMM。保留按需计算末行 logits。
- **两个缓存池**。通过模型层索引分别映射到 KV 池或 GDN 状态池。KV 只为 full attention 层分配。GDN 每请求、每层保存 BF16 卷积尾部 `[8192, 3]` 与 FP32 recurrent state `[32, 128, 128]`，整模每请求分别约 1.41 MiB 和 60 MiB。BF16 KV 每 token 20 KiB，262,144 token 对应 5 GiB 的 KV payload。调度准入同时检查页数和状态槽。续块携带卷积尾部和 recurrent state，取消、异常、完成及关闭后在最后一次 GPU 使用结束时回收槽位，复用前清零。
- **权重预算**。官方 BF16 完整 checkpoint 索引约 71.9 GB。按当前 group-128 格式，单个 routed expert 的 gate/up/down 合计约 1.69 MiB，全量 routed experts 约 16.88 GiB，均已计入 FP32 scale 和 INT32 zero。单 token 每层 top-8 全 miss 时理论搬运量约 540 MiB。CPU 权重、GPU 槽位和上下文容量分别预算。 [官方权重索引](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/model.safetensors.index.json)
- **Graph**。普通 decode 与 MTP 验证使用固定地址的 metadata 和私有 state scratch 槽。专家补载由 CPU 在两段 Graph 之间提交。启用 GPU 查槽实验时，已命中专家的投影也进入 Graph。
- **Prefix 与投机**。Hybrid Prefix 暂缓。快照需在同一 token 边界保存共享 KV 页与卷积/recurrent 状态。MTP 验证会保存 GDN 状态，并在拒绝时恢复到已提交边界，同时回收超出边界的 KV 写入。

模型层可以通过 `NativeQwen36` 与 `Qwen36Config.from_hf` 直接构造。合成权重用法与同权重对照见 [模型图测试](tests/test_native_qwen36.py)，接口和 GPTQ 兼容条件见 [算子契约](reports/OPERATOR_CONTRACT.md)。

## Dense 回归与后续优化

| 优先级 | 交付 | 验收条件 |
|---|---|---|
| P0 数值边界 | 在dandan_ops路径上重测prefix/chunk对照；扩展长序列与合批一致性 | 保留原严格阈值；旧kernel时期的结论不直接沿用；失败保留诊断，不为性能倍率临时放宽阈值 |
| P1 Prefill效率 | 评估varlen attention、gather、LM head选择行与metadata成本 | B1完整行/B1选择行/packed选择行独立消融；共享页只读、不同历史长度与Prefix边界 |
| P1 小batch decode | 依据profiling分析paged decode、PV与metadata成本 | 保留eager/Graph配对与算子库指纹；短上下文收益不外推长上下文或多请求吞吐 |
| P1 主对照 | Nano-vLLM和MiniVLLM共同离线adapter与固定工作量协议 | 同模型哈希、实际dtype、token IDs、输出预算、采样和KV预算；记录commit/dirty补丁、计时范围与逐次样本 |
| P2 执行接口 | 减少CLI/Chat与batch路径在输入准备、采样、异常回收上的行为漂移 | 保留已支持的入口与结果语义；不为单卡项目引入多进程Executor或第二套调度框架 |
| P2 执行配置 | 在 v4 和模型所需能力稳定后收敛旧 `--*-backend` 开关 | `ops.py` 统一解析和报错，保留已支持的启动行为 |
| P2 环境复现 | 固定验证过的Windows依赖组合与dandan_ops二进制，补CPU CI与可选GPU验收入口 | clean环境可安装、导入和执行smoke；记录PyTorch CUDA/Toolkit/驱动与算子库版本 |
| 后置研究 | FP8 GEMM、FP8/INT8 KV、小draft/随机投机、必要的异步或preemption | 每项独立给出Windows可行性、数值/质量、资源生命周期和性能证据；不由接口占位宣布完成 |

两套主对照均看架构与性能；vLLM/SGLang、DeepInfer只作架构或机制参考，不要求速度排名。Nano原版的NCCL/flash-attn依赖仍阻碍当前Windows GPU运行；Mini使用的本地Windows补丁必须与upstream区别记录。对照环境不成为本引擎运行依赖。

## 持续约束

1. **平台与存储**：不引入Linux、WSL或Triton运行依赖。源码、虚拟环境、模型、可配置缓存、编译与临时产物留在项目所在D盘；首次安装也先配置项目缓存。
2. **模型范围**。dense Qwen3 继续用 Transformers 加载。Qwen3.6 仅接单卡文本路径，使用独立的文本权重加载器，保留固定版本的 Transformers 正确性参考。多模态、多 GPU、PD 分离暂缓。
3. **CUDA路径**：引擎不保留自有CUDA kernel；所有算子由dandan_ops提供，库内按形状选择route并保留`backend='torch'`参考。融合不要求每个逻辑层独立launch。
4. **精度口径**。dense 保留已支持的 FP16/BF16。Qwen3.6 首版以 BF16 激活和 affine INT4 routed experts 为目标，量化误差与算子误差分别对拍。其他量化格式独立验收。
5. **算子库独立**。运行依赖单独安装的 dandan_ops。启动时检查设备、dtype 和算子契约，基准记录源码、二进制和路由指纹。
6. **资源所有权**：共享Prefix页只读；调度准入与物理页引用分离。异常、取消、EOS和关闭归还本会话引用，借用页不释放；GPU最后使用结束后才能回收。
7. **Graph边界**：仅decode；metadata地址固定、capture scratch与live页分离，保存输出视图需clone。权重或后端变化必须重新capture。
8. **投机边界**：现有greedy prompt lookup无独立draft模型。随机投机需要接受概率和拒绝分布校正；接受率预算不称为模型置信度。

## 每次交付的验收

- 对改动运行相关CPU/reference测试；改动CUDA、Graph或后端时实际运行对应GPU路径，明确skip和未安装能力。
- 模型层改动验证logits、KV、生成、Prefix/分块和资源归还；batch会话改动验证取消、异常回收和关闭。
- 需要性能结论时先完成数值验收，再固定GPU负载、模型、dtype、形状、warmup、缓存冷暖和计时边界。
- 区分kernel、forward、decode step和完整生成。CUDA Event时间线包含dispatch空隙，不能称为纯指令时间。
- 保留eager/reference或原实现作为可复现对照。报告P50/P95与实际token数，记录源码、后端和模型指纹；未受控或未通过阈值的数据只作探索。
- Windows构建核对PyTorch CUDA与Toolkit组合；版本提示不能代替目标机测试。新kernel的数值测试不等于compute-sanitizer已通过。

## 文档与Git

- README只维护功能、快速开始、当前限制和少量有条件的性能结果。
- 本文件维护路线；架构、验证、性能分析按[主题报告](reports/README.md)维护，同一事实不在多个阶段报告重复扩写。
- JSON测量证据保留原内容与实验范围，不覆盖历史样本来伪造最新结果；大体积raw/trace留在忽略目录。
- 阶段Markdown和一次性迁移记录退出活动目录；Git保留历史，整理前的工作区原字节另存本机忽略的build/archive，不清理用户未提交脚本或模型缓存。
- 每个可验收工作单元在codex/分支完成必要检查、对应主题文档和Git提交，再按既有约定合入main并同步远端；不提交模型、缓存、构建产物或凭据。
- 保留用户已有独立改动；失败与未运行项明确报告，不把有阻塞的任务标记完成。
