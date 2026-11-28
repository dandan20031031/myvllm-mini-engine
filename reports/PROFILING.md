# 推理引擎性能分析指南

记录日期：2026-10-24（原阶段28）。实测摘要见 [stage28_profile_summary.json](data/stage28_profile_summary.json)，常规性能结论见 [系统验证与性能评测](VALIDATION_AND_BENCHMARKS.md)。

## 入口与数据

新增`benchmarks/profile_native_batch.py`，加载完整本地Qwen3，构造真实Scheduler/NativeBatchRuntime；固定输入token形状和输出数，关闭Prefix缓存。模型加载、tokenizer、CUDA编译、Graph capture及warmup均在采集之前完成。

脚本用临时wrapper标记`engine/prefix_lookup`、`schedule`、`prefill`、`decode`、`sampling`和Graph buffer/replay；模型算子标记`op/linear`、`rms_norm`、`apply_rope_backend`、`paged_attention`等。`--layers`将投影细分到具体层。退出与异常时恢复全部方法/函数，默认引擎不增加profiling开销。

2026-10-25接入ragged prefill后，新增`op/write_kv_cache_slots`与`op/paged_prefill_attention`范围。CUDA路径可以据此检查packed KV写入、直接分页prefill的耗时；其他prefill后端仍显示每请求的dense attention调用。下方2026-10-24 trace数字保留历史范围，未用它们推断新路径的性能。

- `--tool torch`：PyTorch Profiler，输出`trace.json`、`operators.txt`、`summary.json`。
- `--tool nvtx`：仅NVTX标记，供Nsight采集；不与PyTorch Profiler竞争CUPTI。
- `--cuda-profiler-api`：预热后调用cudaProfilerStart/Stop，限定外部采集窗口。
- `--cuda-graph`：分析真实decode replay；`--shapes/--memory/--stacks`按需打开，避免第一轮采集过重。

所有产物放项目D盘`build/profiles`。本机PyTorch报告支持CPU和CUDA activity，实际Chrome trace中包含CUDA kernel时间线。

## 首轮正确性与热点

工具验证2项测试通过，覆盖输出保持、范围标记、异常退出与wrapper恢复，以及请求页回收。真实Qwen3-0.6B FP16/cuBLAS、batch1、128-token prompt、8输出、fusion，在eager和Graph两条路径采集成功，与各自未插桩warmup输出一致。

| 观察项 | eager trace | Graph trace |
|---|---:|---:|
| 物理GPU kernel总时长（求和，可能有流重叠） | 24.64 ms | 24.00 ms |
| cuBLAS GEMV主要kernel | 11.13 ms | 11.09 ms |
| D128 PagedAttention kernel | 4.60 ms | 4.25 ms |
| 自有prefill kernel | 2.73 ms | 2.74 ms |
| CPU cudaLaunchKernel self时间 | 35.26 ms | 6.48 ms |

带插桩wall time为240.05/77.45ms，**含profiler和Python标记开销，不用于声称正常推理速度或计算GPU利用率**。物理kernel时间基本相近，CPU launch明显下降，与Graph减少host提交的机制一致。eager的CPU decode包装、Linear调用和norm包装开销也较多；Graph下CPU `cudaMemcpyAsync`约19.35ms，提示后续应核对小metadata复制、buffer填充与D2H采样同步。

GPU热点首先是GEMV/Linear，其次是当前形状的PagedAttention。不能只看kernel时间最长就忽略CPU空洞，也不能因为`cudaStreamSynchronize`耗时就认定同步调用本身有问题：它可能在等待前面的GPU工作。

注意CPU/device可以重叠，父子range的inclusive时间也会重复计算；`op/*` CUDA注解覆盖kernel。脚本单独从`cat=kernel`统计物理kernel，不能把所有`key_averages`的CUDA时间相加。GPU kernel求和仍不等于多stream的critical path。

## PyTorch Profiler复现

```powershell
Set-Location -LiteralPath 'D:\dandan123\dandan\myvllm'
. .\scripts\enter_project.ps1

.\.venv\Scripts\python benchmarks\profile_native_batch.py `
  --dtype fp16 --batch-size 1 --prompt-tokens 128 --max-new-tokens 8 `
  --output-dir build\profiles\fp16_eager

.\.venv\Scripts\python benchmarks\profile_native_batch.py `
  --dtype fp16 --batch-size 1 --prompt-tokens 128 --max-new-tokens 8 `
  --cuda-graph --output-dir build\profiles\fp16_graph
```

`operators.txt`先看Self CPU、调用次数与Self Device；`trace.json`可在[Perfetto](https://ui.perfetto.dev)通过Open trace file打开，查看CPU线程、CUDA API、GPU stream和memcpy。`--layers`主要用于eager：已经capture的Graph replay不再执行Python层循环。

后端消融（算子已统一到 dandan_ops，旧的 `--prefill-backend`/`--linear-backend` 选择不再生效）：

```powershell
# eager 与 Graph 对比
.\.venv\Scripts\python benchmarks\profile_native_batch.py --dtype fp16 `
  --ops-backend dandan --cuda-graph --output-dir build\profiles\graph

# 按层标注，观察 op/linear 与 attention/norm 的占比
.\.venv\Scripts\python benchmarks\profile_native_batch.py --dtype fp16 `
  --ops-backend dandan --layers --output-dir build\profiles\eager_layers

# W4A16：dandan_ops 的 QuantizedLinear 仍为 NotImplementedError，实现后再加入对比
```

短/长prompt、batch1/4、eager/Graph分别采集。长prompt多并发需要相应增加`--num-blocks`；比如batch4/prompt2048可用1024页。`--prefill-chunk-size`用于区分整段prefill与分块调度。profiling定位后回到无插桩benchmark验证收益。

## Nsight Systems与Nsight Compute

原验收记录中已安装Nsight Systems2026.1.3及Nsight Compute2026.2.1，但Systems CLI返回`No reports were generated`，未成功生成report。因此下面命令是待验证的PowerShell采集配置，**尚未在原执行环境成功验收**；当前已有可用的PyTorch trace。

```powershell
nsys profile --trace=cuda,nvtx,cublas --sample=none --cpuctxsw=none `
  --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop `
  --show-output=true --output=build/profiles/nsys_graph `
  .\.venv\Scripts\python.exe benchmarks\profile_native_batch.py `
  --tool nvtx --cuda-profiler-api --cuda-graph --dtype fp16 `
  --batch-size 1 --prompt-tokens 128 --max-new-tokens 8 `
  --output-dir build/profiles/nvtx_graph
```

Graph默认可能以整图显示，`--cuda-graph-trace=node`用于检查内部kernel，额外开销较大。Systems用于看CPU→CUDA API→GPU时间线的空洞和依赖。成功生成`.nsys-rep`后，用Nsight Systems GUI打开，或用`nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum <report>`统计。

确认热点后用Nsight Compute单独采一个kernel，避免全模型每个launch做counter replay：

```powershell
ncu --set basic --kernel-name 'regex:.*attention_vector128.*' `
  --launch-count 1 --profile-from-start off --target-processes all `
  --export build/profiles/pagedattn `
  .\.venv\Scripts\python.exe benchmarks\profile_native_batch.py `
  --tool nvtx --cuda-profiler-api --dtype fp16 --max-new-tokens 8 `
  --output-dir build/profiles/ncu_target
```

Compute看DRAM/SM throughput、memory访问、occupancy、寄存器和warp stall。先定位哪个kernel、再分析瓶颈；本阶段没有在本机采集Compute硬件counter，不能据此给出实测带宽/occupancy。

官方参考：[PyTorch Profiler](https://docs.pytorch.org/docs/2.9/profiler.html)、[Nsight Systems CUDA Graph与capture range](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cuda-graph-trace)、[Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)。

## Qwen3.6 单卡性能结项

2026-11-28 在 RTX 5080 上验证 Qwen3.6-35B-A3B GPTQ INT4（group-128、BF16 激活）。PyTorch 2.9.1+cu128、dandan_ops v4、24 CPU 线程、2,560 专家槽、256 个 KV 页。短提示为 5 token，greedy 生成 48 token，从清空专家缓存开始。下表为每种路径两次预热后无插桩运行的 TPOT 均值。

| 路径 | 原版（ms/token） | GPU 查槽与命中入图（ms/token） |
|---|---:|---:|
| 普通 Graph | 36.80 | 33.55 |
| MTP + Graph | 25.24 | 26.44 |

四种路径的输出 token 一致。开启实验前后，专家命中、搬运字节和 MTP 接受统计一致。MTP 基线接受 21/25 个 draft token。结项基线用 `--cuda-graph --speculative mtp --expert-slots 2560`。普通 Graph 可用 `--overlap-expert-decode` 复测实验路径。完整 CUDA 回归启用 `MINI_ENGINE_TEST_CUDA=1`，249 项通过，2 个 Transformers 弃用警告。

Nsight Systems 的 MTP 基线 decode 窗口为 1,229 ms。进程的 kernel、memcpy、memset 均未活动的区间累计 677 ms，其中图外 `moe/routed` 范围重合 545 ms，图段窗口内空闲 6.9 ms。重合时间用于定位开销，实际能省多少需要 A/B。普通 Graph 的实验路径将每层路由回传从 1,028 B 缩至 32 B，decode 期间仍回传 1,880 次。采集窗口内未观察到专家权重 H2D 与计算 kernel 重叠。

本阶段到此结束。decode 若要继续降延迟，优先评估能减少实际缺失或逐层交接的改动，例如缩减专家槽占用、低开销补载或更大的显存预算。长提示优化需要单独测 TTFT，2,048-token 的冷 prefill 搬运了约 16.1 GB 专家权重。混合状态 Prefix 快照适用于重复长前缀场景，需要独立测命中和状态内存成本。

本机原始采集及脚本在 `build/profiles/qwen36_expert_overlap_20261128/`。无插桩样本和算子库指纹见 `serial_timings.json`、`graphed_timings.json`，空档统计见对应的 `*_bubbles.json`，时间线见 `serial.nsys-rep` 和 `graphed.nsys-rep`。
