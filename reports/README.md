# 技术报告目录

当前版本支持 Qwen3-0.6B 和 Qwen3.6-35B-A3B GPTQ 文本推理，使用 dandan_ops v4。启动命令见 [README](../README.md)，后续优先级见 [开发路线](../DEVELOPMENT_PLAN.md)。历史报告里的自有算子与 HTTP/SSE 测量保留原日期、软件栈和实验范围。

| 报告 | 保留内容 |
|---|---|
| [推理引擎架构与实现](ARCHITECTURE.md) | CLI 与 Python 调用链、缓存所有权、packed prefill、paged decode 和 CUDA Graph |
| [算子契约](OPERATOR_CONTRACT.md) | Dense、MoE 与 GDN 接口、张量布局和启动检查 |
| [系统验证与性能评测](VALIDATION_AND_BENCHMARKS.md) | 已执行验收与历史数据，Nano-vLLM/MiniVLLM计量协议、平台阻碍及当前不可比较条件；没有三方速度排名 |
| [算子后端性能复核](BACKEND_PERFORMANCE_RECHECK.md) | 2026-10-24 FP16/W4A16原始观察、基线漂移、显存与输出差异 |
| [推理引擎性能分析指南](PROFILING.md) | PyTorch/NVTX/Nsight 采集方法与 Qwen3.6 单卡 Graph、MTP 和专家搬运分析 |
| [InferRSI 接入与 GPU 配置实验](INFERRSI_PILOT.md) | Windows 原生 AB/BA 接入、页大小与 Graph 桶两轮实测、质量门禁和复现；两个候选均未达到性能门槛 |

## 保留的数据

JSON保留原文件名与内容，便于追溯原实验。它们是对应日期的记录，不能代表每次结构调整后的最新性能。

| 文件 | 用途 |
|---|---|
| [qwen36_p3_short_context_20261127.json](data/qwen36_p3_short_context_20261127.json) | 真实 GPTQ 权重的短提示生成与显存、CPU 内存观测 |
| [qwen36_expert_slots_20261127.json](data/qwen36_expert_slots_20261127.json) | 专家槽位预算扫描与 2,048-token 提示测量 |
| [qwen36_staging_20261127.json](data/qwen36_staging_20261127.json) | 逐槽与批量 staging 对照 |
| [qwen36_continuous_batch_20261127.json](data/qwen36_continuous_batch_20261127.json) | B=1/2/4 的连续批处理测量 |
| [decode_numerical_round_20261102.json](data/decode_numerical_round_20261102.json) | 旧 D128 decode 的数值检查与配对基准 |
| [inferrsi_pilot_20261028.json](data/inferrsi_pilot_20261028.json) | InferRSI 两轮完整模型配置实测：逐进程中位数与内部样本、质量结果、模型/源码/二进制指纹；不含 HTTP 速度结论 |
| [engine_comparison_20261026.json](data/engine_comparison_20261026.json) | 当前固定源码复核、CUDA/Mini同输入组件实测、环境/数值阻碍；不是三方完整引擎TPS排名 |
| [ragged_prefill_summary.json](data/ragged_prefill_summary.json) | PrefillBatch/分页suffix/共享页与行选择的验收、原始记录入口和三路径forward消融；独立于decode或HTTP性能 |
| [nano_mini_comparison_summary.json](data/nano_mini_comparison_summary.json) | 2026-10-25两个主对照的固定版本、历史性能来源/条件、源码与报告哈希、Windows可行性；不是新增跑分 |
| [structure_validation_summary.json](data/structure_validation_summary.json) | 2026-10-25结构维护：403项回归、真实BF16 chunk/prefix/Graph/HTTP-SSE、资源归还和wheel检查 |
| [stage07_elementwise_summary.json](data/stage07_elementwise_summary.json) | FP16/BF16 elementwise算子、Graph与eager测量 |
| [stage22_backend_validation_summary.json](data/stage22_backend_validation_summary.json) | FP16/W4A16与同权重oracle的短序列数值对拍 |
| [stage26_paged_summary.json](data/stage26_paged_summary.json) | D128 PagedAttention配对测量、误差、环境与指纹 |
| [stage27_system_summary.json](data/stage27_system_summary.json) | 完整模型chunk/prefix/Graph/HTTP验收及投机实验 |
| [stage29_chat_graph_summary.json](data/stage29_chat_graph_summary.json) | Chat完整decode Graph、356 tests、真实FP16交替配对测量 |
| [stage28_profile_summary.json](data/stage28_profile_summary.json) | 真实引擎CPU/GPU热点与采集状态 |

完整逐次样本位于本机`benchmarks/results/`，大体积trace位于`build/profiles/`，均不随仓库提交。JSON是对应测量时刻的证据；文件名中的阶段编号仅用于追溯，不是新的开发顺序。
