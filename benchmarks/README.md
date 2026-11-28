# Benchmark 目录

当前入口：

| 脚本 | 范围 |
|---|---|
| `benchmark_chat_graph.py` | Qwen3 单请求 eager/Graph 配对，记录 TTFT、TPOT 与输出吞吐 |
| `benchmark_native_batch.py` | 真实scheduler eager/Graph对照，实际token统计和算子库指纹 |
| `benchmark_qwen36.py` | GPTQ 专家槽、staging 和连续批处理测量 |
| `benchmark_ragged_prefill.py` | 同模型B1完整logits、B1末行logits、packed末行logits三路径forward消融；不测生成 |
| `benchmark_speculative.py` | 普通greedy/投机输出一致性、接受率和单请求耗时 |
| `validate_system_extensions.py` | 完整模型chunk/prefix/Graph验证，仅正确性不测速 |
| `profile_native_batch.py` | 已预热真实runtime的PyTorch Profiler/NVTX，CPU范围、GPU kernel、Chrome trace；采集时间不是benchmark |
| `run_inferrsi.py` / `inferrsi_bridge.py` | 独立 InferRSI 环境驱动真实 GPU AB/BA、输出门禁和系统验证；配置实验与复现见 [InferRSI 报告](../reports/INFERRSI_PILOT.md) |

引擎自有 kernel 与量化 reference 已于 2026-11-25 删除，全部数值算子改由 `dandan_ops` 提供；此前的组件级 kernel 对照（`benchmark_paged_sweep.py`、`compare_paged_backends.py`、`benchmark_decode_kernel.py`、`benchmark_elementwise.py`）不再保留，历史结果见[验证报告](../reports/VALIDATION_AND_BENCHMARKS.md)。

性能主对照为Nano-vLLM和MiniVLLM，vLLM/SGLang只作架构参考。本仓库尚无三个小型引擎的同条件实测排名。

benchmark工具统一放在本目录，推理包只包含运行代码。完整跨引擎对照还需共同离线adapter，不能直接把配置中的`output_tokens`当实测输出。

## Qwen3.6 GPTQ 专家槽位基准

```powershell
.\.venv\Scripts\python -m benchmarks.benchmark_qwen36 --model .\models\Qwen3.6-35B-A3B-GPTQ-Int4 --expert-slots 512 1024 2048 --long-prompt-tokens 2048 --output benchmarks\results\qwen36_expert_slots.json
```

每个槽位预算重新加载权重，并执行相同的预热。短提示记录生成 token、TTFT、TPOT、槽命中率、搬运字节和显存峰值。CPU staging 与 CUDA Event 时长可能重叠。路由元数据时间包含分派及回读等待。

固定 GPU 槽位并对比逐槽与批量 staging 时，传入 `--expert-slots 512 --staging-batch-size 1 16`。使用最后一组配置测连续批处理时，传入 `--batch-sizes 1 2 4 --prefill-chunk-size 2`。每组连续批处理清除专家缓存后执行相同预热，使用同一组提示的前 B 条，按调度轮结束时间记录 token。

## Ragged Prefill内部消融

```powershell
. .\scripts\enter_project.ps1
.\.venv\Scripts\python benchmarks\benchmark_ragged_prefill.py `
  --model .\models\Qwen3-0.6B --dtype fp16 `
  --batch-sizes 1 2 4 --prompt-lengths 32 64 `
  --warmup 2 --repetitions 5 --output benchmarks\results\ragged_prefill.json
```

三种模式使用同一已加载模型、算子库、输入token和预分配KV池：`sequential_full_logits`逐个B1计算全部query logits，`sequential_selected_logits`逐个B1仅计算末行，`ragged_selected_logits`合成一个packed batch并选择各请求末行。最大prompt长度按四分之一阶梯产生不同请求长度，先对拍末行logits、greedy token与KV，再轮转执行顺序测量。

计时包括公开forward校验、选择行索引校验/设备索引tensor创建、输出copy及完成同步；排除模型加载、tokenizer、PrefillBatch构造、host行选择规划、对拍、warmup、指纹采集与清理。CUDA Events记录dispatch时间线，包含launch间隙，不是纯kernel指令延迟。这里报告prefill输入token/s、forward wall time与显存峰值，**不测TTFT、decode、scheduler、sampling或生成TPS**。实际调度收益另用`benchmark_native_batch.py`验收。

CUDA 模式由 `dandan_ops` 的 varlen attention 执行 packed prefill；引擎按请求 gather 已有 KV 后拼接。显式 dense 路径已删除，三路径消融只比较 logits 行选择与合批，不报告 varlen Flash 倍率。显存分配峰值包含模型、KV池与输出buffer，额外allocated峰值相对调用前基线；reserved受allocator缓存及此前模式影响，不是隔离进程占用。结果范围和实际观察见[验证报告](../reports/VALIDATION_AND_BENCHMARKS.md)及[ragged摘要](../reports/data/ragged_prefill_summary.json)，不从功能覆盖预设加速比。

历史 FP16 B2 长度 32/24 的严格 KV 逐元素失败来自引擎自有 kernel 时期，脚本仍保留诊断并在计时前停止；B1 的严格验收可用 `--batch-sizes 1`，显式 `--skip-kv-check` 仅记录探索性原始时间并禁止倍率。短输出一致不证明 batch invariance，不应只为跑完矩阵而放宽阈值。

## Nano-vLLM / MiniVLLM 对照任务

架构、采样/Graph边界与固定版本见[架构报告](../reports/ARCHITECTURE.md)，历史数据、差异和完整协议见[性能评测报告](../reports/VALIDATION_AND_BENCHMARKS.md)。完整引擎共同adapter尚未实现；历史组件对照结果不能宣布三方TPS排名。

1. 固定模型哈希与离线token IDs；统一FP16、TP1、B=1/4/8/16、prompt128/512、输出128，分别eager/Graph。
2. Nano/Mini原版不接受greedy；共同temperature=0.6、top-k禁用/top-p=1，固定输出长度与ignore-EOS适配须披露。随机采样文本不相同不能直接判错，另做teacher-forced数值验证。
3. 使用`load/reset/enqueue/step/close`接口，统一timer只包执行循环；逐次记录actual tokens/elapsed、每请求首token/结束时间和平均TPOT，输出聚合TPS与P50/P95。
4. 首轮禁用共享前缀，冷、热 Prefix 各自报告。浮点和 GPTQ 负载分别测量。
5. 记录commit、dirty diff、adapter、实际参数/KV dtype、模块`__file__`、软件栈、KV预算与GPU负载；关闭资源在计时之外。

平台情况：Nano当前本地GPU路径依赖NCCL/flash-attn，Windows未验证；Mini已有Windows修复，但editable安装仍指迁移前目录，须显式选定worktree。对照代码放独立环境，不引入本项目运行依赖；缺条件时结果标为未测。

本项目现成命令仍可独立用于内部消融：

```powershell
. .\scripts\enter_project.ps1
.\.venv\Scripts\python benchmarks\benchmark_native_batch.py --help
.\.venv\Scripts\python benchmarks\benchmark_chat_graph.py --help
```

端到端 benchmark 应固定模型版本、GPU、dtype、采样参数、prompt 数据和 `max_new_tokens`，并分别报告 TTFT、TPOT、吞吐量、显存峰值以及 P50/P95 延迟。
