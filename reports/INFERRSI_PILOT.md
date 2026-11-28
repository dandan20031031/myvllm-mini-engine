# InferRSI 接入与 GPU 配置实验

记录日期：2026-10-28。已在本机跑通真实 GPU 实验；两个候选均未达到预先固定的 5% 耗时改善门槛，保留原默认配置。这里的 `FAIL` 指性能门槛未通过，两轮正确性检查均通过。原始逐次指标、模型/源码指纹及质量结果见[结构化摘要](data/inferrsi_pilot_20261028.json)。

## 测量结果

RTX 5080、Qwen3-0.6B、BF16、内置 CUDA 后端与 cuBLAS Linear、投影融合、greedy、decode Graph。固定三个 prompt，各输出 64 token，忽略 EOS，关闭 Prefix Cache。所有 GPU 进程依次运行。

| 单变量实验 | 基线耗时中位数 | 候选耗时中位数 | 耗时降低比例 | 验收 |
|---|---:|---:|---:|---|
| KV 页 16 → 256，总 KV 容量均为 8192 token | 196.482 ms | 199.983 ms | −1.782% | 性能门槛未通过 |
| Graph 桶增加 batch=3，其余配置相同 | 195.208 ms | 194.880 ms | +0.168% | 性能门槛未通过 |

第一轮为三组 AB/BA 外层进程对照，每进程预热两次、测量五次；第二轮为五组对照，每进程预热两次、测量七次。表格为各进程耗时中位数再取中位数，保留所有样本，不删除首组波动。

第二轮基线实际捕获 batch=4，候选实际捕获 batch=3；其余 bucket 保留，最大 bucket 仍为 16，因此 scratch 页预算不变。基线各进程中位数范围为 194.897–206.329 ms，候选为 194.831–195.193 ms；0.168% 的观察不足以证明稳定收益。第一轮相同的是 KV 池总 token 容量，大页的 Graph scratch 占用 token 更多；未测容量压力或缓存命中率。

计时覆盖真实 scheduler 驱动的 prefill、decode、采样与调度，排除权重加载、分词、Graph 捕获、GPU/源码探测和清理。GPU 未锁频、未证明独占，未建立统计显著性。这里没有 HTTP/SSE 速度、TTFT/TPOT 分位数或其他引擎排名。

## 接入与正确性

- InferRSI 安装在独立的 `build/inferrsi-env`，不加入推理包依赖；固定源码版本 `f054de30f881e9d523667820997e5fb33fd7b161`。
- `benchmarks/run_inferrsi.py` 使用原生 `RunSpec` 与 `harness.runner.run_experiment`，自定义 `repo_type=mini_engine`；复用原有 AB/BA 执行器、Windows Job Object、源码检查、评估器与 HTML 报告。没有修改上游代码或把本项目伪装成 vLLM。
- `benchmarks/inferrsi_bridge.py` 调用现有 batch benchmark 的单模式入口，向 `{result}` 写入 `metrics.latency_ms`。新增 `--graph-batch-sizes` 只开放 benchmark 配置，原默认桶列表保持不变，并记录实际捕获的 Graph 形状。
- 每轮启动前冻结 plan、模型与 adapter 哈希；保存 tracked HEAD、dirty patch 和 adapter 原文件。每次命令前后检查 Git 源码，整个实验前后检查模型文件，两轮均保持一致。
- 第一轮六个进程、第二轮十个进程的全部测量，均实际输出每请求 64 token，跨进程/跨配置 greedy 输出 digest 一致。
- 两轮两侧均额外运行完整模型的 chunked/unchunked prefill、冷/热/部分 Prefix、batch2/4 eager/Graph 输出一致性和资源回收检查。第二轮 batch=3 的直接证据来自实际捕获形状及测量输出对拍。

这些检查覆盖固定 greedy cohort 与系统不变量，不等于通用任务质量验收，也未解决此前 FP16 ragged 严格 KV 检查的限制。现有扩展使用 Toolkit 13.3 / PyTorch CUDA 12.8，原始 stderr 保留版本差异警告；不推广为任意环境兼容结论。

最终全量回归于 2026-10-29 完成，`MINI_ENGINE_TEST_CUDA=1`：**485 passed，2 warnings，35.25 s**。首次回归发现本地可选 `dandan_ops` 已支持 D64，而旧负例仍要求拒绝；将该负例改为仍不支持的 D80 后重跑通过，没有改动引擎实现。原失败日志和最终 JUnit 分别保留在 `build/inferrsi-pytest.log`、`build/validation/inferrsi_pilot_final_pytest.xml`。两轮配置实验均使用内置 CUDA 后端，与该可选库负例独立。

## 复现

以下在项目根目录执行，先准备现有 `.venv`、模型与可运行 CUDA 扩展；首次安装工具时执行：

```powershell
. .\scripts\enter_project.ps1
git clone https://github.com/InferMatrixLab/InferRSI.git build\tools\InferRSI
git -C build\tools\InferRSI checkout f054de30f881e9d523667820997e5fb33fd7b161
.\.venv\Scripts\python.exe -m venv build\inferrsi-env
.\build\inferrsi-env\Scripts\python.exe -m pip install --no-deps .\build\tools\InferRSI
```

已有工具 checkout 和环境时跳过上述创建步骤，执行对应实验：

```powershell
. .\scripts\enter_project.ps1
.\build\inferrsi-env\Scripts\python.exe benchmarks\run_inferrsi.py `
  --experiment page_size --min-improvement-pct 5 --repetitions 3 --inner-repetitions 5

.\build\inferrsi-env\Scripts\python.exe benchmarks\run_inferrsi.py `
  --experiment graph_bucket --min-improvement-pct 5 --repetitions 5 --inner-repetitions 7
```

门槛通过返回 0，性能/正确性门槛拒绝返回 1，证据不完整返回 2。`--min-improvement-pct` 必须由实验调用方显式提供；这次的 5% 不成为全局或 CI 默认门槛。当前 adapter 固定 BF16、B3、三个 prompt 与 64 输出，后续扩展 workload 时另行冻结验收计划。

每次执行会在 `build/inferrsi/<本地时间>/` 保存 plan、RunSpec、源码归档和 receipt；其 `runs/<run-id>/` 下包含 HTML 报告、逐次 JSON、stdout/stderr、验证结果和源码检查。原始数据保留在以下本机目录：

- 页大小：`build/inferrsi/20261028-235235-341438/`
- Graph 桶：`build/inferrsi/20261028-235549-110627/`

首轮使用当时归档的 adapter，尚未添加 Graph 形状字段；复现时当前 adapter 会额外记录该字段。源码摘要分别保留各轮实际执行版本，不把后续文档修改当成测量期间的改动。

继续优化应先刷新实际目标 workload 的 profiling，再提出新的代码或配置假设；本轮结果不支持更改默认页大小或自动增加 Graph 桶。

参考：[InferRSI 操作契约](https://github.com/InferMatrixLab/InferRSI/blob/f054de30f881e9d523667820997e5fb33fd7b161/docs/quickstart.md)、[Python 扩展与平台边界](https://github.com/InferMatrixLab/InferRSI/blob/f054de30f881e9d523667820997e5fb33fd7b161/docs/architecture.md)。
