# vLLM Backend

## 核心功能

`vllm_backend` 是基于 Triton Python Backend 的 vLLM 适配器，支持文本生成、流式输出、可选多模态输入、embedding、LoRA 和自定义指标。请求到达后立即提交给 vLLM AsyncEngine，连续批处理、paged attention 和调度全部由 vLLM 负责，Triton 不做二次动态批处理。

## 初始化与生成流程

![vLLM 后端流程](assets/vllm-backend-flow.svg)

1. `TritonPythonModel.initialize` 读取版本目录的 `model.json` 为 `AsyncEngineArgs`，校验 GPU/并行配置并初始化 LoRA、指标和健康检查。
2. 独立线程运行 asyncio event loop 和 AsyncEngine，另一响应线程通过队列向 Triton 发送结果，避免发送阻塞引擎。
3. `execute` 把每个请求协程线程安全地投递到引擎 event loop，并立即返回 `None`。
4. `_infer` 异步消费 generate/encode 输出：流式请求逐段发送，非流式请求聚合后发送一次；最后均带 FINAL 标志。
5. `finalize` 通知引擎停止，等待在途请求完成，再退出事件与响应线程。

## 核心机制

- **解耦事务**：自动补全设置 `decoupled=True`、`max_batch_size=0`，允许一请求多次响应，同时禁止 Triton 组批。
- **跨线程异步适配**：Triton 工作线程、vLLM asyncio 线程和 response 线程通过 `run_coroutine_threadsafe` 与队列交互。
- **请求适配**：`GenerateRequest`/`EmbedRequest` 将 Triton tensor 和 JSON sampling parameters 转为 vLLM 调用，处理取消、增量输出和附加输出。
- **设备归属**：单 GPU 可用 `KIND_GPU`；多 GPU 用 `KIND_MODEL`，由引擎管理设备，`GPU_DEVICE_IDS` 可限制可见 GPU。
- **可观测性与健康**：可选 `REPORT_CUSTOM_METRICS` 将 vLLM stats 映射为 Triton 自定义指标；健康检查失败时卸载模型并拒绝后续请求。

## 上下游与 API 边界

| 方向 | 对端 | 边界 |
|---|---|---|
| 上游 | Triton Python Backend | `TritonPythonModel.initialize/execute/finalize`、`pb_utils` response sender |
| 下游 | vLLM | `AsyncEngineArgs`、AsyncEngine `generate/encode/abort/check_health` |
| 输入 | 模型仓库与客户端 | `model.json`、`multi_lora.json`；`text_input`、可选 `image`、`stream`、`sampling_parameters` |
| 输出 | Triton generate/推理客户端 | `text_output` 及 finish reason、logprobs、token 数等可选张量 |
| 侧向 | Triton metrics | `vllm:` 前缀自定义指标，需显式开启 |

## 设计要点

- 调度所有权只保留在 vLLM，Triton 专注协议、模型生命周期和结果传输，避免双重排队。
- 引擎消费与响应发送解耦，网络或共享内存发送不会直接卡住解码循环。
- 流式与非流式共用异步输出迭代器，仅响应聚合策略不同。
- 模型引擎参数与 Triton 模型配置分离：前者在 `model.json`，后者管理实例、设备和指标。

## 注意事项

- 必须使用 decoupled transaction policy；不能在 Triton 配置中再启用动态批处理。
- 多 GPU 的 GPU 数量应与 tensor/pipeline parallel world size 匹配；vLLM 默认可能占用大部分可见 GPU 显存，需设置 `gpu_memory_utilization`。
- 多个 Python Backend Server 实例要使用不同的共享内存区域前缀；容器还需足够 `/dev/shm` 和 IPC 配置。
- 流式请求必须处理多个响应及 FINAL；客户端取消会映射为引擎 abort。
- vLLM Python API 随版本变化较快，升级时需同时验证 backend 兼容代码、模型参数和指标行为。
- 自定义指标默认关闭，因为采集和上报可能影响性能；开启时还会影响引擎前端多进程/ZMQ 路径选择。

## 代码入口

- `src/model.py`：Python Backend 生命周期、线程模型和生成循环。
- `src/utils/request.py`：Triton 请求到 vLLM 的适配与响应构造。
- `src/utils/vllm_backend_utils.py`：引擎构建与版本兼容。
- `src/utils/metrics.py`：vLLM 指标映射。
- `samples/model_repository/`：模型配置与引擎参数示例。
