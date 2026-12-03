# TensorRT-LLM

## 核心功能

`TensorRT-LLM` 是独立的 NVIDIA GPU 推理引擎和 Python/C++ 框架，面向 LLM、多模态及视觉生成。当前主路径以 PyTorch Executor 执行模型，提供优化 kernel、量化、连续批处理、KV Cache、采样、分布式并行和服务接口。它不是 Triton Backend 仓库；部署到 Triton 需要另外的 `tensorrtllm_backend` 适配层。

## 请求与解码流程

![TensorRT-LLM 解码流程](assets/tensorrt-llm-flow.svg)

1. 应用通过 `LLM`/`generate_async` 或 `trtllm-serve` 提交请求，输入处理器完成 tokenization 和可选多模态准备。
2. `GenerationExecutor` 把请求传给 worker/proxy；每个 rank 的 `PyExecutor` 在后台循环取请求。
3. Scheduler 选择本轮 prefill/decode 请求，KVCacheManager 分配或复用缓存块，ModelEngine 执行 GPU forward。
4. Sampler 根据 greedy、top-k、top-p、beam 等策略生成 token，更新增量输出、停止状态和 KV Cache。
5. 结果经 detokenization/后处理返回；未结束请求进入下一轮，结束请求释放资源。

## 核心机制

- **Executor 分层**：`LLM` 管理预处理、配置和结果；`GenerationExecutor` 抽象单进程 worker 与多进程 proxy/IPC/Ray/RPC；`PyExecutor` 驱动每步执行。
- **连续批处理与 KV Cache**：调度器在每步混合不同生命周期请求，缓存管理器负责块分配、复用和传输，避免按请求整段静态执行。
- **Overlap Scheduler**：默认在 GPU 执行第 n 步时处理第 n-1 步的 CPU 结果，以额外流水级隐藏同步和 Python 开销。
- **CUDA Graph**：对支持形状捕获图，批次可 padding 到已捕获尺寸，减少 kernel launch 和主机侧开销。
- **并行与分离部署**：支持 tensor/pipeline/expert 等并行；disaggregated serving 分离 prefill 与 decode，并通过 NIXL、UCX 或 MPI 传输 KV Cache。
- **独立 VisualGen**：`VisualGen` 与 `DiffusionExecutor` 服务 DiT 图像/视频生成，复用部分 kernel，但不属于 LLM 解码管线。

## 上下游与 API 边界

| 方向 | 对端 | 边界 |
|---|---|---|
| 上游 | Python 应用 | `tensorrt_llm.LLM`、`generate`、`generate_async`、`SamplingParams`、`TorchLlmArgs` |
| 上游 | 服务客户端 | `trtllm-serve` 提供 OpenAI 兼容 REST 与 gRPC；视觉生成使用单独参数和输出 |
| 下游 | GPU/通信栈 | CUDA、优化 C++ kernel、Nanobind、NCCL/MPI/Ray 及 KV 传输库 |
| 输入 | Hugging Face/本地模型 | 模型配置、权重、tokenizer、量化与并行配置 |
| 外部部署 | Triton | 由独立 `tensorrtllm_backend` 对接 Triton Backend/生成协议，不在本仓库实现 |

## 设计要点

- API、Executor、ModelEngine、Scheduler、KVCacheManager、Sampler 分层，便于替换模型实现和分布式拓扑。
- 配置由 `BaseLlmArgs`/`TorchLlmArgs` 校验，模型注册和架构特定默认值减少通用配置与模型差异耦合。
- 后台循环以“调度—资源—forward—采样—更新”为统一迭代模型，优化尽量不改变请求语义。
- CPU 结果处理与 GPU 下一步执行重叠，KV Cache 和 CUDA Graph 共同控制 LLM 的内存与 launch 瓶颈。

## 注意事项

- CUDA、GPU 架构、PyTorch、模型实现和通信库必须满足对应版本支持矩阵；kernel/量化能力并不跨所有硬件通用。
- KV Cache、CUDA Graph padding、并发上限和并行度共同决定显存，长上下文或多请求下不能只看权重大小。
- 多 rank 任一进程度量失败可能触发整个作业退出，重试前应停止并清理整个分布式作业。
- Overlap、投机解码、guided decoding 等会改变流水与资源占用，需用目标负载验证吞吐、首 token 延迟和正确性。
- `LLM`/`trtllm-serve` 与 Triton 的部署接口不同，不能把 `vllm_backend` 或 Triton Core 的调度配置直接套用到本引擎。

## 代码入口

- `tensorrt_llm/llmapi/llm.py`：`LLM` 公共 API 与请求结果。
- `tensorrt_llm/llmapi/llm_args.py`：配置模型。
- `tensorrt_llm/executor/executor.py`：Executor 抽象与进程/分布式创建。
- `tensorrt_llm/_torch/pyexecutor/py_executor.py`：后台调度执行循环。
- `tensorrt_llm/_torch/pyexecutor/kv_cache/`、`scheduler/`、`model_engine.py`、`sampler/`：核心子系统。
- `tensorrt_llm/serve/`、`tensorrt_llm/visual_gen/`：服务与视觉生成入口。
