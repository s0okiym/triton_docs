# ONNX Runtime Backend

## 核心功能

`onnxruntime_backend` 将 ONNX 模型接入 Triton，使用 ONNX Runtime C++ API 创建会话并执行。它把 Triton 的模型配置、批次张量和内存类型转换为 ORT Session/Run 配置，可按构建能力选择 CPU、CUDA、TensorRT 或 OpenVINO Execution Provider（EP）。

## 加载与推理流程

![ONNX Runtime 后端流程](assets/onnxruntime-backend-flow.svg)

1. `TRITONBACKEND_ModelInitialize` 创建 `ModelState`，读取 `model.onnx` 与配置，校验并自动补全输入、输出和批处理信息。
2. 每个实例创建 ORT Session，应用线程、图优化、内存和 EP 参数；TensorRT 不可执行的节点可由 CUDA EP 回退。
3. `ProcessRequests` 统计批次形状，使用 `BackendInputCollector` 汇集输入并绑定 `Ort::Value`。
4. `OrtRun` 同步执行 Session，`ReadOutputTensors` 通过 `BackendOutputResponder` 拆分并返回每请求结果。

## 核心机制

- **每实例会话**：ModelState 保存模型级配置，ModelInstanceState 持有设备、CUDA stream 和 ORT Session 等执行状态。
- **EP 组合**：CUDA EP 用于 NVIDIA GPU；TensorRT EP 提供图分区与引擎缓存；OpenVINO EP 用于相应 CPU 优化。EP 是否在二进制中可用由构建选项决定。
- **I/O 绑定**：数值张量尽量利用连续 buffer；字符串、动态形状和分散 buffer 走专门转换路径。
- **可选 I/O 池化**：`io_pooling=true` 为静态非字符串输入/输出保留实例级复用 buffer，动态维度按高水位增长，输出按目标内存位置分别池化。
- **线程池**：默认可按 Session 创建，也可通过 backend config 启用全局线程池，减少多实例线程重复。

## 上下游与 API 边界

| 方向 | 对端 | 边界 |
|---|---|---|
| 上游 | Triton Core | `backend: "onnxruntime"`，标准 Backend ABI 与 `config.pbtxt` |
| 下游 | ONNX Runtime | SessionOptions、ExecutionProvider、`Ort::Session::Run` |
| 输入 | 模型仓库 | ONNX 文件、I/O 签名、`optimization.execution_accelerators` 和 backend parameters |
| 输出 | Core/ensemble/客户端 | 按请求拆分的张量，host 或 CUDA 目标内存 |

## 设计要点

- 把 Triton 调度与 ORT 图执行解耦，ORT 只接收已经形成的一个执行批次。
- EP 配置从 Triton 模型配置映射到 ORT，统一部署入口，同时保留 ORT 的优化能力。
- collector/responder 集中处理跨内存拷贝，Session 只面对已绑定张量。
- I/O 池化以稳定地址和少分配换取常驻内存，默认关闭以避免意外占用。

## 注意事项

- ORT、CUDA、TensorRT、OpenVINO 与 Triton 版本必须匹配；TensorRT/OpenVINO EP 需要对应构建开关。
- 动态形状、ragged 输入和字符串张量不能简单套用静态连续内存优化；输出实际形状与声明不一致时可能报错。
- `io_pooling` 的内存按最大批次和实例数预留且不会收缩，还会禁用单连续请求的零拷贝路径，需实测后开启。
- INT8 校准表、TensorRT engine/timing cache 与模型及硬件相关，应隔离缓存目录并控制并发写入。
- 多实例叠加 ORT intra/inter-op 线程可能过度订阅 CPU；当前构建默认禁用 ORT telemetry，除非显式重新启用。

## 代码入口

- `src/onnxruntime.cc`：生命周期、Session、输入绑定、Run 和输出。
- `src/onnxruntime_loader.cc`：ORT 动态加载与全局环境。
- `src/onnxruntime_utils.cc`：配置和类型转换。
