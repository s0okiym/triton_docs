# OpenVINO Backend

## 核心功能

`openvino_backend` 使用 OpenVINO C++ API 在 Triton 中执行 IR、ONNX、TensorFlow SavedModel、TensorFlow Lite 和 PaddlePaddle 模型。PyTorch 模型需先转换。默认面向 Intel CPU，也可通过 `TARGET_DEVICE` 选择 GPU、NPU、AUTO、MULTI 或 HETERO，前提是镜像和设备驱动支持。

## 加载与推理流程

![OpenVINO 后端流程](assets/openvino-backend-flow.svg)

1. ModelState 读取模型与配置，通过 `ov::Core` 加载模型，处理 reshape、布局和配置自动补全。
2. 按目标设备及性能参数编译模型，每个 Triton 实例创建 `ov::InferRequest`。
3. `ProcessRequests` 计算批次形状，收集输入并设置到 OpenVINO tensor。
4. 执行 InferRequest，读取输出并由 `BackendOutputResponder` 按请求返回。

## 核心机制

- **编译模型与请求分离**：模型级状态管理 `ov::Core`/模型和编译产物，实例级状态持有 InferRequest 与设备上下文。
- **动态形状**：可使用模型本身的动态维度，或以 `RESHAPE_IO_LAYERS=YES` 按 Triton 配置重塑 I/O；不支持的拓扑在加载或请求阶段报错。
- **批处理适配**：可跳过 OpenVINO 动态 batch 设置；固定 batch 模型可通过 `ENABLE_BATCH_PADDING` 补齐不足批次，以额外计算换兼容性。
- **性能提示**：`PERFORMANCE_HINT`、`NUM_STREAMS`、推理/编译线程数和 BF16 hint 映射为 OpenVINO 属性。
- **配置自动补全**：从模型签名补齐 I/O 和可批处理信息；未指定调度器且可批处理时可启用动态批处理。

## 上下游与 API 边界

| 方向 | 对端 | 边界 |
|---|---|---|
| 上游 | Triton Core | `backend: "openvino"`，Backend ABI、模型配置和实例生命周期 |
| 下游 | OpenVINO Runtime | `ov::Core`、CompiledModel、InferRequest、device properties |
| 输入 | 模型仓库 | 默认 `model.xml`，或以 `default_model_filename` 选择其他支持格式 |
| 输出 | Core/客户端 | Triton 标准输出张量；设备专用内存细节不暴露给协议层 |

## 设计要点

- 以 OpenVINO 编译模型作为优化边界，以 InferRequest 作为并发执行边界。
- Triton 批次维度和 OpenVINO 模型形状显式转换，避免隐式假设两者布局一致。
- 设备与性能策略全部下沉到 OpenVINO 属性，后端不重复实现硬件调度。
- 自动补全只利用模型确实提供的信息，信息不足时保留显式配置要求。

## 注意事项

- 公共镜像默认仅保证 Intel CPU；CPU 插件不等于 Intel iGPU 支持。GPU/NPU 需额外驱动、设备映射和权限。
- 标量输入、无输出名模型和维度范围 reshape 当前不受支持；动态维 `-1` 也不代表任意模型拓扑都能接受。
- `ENABLE_BATCH_PADDING` 会引入额外计算和拷贝，不应作为长期替代动态 batch 模型导出。
- 吞吐模式下实例数、NUM_STREAMS、推理线程和客户端并发要统一预算，避免 CPU 过度订阅。
- 自定义 CPU extension、`TARGET_DEVICE` 与模型格式均受 OpenVINO 版本和平台支持矩阵约束。

## 代码入口

- `src/openvino.cc`：ModelState、ModelInstanceState、InferRequest 和批次执行。
- `src/openvino_utils.cc`：配置、数据类型和属性转换。
- `Dockerfile.drivers`：Intel GPU/NPU 运行时驱动补充。
