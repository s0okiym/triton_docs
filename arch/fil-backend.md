# FIL Backend

## 核心功能

`fil_backend` 面向 XGBoost、LightGBM、Scikit-Learn、cuML 等树模型提供低延迟批量推理。模型统一经 Treelite 导入，再由当前实现中的 nvForest CPU/GPU 执行器预测；可选 TreeSHAP 输出特征贡献值。RAPIDS Triton 组件封装批次、buffer 和设备内存。

## 加载与推理流程

![FIL 后端流程](assets/fil-backend-flow.svg)

1. ModelState 解析 `model_type`、`is_classifier`、输出和性能参数，按格式读取 XGBoost、LightGBM 或 Treelite 模型。
2. InstanceState 根据 `instance_group` 创建 CPU 或 GPU 执行器，二者共享 Treelite 模型表示。
3. `RapidsModel::predict` 取得 `input__0`/`output__0`，根据输入位置、批次大小和 `transfer_threshold` 选择 host/device 路径。
4. nvForest 完成预测，必要时拷贝输出到请求目标内存；配置 `treeshap_output` 时再计算 TreeSHAP。

## 核心机制

- **统一模型导入**：XGBoost UBJSON/JSON/legacy binary、LightGBM text、Treelite checkpoint 都归一到 Treelite；Scikit-Learn/cuML 通常先转换。
- **CPU/GPU 同构接口**：`ForestModel<HostMemory>` 与 `ForestModel<DeviceMemory>` 以模板特化封装 nvForest，调用方使用同一 `predict`。
- **数据位置决策**：优先避免小批次的无效 H2D 拷贝；超过阈值才迁移到 GPU，输入输出位置不一致时使用临时 buffer。
- **批量与布局优化**：Triton 动态批处理提高树遍历并行度，布局、chunk 等参数控制执行器内部组织方式。
- **可解释输出**：主预测与 TreeSHAP 共用输入和 Treelite 表示，按配置选择 CPU/GPU SHAP 实现。

## 上下游与 API 边界

| 方向 | 对端 | 边界 |
|---|---|---|
| 上游 | Triton Core | `backend: "fil"`，`src/api.cc` 导出标准 Backend ABI |
| 下游 | Treelite、nvForest、RAPIDS | 模型反序列化、CPU/GPU 预测、RAFT/CUDA stream |
| 输入 | 模型仓库与客户端 | FP32 `input__0[features]`，格式参数和模型文件 |
| 输出 | Core/客户端 | FP32 `output__0`，可选 `treeshap_output`；分类维度取决于 `predict_proba` |

## 设计要点

- 序列化格式与执行设备解耦：Treelite 负责“模型是什么”，ForestModel 负责“在哪里算”。
- 数据搬迁按批次成本动态选择，而不是假设 GPU 对所有请求都更快。
- 复用 RAPIDS Triton 的 Batch/Tensor/Buffer 抽象，显式携带 memory type、device 和 stream。
- 使用 Triton 动态批处理形成大批量，避免在协议层为树模型单条同步执行。

## 注意事项

- 当前 I/O 使用 FP32；输入输出名称固定为 `input__0`/`output__0`，配置维度不含 batch 维。
- 分类和回归必须正确设置 `is_classifier`；概率输出的维度与类别数、二分类特殊编码有关。
- `KIND_AUTO` 会在有兼容 GPU 时选择 GPU，否则回退 CPU；多实例和大 `max_batch_size` 会放大内存池需求。
- `transfer_threshold`、布局等性能参数应基于目标模型和真实流量实测，不能照搬通用最优值。
- 模型支持受格式版本和算子语义限制，部署前应检查 `docs/model_support.md` 并做数值一致性验证。

## 代码入口

- `src/api.cc`：Backend ABI 适配。
- `src/model.h`：主预测、内存位置选择和 TreeSHAP 调度。
- `src/tl_model.h`：Treelite 模型导入。
- `src/cpu_forest_model.h`、`src/gpu_forest_model.h`：nvForest 执行。
- `rapids_triton_python/`、`src/rapids_triton/`：通用 RAPIDS Triton 支持。
