# Backend：后端 ABI 与公共开发组件

## 核心功能

`backend` 是自定义后端的开发工具包和文档仓库，不是具体模型运行时。它说明 Core 如何发现后端共享库，并提供 C++ 公共组件，简化模型状态、批次输入收集、输出响应、内存跟踪和字符串处理。ONNX Runtime、PyTorch、OpenVINO、FIL 等后端复用这些组件。

## 加载与执行流程

![Backend 生命周期](assets/backend-flow.svg)

1. 模型配置以 `backend: "<name>"` 选择实现，Core 按版本目录、模型目录、全局后端目录顺序查找 `libtriton_<name>.so`；`runtime` 可覆盖默认库名。
2. Core 依次调用 Backend、Model、ModelInstance 的初始化钩子；模型级状态被实例共享，实例级状态相互隔离。
3. 调度器把一组请求交给唯一的必需入口 `TRITONBACKEND_ModelInstanceExecute`。
4. 后端读取输入、执行计算、创建并发送响应，最后释放请求；卸载时按相反层次 Finalize。

## 核心机制

- **三级状态模型**：Backend 全局共享，Model 对某模型版本共享，ModelInstance 对应 `instance_group` 创建的实例。
- **C ABI 稳定边界**：后端导出 `extern "C"` 钩子，参数和错误通过 `TRITONBACKEND_*`、`TRITONSERVER_*` 对象传递，避免 C++ 类型跨动态库边界。
- **输入收集**：`BackendInputCollector` 合并同一批中分散在 host/device 的 input buffer，必要时进行 pinned/CUDA 拷贝并维护流同步。
- **输出响应**：`BackendOutputResponder` 按每请求输出形状拆分批次结果，利用 response allocator 获取目标内存。
- **辅助能力**：`BackendModel`、`BackendModelInstance` 管理配置与状态，`BackendMemory`/`DeviceMemoryTracker` 提供分配和使用量报告。

## 上下游与 API 边界

| 方向 | 对端 | 边界 |
|---|---|---|
| 上游 | `core` | 加载共享库并调用 `TRITONBACKEND_Initialize/ModelInitialize/ModelInstanceExecute` 等导出函数 |
| 下游 | 框架或自定义逻辑 | 后端自行调用 LibTorch、ONNX Runtime、OpenVINO、Treelite 或业务代码 |
| 输入 | Core 请求与模型仓库 | `TRITONBACKEND_Request/Input`、模型配置、模型文件 |
| 输出 | Core 响应与分配器 | `TRITONBACKEND_Response/Output`、`TRITONBACKEND_RequestRelease` |

## 设计要点

- 业务后端只实现框架适配，通用拼接、拆分和内存语义复用公共组件。
- 状态按 Backend/Model/Instance 分层，减少重复加载并明确并发范围。
- 输入和输出统一走 collector/responder，避免各后端重复实现跨内存类型的边界情况。
- 配置自动补全只能在模型初始化阶段更新允许的字段，不能任意改写用户配置。

## 注意事项

- 同一实例的 Execute 不并发，不同模型或实例可并发；全局缓存和模型共享状态必须自行保证线程安全。
- 进入 Execute 后后端取得请求所有权；处理失败也要逐请求返回错误并释放，不能简单泄漏或重复释放。
- 普通事务必须完成一次响应；解耦事务可多次或零次数据响应，但最终完成语义必须明确。
- 使用 collector/responder 时要遵守 CUDA stream 与 buffer 生命周期，不能在异步拷贝完成前释放源数据。
- Backend API 主版本必须一致，次版本需满足编译时要求；所有原生代码与模型仓库都应视为可信输入。

## 代码入口

- `include/triton/backend/backend_model.h`、`backend_model_instance.h`：状态基类。
- `include/triton/backend/backend_input_collector.h`、`backend_output_responder.h`：批次数据面。
- `src/backend_memory.cc`、`src/device_memory_tracker.cc`：内存辅助。
- `examples/`：最小后端、批处理策略与完整模型仓库示例。
- Core 的 ABI 定义位于 `core/include/triton/core/tritonbackend.h`。
