# Core：模型生命周期、调度与推理核心

## 核心功能

`core` 构建 `libtritonserver.so`，实现模型仓库管理、后端加载、请求校验、调度与批处理、资源限制、内存管理、响应回调、缓存、统计和追踪。它既可被 `server` 使用，也可通过 C API 嵌入应用；没有后端时不能独立执行模型。

## 推理流程

![Core 推理流程](assets/core-flow.svg)

1. 模型仓库管理器解析版本和 `config.pbtxt`，加载后端共享库并创建模型、实例和调度器。
2. `TRITONSERVER_ServerInferAsync` 完成请求准备和校验，解析实际模型版本后异步提交。
3. 每模型调度器选择默认、动态、序列或集成调度；速率限制器协调跨模型资源。
4. 批次进入实例队列，Core 调用 `TRITONBACKEND_ModelInstanceExecute`。
5. 后端发送响应并释放请求，Core 完成内存回收、统计、追踪和上层回调。

## 核心机制

- **仓库与生命周期**：`model_repository_manager` 支持加载、卸载、轮询或显式控制；`backend_manager` 解析共享库，模型对象共享配置，实例对象绑定执行资源。
- **调度器**：动态批处理合并兼容请求；序列批处理按 correlation ID 维护序列与隐式状态；ensemble scheduler 组织模型间张量流；无批处理配置时直接调度。
- **资源治理**：`RateLimiter` 按模型、实例和设备资源约束并发；动态批处理兼顾等待时间与批次大小。
- **内存与数据面**：请求/响应使用 buffer attributes 描述 CPU、pinned、CUDA 等位置；内存管理器、response allocator 和缓存接口避免协议层参与框架内存分配。
- **异步可观测性**：请求携带 trace 与统计上下文，响应完成回调驱动 Server；响应缓存可复用相同请求结果。

## 上下游与 API 边界

| 方向 | 对端 | 边界 |
|---|---|---|
| 上游 | `server` 或嵌入式应用 | `include/triton/core/tritonserver.h`：Server、InferenceRequest、Response、Allocator、Metrics |
| 下游 | 原生后端 | `tritonbackend.h`：Backend/Model/Instance 生命周期及 Request/Response |
| 下游 | 响应缓存实现 | `tritoncache.h` 缓存查找、插入与条目管理 |
| 输入 | 文件/云模型仓库 | 模型版本、配置、repository agent 与文件系统抽象 |
| 输出 | 监控与调用方 | 统计、指标、trace、异步响应与错误 |

## 设计要点

- **控制面与数据面分离**：模型加载和配置变更不侵入推理热路径。
- **每模型调度、每实例执行**：调度策略独立配置，同一实例不并发执行，不同实例可并行。
- **明确所有权**：异步请求、响应、buffer 和 error 都由 API 约定释放方，支撑跨 ABI 调用。
- **策略可替换**：调度、缓存、仓库代理、内存分配和后端均通过边界接口组合。

## 注意事项

- C API 回调可能在工作线程发生；回调内不得破坏尚未完成请求的所有权或假设单线程。
- 普通模型每请求应有且仅有一个最终响应；解耦模型可多次响应，但必须正确发送 FINAL 标志。
- 动态/序列批处理对输入形状、控制输入和状态配置有约束，不能只调大 batch 参数。
- Core、后端与客户端发布分支及 Backend ABI 主版本必须兼容；编译宏还会裁剪运行能力。
- 集成模型不是通用 Python 工作流，复杂分支逻辑应使用 BLS 或外部编排。

## 代码入口

- `src/tritonserver.cc`：稳定 C API 到内部对象的适配。
- `src/server.cc`、`src/model.cc`：服务与模型生命周期。
- `src/dynamic_batch_scheduler.cc`、`src/sequence_batch_scheduler/`、`src/ensemble_scheduler/`：调度。
- `src/backend_manager.cc`、`src/backend_model_instance.cc`：后端装载与执行。
- `src/infer_request.cc`、`src/infer_response.cc`：请求响应及内存语义。
