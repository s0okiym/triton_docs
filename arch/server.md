# Server：进程、协议端点与运维接口

## 核心功能

`server` 构建 `tritonserver` 可执行程序，是部署入口和协议适配层。它解析命令行、创建 Core、装载启用的服务端点，并负责日志、追踪、共享内存、指标和优雅退出。模型调度与后端执行由 `core` 完成，本模块不重复实现。

## 启动与请求流程

![Server 流程](assets/server-flow.svg)

1. `src/main.cc` 解析参数并生成 `TRITONSERVER_ServerOptions`。
2. 通过 `TRITONSERVER_ServerNew` 创建 Core，再启动编译时启用且配置允许的端点。
3. HTTP/gRPC 等适配器校验并解码请求，转换为 Core 推理请求；响应经同一适配器编码返回。
4. 收到退出信号后停止接收流量，按配置等待或强制结束，再销毁端点、追踪器和 Core。

## 核心机制

- **多端点复用同一 Core**：默认 HTTP `:8000`、gRPC `:8001`、Prometheus 指标 `:8002`；还可编译 SageMaker、Vertex AI 等适配端点。Python OpenAI 兼容前端位于 `python/openai`。
- **协议扩展**：实现 KServe v2 推理、健康、元数据、模型管理，以及 generate、共享内存等扩展；实际可用项受编译选项和命令行限制。
- **进程级服务管理**：`SharedMemoryManager` 管理系统/CUDA 共享内存注册；`TraceManager` 汇总追踪；端点共享同一个 `TRITONSERVER_Server`。
- **可裁剪构建**：HTTP、gRPC、指标、追踪、存储和云端点由 CMake 功能开关控制，未编译能力不能靠运行时参数补齐。

## 上下游与 API 边界

| 方向 | 对端 | 边界 |
|---|---|---|
| 上游 | 应用、`client`、负载均衡器 | HTTP/REST、gRPC；TLS 与鉴权通常由前置网关提供 |
| 下游 | `core` | `triton/core/tritonserver.h` C API，请求、响应和回调 |
| 输入 | 模型仓库、命令行、环境 | 模型文件、`config.pbtxt`、仓库与端点配置 |
| 侧向 | 监控系统、共享内存客户端 | `/metrics`、追踪输出、系统/CUDA 共享内存注册接口 |

## 设计要点

- Server 保持“薄适配层”，避免把调度或框架逻辑放入协议代码。
- 所有协议最终共享同一模型生命周期与统计语义，保证不同入口行为一致。
- 启动参数先转成 Core Options，端点只保留自身配置，降低组件耦合。
- 优雅停机区分停止接流与强制清理，避免无限等待损坏部署滚动升级。

## 注意事项

- Triton 本身不是完整的认证/授权边界；生产环境应配置网关、网络隔离和 API 限制。
- 模型仓库及其原生后端属于可信代码来源，不能加载不可信共享库或模型包。
- 端口、编译开关和协议能力随发布版本变化，部署时应锁定同一发布分支。
- 默认端口只是惯例，容器与多实例部署要避免端口、共享内存区域名冲突。

## 代码入口

- `src/main.cc`：进程生命周期与端点启停。
- `src/command_line_parser.cc`：命令行到服务配置。
- `src/http_server.cc`、`src/grpc/`：协议适配。
- `src/shared_memory_manager.cc`、`src/tracer.cc`：共享内存与追踪。
- `build.py`、`CMakeLists.txt`：完整镜像和功能组合构建。
