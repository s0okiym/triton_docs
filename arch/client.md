# Client：多语言客户端与数据传输

## 核心功能

`client` 提供 Python、C++ 和 Java 客户端、协议生成代码及示例，封装健康检查、元数据、模型管理、统计和推理。Python/C++ 同时支持 HTTP 与 gRPC；Java HTTP 仅覆盖部分能力。该模块只负责调用 Server，不执行模型。

## 推理流程

![Client 推理流程](assets/client-flow.svg)

1. 应用创建协议客户端，准备输入名称、类型、形状与数据，并指定需要的输出和推理参数。
2. 小数据直接随 HTTP 二进制扩展或 gRPC 消息发送；大数据可注册系统/CUDA 共享内存，仅传输区域描述和偏移。
3. 同步 `infer`、异步 `async_infer` 或 gRPC 流式调用进入 Server。
4. 客户端校验响应错误，按名称读取输出为 NumPy、字节或 C++ buffer，并完成回调/流结束处理。

## 核心机制

- **统一概念模型**：HTTP 与 gRPC 都暴露 `InferenceServerClient`、`InferInput`、`InferRequestedOutput`、`InferResult` 等相近抽象。
- **多种调用方式**：阻塞、future/callback 异步、Python `asyncio`，以及 gRPC 双向流；流式 RPC 与普通异步请求不是同一机制。
- **序列化边界**：HTTP 使用 JSON 元数据加二进制张量扩展，gRPC 使用 protobuf；客户端处理线序、形状和数据类型转换。
- **共享内存**：Linux 提供 system/CUDA shared-memory 工具；客户端创建并写入区域，向 Server 注册后在请求中引用。
- **扩展点**：HTTP 支持压缩、TLS 和请求头插件；gRPC 支持 TLS、压缩、metadata 与 keepalive 等通道选项。

## 上下游与 API 边界

| 方向 | 对端 | 边界 |
|---|---|---|
| 上游 | 用户应用 | Python `tritonclient.http/grpc`、C++ `http_client.h/grpc_client.h`、Java HTTP API |
| 下游 | `server` | KServe v2 HTTP/gRPC 及 Triton 扩展协议 |
| 侧向 | Server 共享内存管理器 | 注册、注销 system/CUDA 区域；实际张量不走普通请求体 |
| 其他语言 | Server protobuf | 使用生成的 `service_pb2`/gRPC stub，可自行实现客户端 |

## 设计要点

- 协议差异被封装在相近 API 后，业务代码可复用输入输出准备逻辑。
- 控制信息与张量数据分离，大二进制数据避免 JSON Base64 膨胀。
- 同步、异步和流式共享结果类型，但生命周期由调用方式明确区分。
- 示例与生成代码独立保留，便于非官方语言直接基于协议接入。

## 注意事项

- HTTP 的 `async_infer` 不提供服务端流式推理；需要双向流时使用 gRPC stream API。
- 共享内存区域在相关请求全部完成前不能注销、关闭或覆写；Server 注册不等于自动管理客户端区域生命周期。
- 容器间使用 CUDA IPC 时通常需要 `--pid=host`，并正确传递 GPU 与共享内存权限。
- 字符串张量、ragged batch、decoupled 响应和二进制数据有专门编码规则，不能按普通连续数值数组假设。
- Python 可选依赖按 `http`、`grpc`、`cuda` 等 extra 安装；客户端与 Server 版本应保持发布兼容。

## 代码入口

- `src/python/library/tritonclient/http/`、`grpc/`：Python 同步、异步和流式客户端。
- `src/c++/library/http_client.h`、`grpc_client.h`、`common.h`：C++ 公共 API。
- `src/python/library/tritonclient/utils/`：共享内存与协议工具。
- `src/java/`、`src/grpc_generated/`：Java 与其他语言协议入口。
