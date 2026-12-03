# Triton 模块架构文档

本文档集按 `/root/triton` 下的顶层代码仓库划分模块，描述当前工作区 `main` 分支快照的架构。重点是模块职责、运行机制、交互边界和设计约束；具体参数与版本支持以对应发布分支为准。

## 服务与扩展

- [Server：进程、协议端点与运维接口](server.md)
- [Core：模型生命周期、调度与推理核心](core.md)
- [Backend：后端 ABI 与公共开发组件](backend.md)
- [Client：多语言客户端与数据传输](client.md)

## 推理后端

- [ONNX Runtime Backend](onnxruntime-backend.md)
- [OpenVINO Backend](openvino-backend.md)
- [PyTorch Backend](pytorch-backend.md)
- [FIL Backend](fil-backend.md)
- [vLLM Backend](vllm-backend.md)

## 引擎与模型工具

- [TensorRT-LLM](tensorrt-llm.md)：独立 LLM/视觉生成引擎；Triton 接入还需 `tensorrtllm_backend`，该适配仓库不在当前工作区。
- [Model Analyzer](model-analyzer.md)：基于实测搜索 Triton 模型配置。
- [Model Navigator](model-navigator.md)：模型导出、转换、验证、性能选择和部署产物生成。

## 整体关系

```text
应用 / 网关
   │  HTTP、gRPC、共享内存
   ▼
client ───────────────► server ── C API ──► core
                                              │
模型仓库 ◄── model_analyzer / model_navigator │
                                              ▼
                                  backend ABI / Python Backend
                                              │
                  ┌───────────────────────────┼──────────────────────────┐
                  ▼                           ▼                          ▼
       ONNX Runtime / OpenVINO /        FIL / vLLM             其他后端与引擎
       PyTorch / 自定义后端                                      （含 TRT-LLM 适配层）
```

每份文档配图均为独立 SVG，位于 `assets/`，可直接在 Markdown 查看器中显示。
