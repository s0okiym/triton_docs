# PyTorch Backend

## 核心功能

`pytorch_backend` 通过 LibTorch 在 Triton 中运行两类模型：TorchScript `model.pt`，以及 AOT Inductor 编译打包的 PT2 `model.pt2`。它负责张量与 `torch::jit::IValue`/AOTI 参数互转、设备与 stream 管理、批次执行及输出拆分，不直接执行任意 Python 模型源码。

## 加载与推理流程

![PyTorch 后端流程](assets/pytorch-backend-flow.svg)

1. `GetModelInfo` 根据模型文件和 `platform` 选择 PT 或 PT2 路径；PT2 要求 `platform: "torch_aoti"`。
2. ModelState 加载模型，InstanceState 绑定 CPU/GPU 设备；PT2 通过 `AOTIModelPackageLoader` 读取包和 call specification。
3. 每批由 `BackendInputCollector` 收集并构造 torch tensor/IValue；TorchScript 调用 `forward`，PT2 调用 AOTI runner。
4. 输出经类型、形状和设备处理后由 `BackendOutputResponder` 返回。

## 核心机制

- **双执行路径**：`src/pt/` 对应 TorchScript，`src/pt2/` 对应 AOT Inductor，共享外层 Backend ABI 和公共数据组件。
- **TorchScript IValue 适配**：支持按配置把输入组织为参数或字典，处理 tensor、字符串及输出容器。
- **PT2 call spec 映射**：可用 `INPUT__n`/`OUTPUT__n` 序号名，也可用 `ARGS[...]`、`KWARGS[...]`、`RESULT[...]` 名称访问嵌套张量。
- **设备与并发**：实例状态持有模型执行所需设备和 CUDA 上下文；不同实例可并行，同一实例按 Core 约定串行进入。
- **PT2 原生初始化钩子**：可选 `MODEL_INIT_LIBRARY` 在包加载前调用受信共享库，用于注册包外权重或自定义算子状态。

## 上下游与 API 边界

| 方向 | 对端 | 边界 |
|---|---|---|
| 上游 | Triton Core | `backend: "pytorch"`；TorchScript 或 `platform: "torch_aoti"` |
| 下游 | LibTorch/AOTI | `torch::jit::load`、`forward`、`AOTIModelPackageLoader` |
| 输入 | 模型仓库 | `model.pt` 或 `model.pt2`、`config.pbtxt`、可选受信初始化库 |
| 输出 | Core/客户端 | 标准 Triton 张量；PT2 嵌套结构按 call spec 展平为独立 I/O |

## 设计要点

- 用平台字段显式区分两套 ABI 和模型包格式，避免把 PT2 当作 TorchScript 反序列化。
- 通用批次收集和输出拆分复用 Backend 组件，框架路径只处理 torch 类型与执行。
- PT2 以导出时的 call spec 为真实接口，序号名和结构名都映射到同一叶子张量序列。
- 原生初始化钩子保持固定 C 入口，不把模型特定业务依赖链接进后端。

## 注意事项

- 普通 Python `nn.Module` 必须先 script/trace 或导出编译；当前后端要求与对应 NGC PyTorch 构建匹配的 patched LibTorch。
- PT2 动态批处理要求导出时把首维声明为动态；嵌套复杂 I/O 的批处理、字符串张量和 RHEL 构建仍有限制。
- PT2 的 dict/tuple/list 叶子必须是 tensor，字典 key 不能包含空白、方括号等不可映射字符。
- `MODEL_INIT_LIBRARY` 会在 Server 进程内执行原生代码，只能指向管理员控制的受信库。
- TorchScript 的 tracing 可能固化控制流；输入类型、形状、设备和自定义算子必须在导出与运行环境间一致。

## 代码入口

- `src/libtorch.cc`：格式分派和 Backend 生命周期。
- `src/pt/model_state.cc`、`src/pt/model_instance_state.cc`：TorchScript 路径。
- `src/pt2/model_state.cc`、`src/pt2/model_instance_state.cc`、`src/pt2/call_spec.cc`：PT2 路径。
- `src/libtorch_utils.cc`、`src/string_utils.cc`：张量与字符串转换。
