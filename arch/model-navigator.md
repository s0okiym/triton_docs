# Model Navigator

## 核心功能

`model_navigator` 是模型优化与交付工具包，把 PyTorch、TensorFlow、ONNX 模型自动导出/转换为 TorchScript、ONNX、TensorRT、Torch-TensorRT 等格式，并执行正确性验证、性能 profiling 和最佳运行时选择。结果可用于 Python 原地优化、PyTriton 或生成 Triton model store；它不在 Triton 在线请求路径中。

## 优化与交付流程

![Model Navigator 流程](assets/model-navigator-flow.svg)

1. 用户调用框架专属 `nav.torch.optimize`、`nav.tensorflow.optimize`、`nav.onnx.optimize`，或用 `nav.Module` 包装原地优化组件。
2. builders 生成有序 Pipeline，预处理样本与签名，再执行 export、conversion 和最大 batch 探测。
3. 各候选格式通过 Runner 执行，和源模型比较输出并测量延迟/吞吐；可选命令失败可隔离，必需命令失败终止。
4. PipelineContext 持续保存命令状态与产物，PackageBuilder 汇总模型、runner、验证和性能结果。
5. 按策略选择最佳格式，`load_optimized` 替换原地执行后端，或以 `triton_model_store`/PyTriton API 输出部署产物。

## 核心机制

- **Command Pipeline**：每个 Pipeline 包含 ExecutionUnit；Command 执行具体任务，Runner 屏蔽不同格式和设备运行差异，Context 在步骤间传递并持久化结果。
- **多格式候选**：框架专属入口构造不同 builders，TensorRT profile、精度和自定义 config 控制转换空间。
- **正确性优先**：转换后使用相同样本与源模型比较，可附加 `verify_func`；性能最优只在满足验证与策略的候选中选择。
- **Inplace 优化**：`nav.Module` 代理原 PyTorch 组件，保留原 pipeline 调用方式，加载最佳 Runner 后切换到优化实现。
- **错误隔离与可恢复产物**：部分转换在 multiprocessing `spawn` 子进程中执行，Workspace 和 Package 记录中间产物及状态。

## 上下游与 API 边界

| 方向 | 对端 | 边界 |
|---|---|---|
| 上游 | 数据科学/部署代码 | `optimize`、`profile`、`nav.Module`、`load_optimized`、Package API |
| 下游 | 框架与编译器 | PyTorch/TensorFlow/ONNX 导出器、Torch-TensorRT、TensorRT、ONNX Runtime |
| 输入 | 用户样本与配置 | 有长度 dataloader、签名、目标格式、设备、优化策略、容差 |
| 输出 | Python/PyTriton/Triton | 优化 Runner、Package/Workspace、Triton model repository 与配置 |
| 相邻工具 | Model Analyzer | Navigator 选模型格式；Analyzer 进一步搜索 Triton 服务配置，两者职责不同 |

## 设计要点

- 把导出、转换、验证和性能测量拆成可组合命令，统一记录状态，避免单体式“转换脚本”。
- 模型格式与执行 Runner 分离，同一正确性/性能框架可比较多个后端。
- Workspace 保存完整证据链，最佳结果不仅是一个文件，还包括来源、验证和性能元数据。
- 原地代理保持用户 pipeline 结构，优化组件级模型而不要求重写上层业务逻辑。

## 注意事项

- dataloader 必须代表真实输入，样本首元素按约定提供 batch size；动态形状和 TensorRT profile 要覆盖生产范围。
- 转换可能改变数值精度、控制流和动态行为，不能只以“转换成功”判断可用，需设置业务容差并检查验证结果。
- `spawn` 会重新导入脚本全局作用域，优化入口必须放在 `if __name__ == "__main__":` 或主进程保护中。
- 框架、CUDA、TensorRT 和 ONNX Runtime extras 版本需匹配；某候选失败不必然影响其他候选，但必需阶段失败会终止。
- 最快结果依赖样本、batch 和测量策略；`nav.profile` 当前主要覆盖静态 batch 场景。
- Triton model store 只是部署产物，服务实例数、动态批处理等配置仍可再由 Model Analyzer 优化。

## 代码入口

- `model_navigator/torch/`、`tensorflow/`、`onnx/`：框架专属公开入口。
- `model_navigator/pipelines/pipeline_manager.py`、`pipeline.py`：管线构建与执行。
- `model_navigator/commands/`、`model_navigator/runners/`：转换命令与运行时抽象。
- `model_navigator/package/`：Package 构建、结果查询与交付。
- `model_navigator/inplace/`：`nav.Module`、原地优化和最优 Runner 加载。
- `model_navigator/triton/`、`pytriton/`：部署产物边界。
