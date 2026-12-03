# Model Analyzer

## 核心功能

`model_analyzer` 是离线 CLI 工具，通过真实负载测量搜索更合适的 Triton 模型配置。它覆盖单模型、多模型并发、ensemble、BLS 和 LLM 场景，输出配置变体、测量数据、汇总/详细报告及图表。它不参与在线请求处理。

## 搜索与测量流程

![Model Analyzer 流程](assets/model-analyzer-flow.svg)

1. `model-analyzer profile` 合并 CLI/YAML 配置，检查 GPU，创建输出模型仓库，并按 launch mode 连接或启动 Triton。
2. RunConfigGenerator 按 brute、quick 或 Optuna 模式生成 RunConfig；每项包含一个或多个模型配置和 Perf Analyzer 配置。
3. ModelManager 逐个执行合法组合，MetricsManager 加载模型变体、运行 Perf Analyzer，采集服务端和 GPU 指标。
4. 测量结果按 objectives 加权并由 QoS constraints 过滤，搜索器利用上一轮结果选择后续组合。
5. 每轮保存 checkpoint，最终排序并导出最佳配置、表格和报告；`report` 可从 checkpoint 重新生成详细报告。

## 核心机制

- **搜索策略**：automatic/manual brute 做穷举或显式扫描，quick 用启发式 hill climbing 稀疏搜索，Optuna 做更广参数的超参优化。
- **统一运行配置**：RunConfig 把模型变体与负载参数绑定，多模型并发时包含多个 ModelRunConfig，保证测量环境可复现。
- **四种接入方式**：`local` 启动本地二进制，`docker` 创建兄弟容器，`remote` 连接已有 Server，`c_api` 由 Perf Analyzer 进程内调用 Core。
- **测量与约束**：组合 Perf Analyzer 的吞吐/延迟、Triton 服务指标和 DCGM GPU 指标；ConstraintManager 过滤不满足延迟等 QoS 的结果。
- **状态恢复**：AnalyzerStateManager 保存搜索进度、测量、GPU 标识和结果，支持中断后继续及离线报告。

## 上下游与 API 边界

| 方向 | 对端 | 边界 |
|---|---|---|
| 上游 | 用户/CI | `model-analyzer profile|report`、YAML、CLI 参数 |
| 下游 | Triton Server | HTTP/gRPC 模型管理与指标；local/docker/remote/c_api 生命周期控制 |
| 下游 | Perf Analyzer | 每个 RunConfig 的并发、请求速率、输入数据和测量输出 |
| 侧向 | DCGM/GPU | 利用率、功耗、显存等设备指标 |
| 输出 | 部署系统 | output model repository、checkpoint、CSV/PDF 等报告 |

## 设计要点

- 配置生成、执行测量、结果评估和报告分层，搜索算法只依赖标准化测量结果。
- 每轮反馈给 RunConfigGenerator，使穷举和启发式搜索共享同一执行管线。
- checkpoint 在模型和测量粒度保存，长搜索可恢复且报告无需重新压测。
- Server 启动方式被工厂抽象，搜索逻辑不感知本地进程、容器或远程连接差异。

## 注意事项

- 测量结果只对相近硬件、模型、输入分布和负载有效；生产流量变化后应重新验证。
- `remote` 模式要求显式模型控制，并应独占 Server 和 GPU；其他已加载模型或背景任务会污染结果。
- `docker` 模式挂载 Docker socket 且启动兄弟容器，路径必须按宿主机可见性配置，权限影响需单独评估。
- `c_api` 的服务/GPU 指标由工具补充采集，通常不如直接服务指标精确，GPU 利用率和功耗可能低估。
- 输出目录默认防止覆盖；`--override-output-model-repository` 会删除已有输出，应使用专用目录。
- 搜索空间与并发乘积可能产生大量执行，先用 quick/有限 sweep 缩小范围，再细测候选。

## 代码入口

- `model_analyzer/entrypoint.py`：CLI、Server 生命周期和子命令。
- `model_analyzer/analyzer.py`：profile/report 总编排。
- `model_analyzer/model_manager.py`：RunConfig 执行与结果反馈。
- `model_analyzer/config/generate/`：配置空间与搜索。
- `model_analyzer/record/metrics_manager.py`、`model_analyzer/perf_analyzer/`：测量。
- `model_analyzer/result/`、`model_analyzer/reports/`、`model_analyzer/state/`：排序、报告和恢复。
