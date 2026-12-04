# Triton 请求全流程、模型实例与并发调优

本文回答两个容易混淆的问题，并沿一次请求从客户端到响应完整展开：

- **模型权重在内存里是否只有一份？** 不一定。模型文件、模型级共享状态、实例级运行时权重是不同概念；是否共享由模型版本、设备、实例配置和后端实现共同决定。
- **多个请求并发到来是否必须串行？** 不需要全局串行。请求可以组成 batch 并行计算，也可以分发到多个模型实例并行执行；但按 Backend ABI 的通常约定，**同一个模型实例一次只执行一个批次**，该实例的后续批次要等待。

## 1. 先建立正确模型：Model 不等于 ModelInstance

Triton 中有三个层次：

| 层次 | 内容 | 生命周期与共享范围 |
|---|---|---|
| 模型仓库文件 | 权重文件、图结构、`config.pbtxt` | 磁盘/对象存储中的一份制品，可被多次读取 |
| Model / ModelState | 模型版本、配置、后端模型级状态 | 一个已加载模型版本对应一份，被它的实例共享 |
| ModelInstance / InstanceState | Session、InferRequest、设备、stream、workspace 等 | 由 `instance_group` 创建；不同实例可并行执行 |

请求自己的输入、输出、序列状态、KV Cache 条目和回调上下文又是另一层数据，**即使权重共享，这些运行状态也不能混为一份**。

### 1.1 同一 GPU 配置多个实例，权重到底共享还是复制？

**只凭 `count: 2, kind: KIND_GPU, gpus: [0]` 无法判断权重份数。** 这个配置只告诉 Core 在同一 GPU 创建两个 `TRITONBACKEND_ModelInstance`；Core 不负责扫描、去重或复制框架内部的权重。真正决定结果的是后端把模型对象放在 ModelState 还是 InstanceState，以及底层运行时提供的共享能力。

基于当前工作区源码，并补充调研当前上游 TensorRT Backend，结论如下：

| 后端/引擎 | 同一 GPU 多实例的权重或编译模型 | 默认行为与开关 | 每实例仍独立持有的资源 |
|---|---|---|---|
| **TensorRT Backend** | **静态形状模型共享同一个 `ICudaEngine`；动态形状模型每实例加载自己的 engine** | 默认启用 engine sharing，按 `(GPU ID, DLA core ID)` 缓存；检测到动态维度后禁用共享 | 每个实例/optimization profile 创建独立 `IExecutionContext`，另有 stream、event、I/O buffer、workspace 和 CUDA Graph |
| **ONNX Runtime Backend** | 每个实例创建独立 `OrtSession`；不能把它当成共享权重 | 共享进程级 `OrtEnv` 和模型级 SessionOptions，但 Session 不共享；当前后端未使用 ORT 的 initializer/pre-packed weights 跨 Session 共享 API | Session、IoBinding、RunOptions、EP 状态和 allocator；ORT 默认按 Session 保存 pre-packed 权重 |
| **PyTorch TorchScript** | 默认同设备各实例分别 `torch::jit::load`；开启后复用同一个 `torch::jit::Module` | `ENABLE_WEIGHT_SHARING=false` 为默认；设为 `true` 后按“当前模型版本 + 是否 GPU + device index”缓存 `shared_ptr<Module>` | stream、event、输入输出和本次执行状态 |
| **PyTorch PT2 / AOT Inductor** | 默认每实例创建 `AOTIModelPackageLoader`；开启后同设备复用 loader | 同样使用 `ENABLE_WEIGHT_SHARING`，默认关闭；共享键也是模型版本和设备 | stream、输入输出和 runner 调用状态 |
| **OpenVINO Backend** | 同一模型版本的同设备实例共享 `ov::CompiledModel`，不会为每实例重新 read/compile | ModelState 以 device 字符串缓存 CompiledModel，无需额外权重共享开关 | 每实例调用 `create_infer_request()`；InferRequest 有自己的输入输出 tensor 和执行状态 |
| **FIL Backend** | 每实例重新创建 TreeliteModel，并导入自己的 nvForest 执行模型 | ModelState 只共享配置、输出形状和参数，没有跨实例模型对象缓存 | TreeliteModel、nvForest model、RAFT handle/stream、可选 TreeSHAP model |
| **vLLM Backend** | 每个 TritonPythonModel 实例启动独立 AsyncEngine；适配层没有跨实例权重缓存 | 每个实例都在 `initialize()` 中创建引擎；应按独立引擎预算权重和 KV Cache | vLLM engine、worker、KV Cache、请求队列；TP/PP rank 保存权重分片 |
| **TensorRT-LLM** | 每个 worker 创建 PyExecutor/ModelEngine 并加载模型，没有通用“同 GPU 实例共享权重”机制 | 由 executor 和 `Mapping`/并行配置决定 rank 拓扑；数据并行是复制，TP/PP 等是按 rank 分片 | ModelEngine、模型对象、KV Cache、CUDA Graph、通信和执行状态 |
| **自定义 Backend** | 完全由实现决定 | 可以把只读模型放入 ModelState 并缓存，也可以在 InstanceState 中每实例加载 | 由实现保证共享对象的线程安全和生命周期 |

这里的“共享”有明确范围：通常是**同一 Server、同一后端、同一模型版本、同一设备**内共享，不是同名模型或相同文件的全局去重。不同模型名、不同版本或不同模型配置默认拥有不同 ModelState，不能据此假定共享。

### 1.2 是哪些因素决定共享或复制？

1. **对象所有权放在哪一层。** Core 提供 `TRITONBACKEND_ModelSetState` 和 `TRITONBACKEND_ModelInstanceSetState`，但不规定权重存哪里。后端把 engine/module 放进 ModelState 并给实例同一个指针，才有共享；在 InstanceInitialize 中独立 load，通常就是独立运行时对象。
2. **后端是否实现共享缓存。** 多实例本身不会自动触发共享。PyTorch 需要显式开关；FIL/vLLM 当前适配层没有跨实例缓存；OpenVINO/TensorRT 则在 ModelState 中实现了缓存。
3. **模型格式与形状。** TensorRT 当前实现只对静态形状共享 engine，动态形状直接改变结论。ONNX Runtime 还可能把原始 initializer 转成 pre-packed 权重；即使模型文件相同，这些转换结果默认也按 Session 保存。
4. **共享键是否一致。** 常见键包括模型版本、GPU ID、设备类型、DLA core 或 OpenVINO target device。跨 GPU 不共享同一块显存；不同版本也不会因为路径相同就自动共享。
5. **运行时和进程边界。** 同一进程中的 C++ 指针对象可以复用；独立引擎或 worker 不会自动复用普通 CUDA allocation。CUDA IPC 能显式共享指定 buffer，但不会根据“内容相同”自动去重权重。
6. **并发安全和模型是否有状态。** 只读权重可共享不代表整个模型对象可安全并发。PyTorch 官方后端文档明确提示 `ENABLE_WEIGHT_SHARING` 不应用于 stateful model；自定义后端还必须保护共享缓存并验证并发调用。
7. **执行资源是否可分离。** 最典型的是 TensorRT 共享只读 `ICudaEngine`，但每个并发实例仍创建独立 `IExecutionContext`；OpenVINO 共享 CompiledModel，但每个 InferRequest 分配自己的 I/O tensor。这是“共享权重且仍能并行”的关键。
8. **延迟初始化和 allocator 行为。** 权重、workspace、I/O 池或 CUDA Graph 可能在首次请求才分配；caching allocator 也会保留历史高水位。因此启动时看到的内存不一定代表稳态，稳态增量也不能直接等同于权重字节数。

还要区分两个容易混淆的“缓存”：TensorRT engine cache、模型仓库缓存等**磁盘复用**只减少构建/加载时间，不代表运行时共享显存；共享 allocator/arena 只复用内存管理结构，也不等于 initializer 只存一份。

### 1.3 从计算角度看：共享只读模型，隔离可写执行状态

“只要各实例的计算状态和中间变量独立，就可以共享权重”这个理解基本正确，但范围还要扩大：**每路并发执行需要独立的完整执行上下文和可写资源，不只是中间激活。** 如果权重只读、运行时支持从同一模型表示创建多个执行上下文，那么计算原理上不要求复制权重；实际复制往往是框架 API、并发安全或后端实现的选择。

| 资源 | 通常的共享方式 | 原因 |
|---|---|---|
| 只读权重、常量、只读计算图 | 可共享 | 推理只读取，描述“算什么、怎么算” |
| TensorRT `ICudaEngine`、OpenVINO `CompiledModel` | 可共享，取决于后端实现 | 可从同一模型表示创建多个执行对象 |
| ExecutionContext、InferRequest | 每实例独立 | 保存当前 shape、profile、输入输出绑定和执行状态 |
| 中间激活、workspace、输入输出 buffer | 每路执行独立 | 并发写入会互相覆盖 |
| CUDA stream、event、异步完成队列 | 通常每实例独立 | 划分并同步不同执行流 |
| 序列状态、KV Cache、采样/RNG 状态 | 每请求或每序列独立 | 是有状态计算的一部分 |
| allocator、线程池 | 可有条件共享 | 共享管理器不等于共享其分配的 buffer，还需同步和容量控制 |

TensorRT 可以直观表示为：

```text
共享 ICudaEngine：只读网络 + 权重 + tensor/profile 等编译信息
实例 0：IExecutionContext + workspace + I/O buffer + stream/event
实例 1：IExecutionContext + workspace + I/O buffer + stream/event
```

需要特别注意：

- **权重只读不等于整个模型对象线程安全。** `forward` 可能修改成员变量，自定义算子可能写全局 registry，运行时也可能有内部可变 cache。要区分“数学上的只读权重”和“实现上的可并发对象”。
- **动态 shape 不改变权重值。** 它改变的是执行计划、当前 shape 和资源需求；TensorRT Backend 因实现选择而禁用动态 engine 共享，不是权重本身无法共享。
- **独立执行状态不代表资源无限。** 即使完全共享权重，多实例仍会竞争 SM、显存带宽、allocator、CPU 和队列，也仍需要独立 workspace 和请求状态。
- **自定义后端需要主动实现上述边界。** 将只读对象放进 ModelState 只是第一步，还要保证缓存初始化、对象生命周期、并发调用和异常清理安全。

### 1.4 “权重文件”是否也包含执行相关元信息？

很多部署中称为“权重文件”的制品其实是**完整模型包**，不仅包含权重。即使纯 checkpoint 不含执行图，配套的模型配置也会影响执行方式。

| 模型制品 | 除权重外的典型内容 | 加载/编译后仍需创建 |
|---|---|---|
| Safetensors 等纯 checkpoint | 主要是 tensor 名称、shape、dtype、数值和少量 metadata | 模型对象、设备权重、计算图和执行资源 |
| Hugging Face 模型目录 | `config.json` 的层数、隐藏维度、上下文长度等；还可能有 tokenizer、generation config | 模型结构、并行分片、KV Cache 和引擎状态 |
| ONNX `.onnx` | 计算图、节点、opset、I/O 签名、动态维度和 initializer | 图优化、EP 分区、pre-packed 权重、allocator 和 Session 状态 |
| TorchScript `model.pt` | 权重、计算图、算子调用和控制流 | Module 运行时对象、设备 tensor 和执行上下文 |
| PyTorch PT2 `.pt2` | AOTI 编译代码、权重、call spec 和 I/O 结构 | loader/runner、设备上下文和 I/O 状态 |
| TensorRT `.plan` | 优化后的网络、权重、tensor/profile 信息及设备相关编译产物 | 每实例 ExecutionContext、workspace、绑定 buffer 和 stream/event |
| OpenVINO IR `.xml`/`.bin` | XML 保存图和 shape，BIN 保存权重 | 设备相关的 CompiledModel，以及每实例 InferRequest |
| XGBoost/Treelite | 树结构、split、叶值、类别和输出语义 | 按目标设备转换树布局并创建 nvForest 执行对象 |

因此，**模型文件是否“包含执行信息”与运行后“是否可共享”不是同一个问题**：

- ONNX、TorchScript 等文件中的图结构通常只读，但 Session/Module 实现未必跨实例共享。
- TensorRT plan 已包含大量执行相关信息，但仍要为每路执行创建上下文和可写资源。
- 原始 initializer 与运行时 pre-packed/重排后的权重可能不同；文件只有一份，不代表转换后的设备数据也只有一份。
- 模型文件中的静态配置不能保存某次请求的当前 shape、输入地址、KV Cache 或 stream 状态，这些必须在运行时维护。

### 1.5 源码和官方文档证据

- **TensorRT**：上游 [`model_state.cc`](https://github.com/triton-inference-server/tensorrt_backend/blob/main/src/model_state.cc) 的 `device_engines_` 按 GPU/DLA 缓存，注释明确静态模型共享、动态模型禁用；[`instance_state.h`](https://github.com/triton-inference-server/tensorrt_backend/blob/main/src/instance_state.h) 说明动态 shape 的 engine 由实例持有，并为 profile 创建 execution context。该仓库不在当前工作区，因此此项是对当前上游 `main` 的补充调研，实际发布分支仍需复核。
- **ONNX Runtime**：`onnxruntime_backend/src/onnxruntime.cc:410` 仍保留“是否可共享 OrtSession”的 FIXME，实例构造在 `onnxruntime.cc:1469` 调用 LoadModel，最终由 `onnxruntime_loader.cc:166` 创建 Session。ORT 官方 [C 文档](https://onnxruntime.ai/docs/get-started/with-c.html) 说明 pre-packed 权重默认按 Session 保存，只有显式使用 `AddInitializer`/`CreatePrepackedWeightsContainer` 等 API 才共享；当前后端没有这些调用。
- **PyTorch**：`pytorch_backend/README.md:525` 给出开关和 stateful 限制；`src/pt/model_state.cc:209` 与 `src/pt2/model_state.cc:353` 分别实现同设备 Module/loader 复用，默认值为 false。
- **OpenVINO**：`openvino_backend/src/openvino.cc:137` 将 CompiledModel 标为实例共享资源，`openvino.cc:480` 从共享 CompiledModel 创建每实例 InferRequest。OpenVINO 官方 [`CompiledModel::create_infer_request`](https://docs.openvino.ai/2025/api/c_cpp_api/classov_1_1_compiled_model.html) 文档说明新请求会分配自己的输入输出 tensor。
- **FIL**：`fil_backend/src/model.h:169` 的每实例 `RapidsModel::load()` 创建新的 TreeliteModel，`src/model.h:200` 创建 GPU nvForest/TreeSHAP；共享的 `RapidsSharedState` 在 `src/shared_state.h` 中只保存配置。
- **vLLM**：`vllm_backend/src/model.py:163` 是每实例初始化入口，`model.py:268` 创建独立 AsyncEngine；未见跨实例引擎或权重缓存。
- **TensorRT-LLM**：`TensorRT-LLM/tensorrt_llm/executor/base_worker.py:192` 每 worker 创建 executor，`_torch/pyexecutor/model_engine.py:276` 加载模型对象；权重布局还受 `Mapping` 和模型并行实现影响。

### 1.6 如何验证当前部署究竟是几份？

1. **先确认发布版本和后端源码。** 共享行为不是 Core 的统一承诺，不能拿另一个后端或另一个版本的结论代替。
2. **查看实例初始化日志。** 例如 PyTorch 会出现复用 TorchScript Module/Inductor loader 的日志；TensorRT 可观察是否复用 device engine。没有日志时以源码和配置为准。
3. **做 `count=1` 与 `count=2` 的同机对照。** 固定模型、GPU、batch、warmup 和输入，分别记录加载后及稳定负载后的 GPU used memory、进程 RSS 和后端 memory 指标。
4. **不要只凭 `nvidia-smi` 的差值断言权重份数。** 差值接近一份权重大小是“可能复制”的信号，差值较小是“可能共享”的信号；延迟分配、allocator 高水位、fragmentation 和其他进程都会造成误判。
5. **用相同并发做正确性和性能验证。** 共享只读对象仍需确认线程安全；同时记录吞吐、p95/p99、显存和 KV/activation 高水位。

一个实用的估算是分别计算，而不是简单用 `权重文件大小 × 实例数`：

```text
总内存 ≈ 实际未共享的权重
       + 每设备/每实例的 runtime context 与 workspace
       + 当前批次激活和输入输出 buffer
       + 持久 I/O 池、响应缓存
       + LLM 的 KV Cache
       + 同机其他模型的占用
```

所以，“我只加载一个模型，显存为什么翻倍？”可能是后端默认每实例加载；“我开了权重共享，为什么显存仍上涨？”则可能是 execution context、workspace、激活、I/O 池、CUDA Graph 或 KV Cache 增长。**共享权重主要减少静态模型内存，不会消除多实例的并发执行成本。**

## 2. 模型加载：请求到来之前发生了什么

1. Core 从模型仓库读取某个版本和 `config.pbtxt`，按 `backend` 找到后端共享库。
2. 后端执行 Model 初始化，解析模型签名、配置和优化参数。
3. Core 根据 `instance_group` 创建实例。比如 `count: 2, kind: KIND_GPU, gpus: [0]` 表示在 GPU 0 上创建两个实例；省略 `gpus` 时，`count` 会应用于所选设备集合。
4. 后端执行 Instance 初始化，创建 Session、CompiledModel/InferRequest、LibTorch/AOTI runner 或引擎 worker。
5. Core 为该模型建立调度器。配置 warmup 时，各实例先跑完 warmup 请求，成功后模型才 ready。

下面是一个用于说明的配置片段，不是所有模型都适用的推荐值：

```protobuf
max_batch_size: 8
instance_group [
  { count: 2, kind: KIND_GPU, gpus: [0] }
]
dynamic_batching {
  max_queue_delay_microseconds: 50
}
```

它表示最多按 batch 8 组批、GPU 0 上两个执行实例、在无法形成目标批次时最多额外等待 50 微秒。模型必须确实支持首维 batch，`max_batch_size` 也不是越大越好。

## 3. 一次请求从 Client 到 Response 的完整流程

![请求与响应全流程](assets/request-response-flow.svg)

### 阶段 A：客户端构造请求

1. 应用选择模型名、可选版本、输入名称、数据类型、形状和请求输出。
2. 客户端构造 `InferInput`/`InferRequestedOutput` 或等价 C++ 对象。
3. 选择传输方式：
   - HTTP 的 JSON 元数据加二进制张量扩展，或 gRPC protobuf；
   - 同机大数据可使用 system/CUDA shared memory，请求只携带区域名、offset 和 byte size。
4. 调用同步 `infer`、异步 `async_infer`，或 gRPC 双向流。同步调用只是客户端等待方式，**不会把 Server 中的其他请求全局串行化**。

### 阶段 B：网络与 Server 协议适配层

1. HTTP/gRPC endpoint 接收连接和消息，解析模型、版本、参数和张量描述。
2. 对普通传输，数据已进入消息或二进制 body；对共享内存，Server 根据注册信息取得 buffer 引用。
3. endpoint 校验协议字段并构造 Core 的 `InferenceRequest`，注册 response complete 和 request release 回调。
4. 调用 `TRITONSERVER_ServerInferAsync`。网络收发、协议解析和其他请求的计算可以重叠，不存在一把“所有请求共用的大锁”。

共享内存减少的是同机数据复制和序列化，不会消除调度、模型计算，也不能跨机器使用。相关请求完成前，客户端不能注销或覆写该区域。

### 阶段 C：Core 接收与准备请求

1. `PrepareForInference` 和模型逻辑检查输入名称、类型、形状、batch 维及模型可用状态。
2. Core 确定实际模型版本，关联统计和 trace，记录请求开始时间。
3. 请求转为 Core 所有的异步对象，提交给该模型的 scheduler。
4. 如果模型和 Server 都启用了 response cache，Core 可按完整请求 hash 查找结果；命中时跳过后端计算，未命中才正常执行。

请求校验失败会走错误响应，不会进入模型。response cache 只适合结果可复用的相同请求，并非默认开启，也不是“相似输入自动复用”。

### 阶段 D：模型调度器决定何时、以什么批次执行

- **默认调度**：实例空闲时取请求；无动态批处理时，同一实例通常逐请求/逐客户端批次执行。
- **Dynamic Batcher**：把兼容请求合并，总 batch 不超过 `max_batch_size`，再分发给可用实例。可通过等待时间、优先级、队列大小和 timeout 控制排队。
- **Sequence Batcher**：用于有状态序列，同一 correlation ID 的请求必须按顺序路由到同一实例；不同序列仍可并行或组批。
- **Ensemble Scheduler**：把顶层请求转成子模型请求和张量依赖，各子模型再由自己的调度器处理，不是后端内的一次函数调用。
- **Rate Limiter**：启用后可跨模型按资源和优先级限制哪些实例能执行；默认关闭时，实例可用即可调度，通常更利于纯性能。

排队不是异常，而是并发超过当前执行容量后的必然结果。失控的排队才会造成尾延迟和内存问题，应设置队列/超时和入口背压。

### 阶段 E：实例队列与真正的并发边界

调度器形成 payload 后，将其交给某个可用模型实例：

- **同一实例**：Core 不会同时调用多个 `TRITONBACKEND_ModelInstanceExecute`。当前批次完成后，实例才接下一批。
- **不同实例**：可以由不同后端线程并行执行，即使在同一 GPU 上也可以；底层是否真正重叠还取决于 stream、kernel 和资源竞争。
- **同一批次**：不是逐个请求调用模型，而是把多个请求的输入拼成批次，一次调用框架。
- **异步后端**：可以在内部继续异步工作，但必须自己管理容量、同步和响应；decoupled 不代表可以无限制提前返回并堆积任务。

因此，单实例无动态批处理时“执行阶段串行”是成立的，但“从客户端到响应全流程都串行”不成立：网络、排队、其他实例和其他模型的执行仍可重叠。

### 阶段 F：Backend 收集输入并调用框架

以常见原生后端为例：

1. `BackendInputCollector` 收集本批各请求的 input buffer，处理分散内存、host/device 位置、必要拷贝和 CUDA stream 同步。
2. 后端构造 ORT value、OpenVINO tensor、LibTorch IValue/AOTI 参数等，并绑定输入。
3. 调用一次框架执行，例如 `OrtRun`、`InferRequest`、`forward`。框架在 batch 内利用 GPU/CPU 并行。
4. 后端获得批次输出。模型权重通常只读，输入输出、临时激活和状态按本次执行独立管理。

### 阶段 G：输出拆分与响应返回

1. `BackendOutputResponder` 按每个原始请求需要的输出和形状拆分批次结果。
2. 通过 response allocator 取得 host、CUDA 或共享内存目标 buffer，完成必要拷贝。
3. 后端发送 response 并释放 request；Core 记录 input、inference、output 和总时长，完成统计与 trace。
4. response callback 回到 HTTP/gRPC 适配层，编码普通响应，或写入共享内存后只返回描述。
5. 客户端同步调用返回、异步 future/callback 完成，应用读取输出。网络返回和下一批计算可以重叠。

默认不保证不同请求按到达顺序完成；如果业务要求响应顺序，需使用相应调度选项或客户端排序，不能依赖自然时序。

### 阶段 H：decoupled / LLM 的特殊返回方式

普通模型是一请求一个最终响应。decoupled 模型可以多次或零次数据响应，并以 `TRITONSERVER_RESPONSE_COMPLETE_FINAL` 表示结束：

- 多次响应应使用 gRPC 双向流或进程内 C API；普通 HTTP infer 和标准 ModelInfer RPC 不适用。
- vLLM Backend 禁止 Triton 动态组批，请求直接进入 AsyncEngine，由 vLLM 做 continuous/inflight batching 和 paged attention。
- 流式返回降低首个结果等待时间，但不一定降低完整生成时延；LLM 应分别观察 TTFT、每 token 时间和端到端时延。

## 4. 多请求并发：三个典型场景

![动态批处理与多实例并发](assets/concurrency-model.svg)

### 场景 1：单实例、未开动态批处理

8 个请求到达后，一个请求/客户端批次占用实例，其余排队。执行是串行的，但通信与执行可重叠，客户端也能同时保持多个在途请求。

### 场景 2：单实例、`max_batch_size: 4`、动态批处理

请求 1～4 合并成一次 batch 执行，请求 5～8 等实例空闲后组成下一批。执行调用仍有先后，但每次计算 4 个请求，通常比 8 次小 kernel 调用更有吞吐。

### 场景 3：两个实例、动态批处理

两个批次可同时进入实例 0 和实例 1。实例内仍按批次串行，实例间并行。若 GPU 已被一个大 batch 打满，增加实例可能只增加权重、workspace 和资源竞争，吞吐不升且 p99 变差。

### 有状态序列和 LLM 不适用简单结论

- 有状态序列：同一序列内部有顺序约束，不同序列之间没有全局串行约束。
- LLM continuous batching：每个 decode iteration 都可加入新请求、移除完成请求，避免等待同批最长请求；瓶颈常转为 KV Cache 和调度容量，而不是传统静态 batch 大小。

## 5. 高吞吐与低延迟分别怎么做

先把客户端时延拆开：

```text
E2E = 请求网络/序列化 + frontend 处理 + 排队
    + 输入收集/拷贝 + 模型计算 + 输出处理/拷贝 + 响应网络
```

优化要先找占比最大的阶段。提高并发可以隐藏通信开销，但在系统饱和后继续加并发，主要增加的是排队时间，而不是吞吐。

### 5.1 提高吞吐

1. **开启动态批处理**：对无状态且支持 batch 的模型，通常是最重要手段。逐步增大 `max_batch_size`，观察吞吐、显存和 p95/p99。
2. **增加适量模型实例**：有利于重叠 H2D/D2H、计算和通信，尤其小模型或单实例无法利用设备时；每次只增加一档并实测。
3. **保持足够客户端在途请求**：使用异步调用和连接复用，避免“等上一个响应回来才发下一个”造成设备空窗。
4. **优化模型本身**：采用合适的 TensorRT/ONNX Runtime/OpenVINO 优化、FP16/BF16/INT8、图融合和 kernel，先验证精度。
5. **减少数据搬运**：同机大输入输出使用 system/CUDA shared memory，合理使用 pinned memory，避免不必要的 host 往返。
6. **复用确定结果**：重复且完全相同的请求可评估 response cache。
7. **LLM 使用引擎内连续批处理**：调 KV Cache、最大在途序列和并行策略，而不是在 vLLM 外层重复开 Triton dynamic batching。

### 5.2 降低延迟，尤其 p95/p99

1. **先控制排队**：减小或保持 `max_queue_delay_microseconds=0`，限制客户端并发、队列长度和等待超时；过载时快速拒绝比无限排队更可控。
2. **避免过大 batch 和过多实例**：大 batch 增加单批计算和等待，多实例可能争抢 GPU/CPU/内存带宽。低延迟目标下，最小配置往往更合适，但必须实测。
3. **消除冷启动**：使用 warmup、预构建/预热 engine cache，在 ready 前完成 JIT、CUDA Graph 或首次分配。
4. **降低拷贝和序列化成本**：同机共享内存、二进制张量、合理输出选择，避免返回不需要的大 tensor。
5. **控制 CPU 过度订阅**：统一计算 `实例数 × intra-op/inter-op 线程`，并结合 NUMA/host policy；HTTP 线程也不是越多越好。
6. **隔离不同 QoS 负载**：严格低延迟模型与大吞吐批任务可拆 Server/GPU/节点；共享部署可使用优先级和 Rate Limiter，但隔离通常更确定。
7. **保护 LLM 的首 token 路径**：限制 prompt 长度和在途请求、保留 KV Cache 余量并开启流式；只追求总 token/s 可能严重损害 TTFT。

### 5.3 同时追求两者：找饱和点之前的工作区

- 动态批处理的等待预算是用少量排队换更大 batch，应从 0 开始小幅增加，直到吞吐收益不足以抵消尾延迟。
- `preferred_batch_size` 只在某些 batch 确实显著更快时使用，否则会增加等待。
- 多实例和动态批处理可以组合，但并非一定叠加收益；GPU 已满时优先减少实例。
- 队列 timeout、max queue size 和入口限流是背压手段，不会创造计算容量。
- 可用 Little 定律做容量直觉：`平均在途请求数 ≈ 平均吞吐 × 平均端到端秒时延`。它用于分析稳定系统，不替代 p99 和压测。

## 6. 用指标定位，而不是凭感觉调参

| 现象 | 优先检查 | 常见动作 |
|---|---|---|
| `nv_inference_queue_duration_us` 增长，pending 增加 | 实例容量、batch、到达速率 | 增大有效 batch、适量加实例、限流或扩容 |
| `nv_inference_compute_infer_duration_us` 占主导 | 模型、kernel、batch 效率、设备 | 优化模型/精度，调整 batch，升级或扩展设备 |
| compute input/output 占比较高 | H2D/D2H、拼接、序列化、输出大小 | 共享内存、减少输出、检查内存位置和实例重叠 |
| `nv_inference_count / nv_inference_exec_count` 接近 1 | 实际 batch 太小 | 增加在途请求、合理等待、检查形状是否无法组批 |
| GPU 利用低且 queue 低 | 客户端供给不足、小 kernel、CPU/拷贝瓶颈 | 增加客户端并发、组批、优化输入和模型 |
| GPU 利用高且 queue 高 | 设备接近饱和 | 不再盲目加并发/实例，扩容或降低单请求成本 |
| 平均延迟可接受但 p99 很差 | 排队、长尾 batch、CPU 竞争、冷启动、后台模型 | 限并发/队列、减少等待、隔离、warmup |

这些延迟 counter 是累计值，应使用 PromQL `rate()` 观察增量；计算平均每请求耗时使用 `rate(延迟 counter) / rate(对应请求数 counter)`，平均 batch 使用同一时间窗内的 `inference count / execution count` 增量比。分位数应通过 histogram 计算，客户端也应独立测量端到端 p50/p95/p99。`nv_inference_pending_request_count` 不包含尚未进入 Core 的前端或网关队列。

## 7. 推荐的调优顺序

1. **确认语义**：模型是否无状态、是否支持首维 batch、输入形状是否兼容、结果是否可缓存。
2. **建立基线**：用真实输入和 Perf Analyzer 扫客户端 concurrency，记录吞吐、p95/p99、显存和各阶段指标。
3. **先调 batch**：从默认 dynamic batching 开始，逐步调整 `max_batch_size`，再从 0 微调 queue delay。
4. **再调实例**：从 1 个逐档增加；若吞吐不涨、queue 或显存上涨，就回退。
5. **再优化数据面**：仅在 input/output 或客户端序列化占比明显时引入共享内存等改造。
6. **再优化模型**：用 Model Navigator/框架工具选择格式和精度，用 Model Analyzer 搜索 Triton 配置。
7. **做过载与长稳测试**：验证队列上限、timeout、背压、内存高水位、模型卸载/重载及长时间 p99。

每次只改一个主要变量，并同时看吞吐、尾延迟和内存。只看 average latency 或 GPU utilization 很容易得到错误结论。

## 8. 最终结论

- **权重不保证只有一份，执行状态一定不只一份。** ModelState 可共享，实例资源按后端实现共享或复制；多 GPU、多版本和 LLM 多 rank 还要分别考虑。
- **请求不需要全局串行。** 同一实例通常按批次串行，不同实例并行，batch 内由框架并行计算，通信和其他阶段可重叠。
- **吞吐的核心是有效 batch、足够并行和低单请求成本；低延迟的核心是少排队、少拷贝、少竞争和无冷启动。**
- **更多实例、更大 batch、更多客户端并发都有拐点。** 在真实负载上用分阶段指标找到吞吐开始平台化的位置，并在该位置之前为 p99 留余量。

相关实现和工具说明见 [Core 架构](../arch/core.md)、[Backend ABI](../arch/backend.md)、[Model Analyzer](../arch/model-analyzer.md) 和各后端架构文档。
