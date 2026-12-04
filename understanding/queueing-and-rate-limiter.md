# 动态组批、实例等待与 RateLimiter：代码实现和预期行为

本文基于当前工作区 `core`（`f924488`）做静态代码审查，重点是 `dynamic_batch_scheduler.cc`、`scheduler_utils.cc`、`rate_limiter.cc`、`instance_queue.cc` 和 `backend_model_instance.cc`。文中“预期”指代码实现的调度语义，不代表特定模型的实测性能。

## 1. 先给结论

- 动态组批由**每模型 DynamicBatchScheduler** 完成，不是每个请求线程自己组批。
- “等待执行实例可用”有两套机制：默认配置允许**预取 payload**，不要求实例真正空闲；配置优先级、队列容量或超时策略后，会改为依据 **idle backend consumer credit** 组批。
- RateLimiter 关闭时仍经过 payload queue 和 backend thread，仍不会让同一实例并发进入多个 Execute；关闭的只是跨模型资源/优先级仲裁。
- RateLimiter 不是 RPS/token-bucket 限流器。它控制的是**哪些模型实例可占用抽象资源并执行下一批**。
- `max_queue_delay_microseconds` 是组批等待阈值，不是端到端超时；queue policy timeout 是排队拒绝/延迟阈值，也不是后端执行超时。
- 除动态调度器内的 pending batch 外，InstanceQueue 在出队时还能做一次**非阻塞二次合并**。

## 2. 对象和调用链

```text
InferenceRequest
   │  DynamicBatchScheduler::Enqueue
   ▼
PriorityQueue<PolicyQueue>        ← 请求级优先级、容量、timeout、取消
   │  BatcherThread / GetDynamicBatch
   ▼
Payload（若干请求的待执行批次）
   │  RateLimiter::EnqueuePayload
   ▼
ModelContext + ResourceManager    ← 实例选择、跨模型优先级、抽象资源
   │
   ▼
InstanceQueue                     ← generic 或 specific-instance queue
   │  BackendThread::DequeuePayload
   ▼
TritonModelInstance::Schedule
   │  取消终检、执行前准备
   ▼
TRITONBACKEND_ModelInstanceExecute
```

Payload 状态为：

```text
UNINITIALIZED → READY → REQUESTED → SCHEDULED → EXECUTING → RELEASED
```

`EXECUTING` 或 `RELEASED` 对动态调度器而言都是 stale，需要创建新 payload。Payload 同时记录批次请求、目标实例、相等输入约束、自定义组批状态和回调。

## 3. DynamicBatchScheduler：入队和唤醒

![动态组批与实例等待](assets/dynamic-batching-flow.svg)

### 3.1 `Enqueue` 做什么

`dynamic_batch_scheduler.cc:185`：

1. 如果 QueueStartNs 尚未设置，记录排队开始；随后记录 BatcherStartNs 作为本次组批时间。
2. 若 Server 和模型都启用 response cache，先查缓存；命中则直接响应并释放请求，不进入组批。
3. 将请求放入其 priority 对应的 PolicyQueue，并把 `max(1, request.BatchSize())` 加入 queued batch size。
4. 根据 payload slot、当前 payload 是否 stale/saturated、下一 preferred batch 阈值等决定是否唤醒 batcher 线程。
5. 默认调度器也复用这个类，只是 `dynamic_batching_enabled=false`，直接创建单请求 payload，不启动组批线程。

唤醒优化只减少无效扫描，不改变最终组批约束。有强制相等输入时，新请求会更积极地唤醒 batcher 检查兼容性。

### 3.2 `BatcherThread` 做什么

`dynamic_batch_scheduler.cc:302` 的主循环：

1. 当前 payload 已 saturated/stale 时创建新 payload。
2. 请求队列为空则等待；非空则先检查 payload slot。
3. 调用 `GetDynamicBatch()` 扫描并标记 pending batch。
4. 返回立即发送时，把 pending 请求真正 Dequeue 到当前 payload，标记 READY。
5. READY payload 经 `RateLimiter::EnqueuePayload` 进入后续调度。
6. 需要等待时在 condition variable 上睡眠；新请求、payload callback 或超时可以唤醒。

等待 payload slot 时会释放 scheduler 的 `mu_`，所以新请求仍能入队。当前实现每 500 ms 重新检查一次；发现仍无 slot 时主动清理已超时请求，而不是无限持有它们。

## 4. `GetDynamicBatch`：批次如何形成

核心代码在 `dynamic_batch_scheduler.cc:492`，`PriorityQueue` 游标和队列策略在 `scheduler_utils.cc`。

### 4.1 扫描顺序和兼容条件

- 请求优先级数值越小越先扫描，同优先级按 FIFO；DELAY 队列排在同优先级未超时请求之后。
- 批次大小按请求实际 batch size 累加，不能把“请求数”直接当成 batch size。
- 总大小不能超过 `max_batch_size`。
- 配置了强制相等输入时，候选请求必须满足相同输入 shape；shape tensor 还可要求内容一致。
- 有 optional input 时，会检查候选与首个请求的可选输入集合兼容性。
- 自定义 batching 的 `ModelBatchIncludeRequest` 可否决候选。
- 达到上限、遇到不兼容输入或自定义策略拒绝时，当前 pending batch 不再继续扩张；本轮不会跳过这个障碍去拼接更后面的任意请求。

这些约束保存在 payload 的 `RequiredEqualInputs` 中，后续二次合并还会再次检查。

### 4.2 立即发送的条件

满足以下任一条件，pending batch 可立即成为 READY：

- 找到符合 `preferred_batch_size` 的可发送批次，且组批 delay 尚未到期；
- 达到最大 batch、遇到不兼容输入或自定义组批边界；
- 当前批次无法继续增长；
- 最老 pending 请求达到 `max_queue_delay_microseconds`；
- 未配置 queue delay，即配置为 0。

未配置 preferred size 时，0 delay 的含义是“把当前可兼容的请求尽快组成最大可用批次”，不是逐请求执行。

### 4.3 需要等待时

如果不能立即发送，线程等待：

```text
min(最老请求的剩余组批 delay, 最近请求的排队 timeout)
```

新请求到来可提前唤醒。达到 preferred size 通常会立即发送；否则 delay 到期后按当前批次发送，即使它没有变大。

`preferred_batch_size` 只应在实测某些 batch 明显更高效时使用。它会改变扫描和提前发送位置，不是简单的性能提示。

## 5. 等待实例可用：预取与 idle consumer credit

### 5.1 `PayloadSlotAvailable` 不一定表示实例空闲

`rate_limiter.cc:208` 有两条路径。

**允许预取时：**

```text
每模型 generic payload queue 容量上限 = 2 × 模型实例数
指定实例的 specific payload queue 容量上限 = 2
```

只要队列尚未达到上限就返回 true，即使所有实例都在执行。因此默认行为允许提前准备后续批次，用少量排队掩盖执行和通信间隙。

**不允许预取时：**

- 非阻塞检查要求 `WaitingConsumerCount > 0`；
- 阻塞调用会等待 backend consumer 注册。

`PriorityQueue` 仅在以下条件同时满足时支持预取（`scheduler_utils.cc:354`）：

- 未配置请求 priority levels；
- 默认排队 timeout 为 0；
- 不允许请求覆盖 timeout；
- 未设置 max queue size。

一旦配置这些队列策略，就关闭预取，以便在请求真正被取出前持续应用容量、优先级和超时语义。`max_queue_delay_microseconds` 本身不会关闭预取。

### 5.2 idle credit 从哪里来

BackendThread 每次调用 `DequeuePayload` 时，先给 generic 和它监听的 specific queues 增加 waiting consumer count，再阻塞等待 payload（`rate_limiter.cc:298`）。这表示“有一个后端消费者准备接活”。

payload 入队时会减少相应 credit；出队和 payload 合并时再修正计数。它是调度记账，不是请求数，也不应暴露为业务并发指标。

### 5.3 generic 与 specific payload

- `instance == nullptr`：generic payload，可由该模型的可用实例执行。
- 指定实例：进入 specific queue，用于必须绑定实例的执行，例如部分序列调度路径。
- RateLimiter 分配时优先处理该可用实例的 specific request，再处理 generic request。
- BackendThread 出队时先检查其 specific queues，只有没有 specific payload 时才取 generic payload。

`DEVICE_BLOCKING` 且 `KIND_GPU` 时，同一设备的多个实例可共享 BackendThread；执行后实例被移回监听列表尾部，形成轮转。默认 BLOCKING 模式通常是一实例一后端线程。

## 6. RateLimiter 的完整状态转换

![RateLimiter 状态与资源仲裁](assets/rate-limiter-flow.svg)

### 6.1 关闭时

Server 的 `rate-limit=off` 映射为 `ignore_resources_and_priority=true`：

```text
EnqueuePayload → 直接 SchedulePayload → InstanceQueue → BackendThread
```

不经过 STAGED/ResourceManager，也不计算跨模型优先级。它仍经过队列，仍然遵守后端执行策略和实例边界。

### 6.2 开启时

`rate_limiter.h` 定义实例生命周期：

```text
AVAILABLE → STAGED → ALLOCATED → AVAILABLE
```

对应实现：

1. **请求实例**：`EnqueuePayload` 把 schedule callback 放入 ModelContext 的 generic 或 specific request queue。
2. **Stage**：有空闲实例时，`StageInstanceIfAvailable` 选择实例并保存回调，实例进入全局 staged priority queue。
3. **Allocate**：`AttemptAllocation` 检查队首实例的资源；成功才进入 ALLOCATED，并把 payload 放入对应 InstanceQueue。
4. **执行**：BackendThread 取出 payload，调用实例 Schedule 和后端 Execute。
5. **Release**：BackendThread 调用 PayloadRelease，触发实例 Release，执行次数加一、资源归还、实例重新 AVAILABLE；有待处理请求时立即重新 Stage。

资源释放发生在 Core 的 payload Execute/Release 路径，**不是等客户端收到网络响应**。如果后端内部异步执行，实际 GPU 工作是否结束还由后端 execution policy、stream 和自身同步逻辑控制；RateLimiter 不是 GPU 全局互斥锁。

## 7. 跨模型优先级：不是请求优先级

两套 priority 名称相似但作用完全不同：

| 配置 | 作用范围 | 代码语义 |
|---|---|---|
| `dynamic_batching.priority_levels`、请求 `priority` | 同一模型请求队列 | 数值小者先扫描；同级 FIFO |
| `instance_group.rate_limiter.priority` | 跨模型/实例执行仲裁 | 数值越大，获得执行机会越少 |

RateLimiter 使用：

```text
scaled_priority = 实例已完成执行次数 × max(配置 priority, 1)
```

staged/available priority queue 选择 scaled priority 最小的实例。每次 Release 使该实例的 `exec_count` 加一，因此其下一轮排序值提高，其他实例获得机会。

注意：

- 这是按**执行批次次数**的加权调度，不是按请求数、GPU 时间或 token 数。
- 大 batch 与小 batch 都只增加一次执行计数。
- `priority: 2` 大致相当于比 `priority: 1` 获得一半调度机会，但不是严格时间片比例。
- 初始计数相同或 scaled 值相同，不能假定稳定的请求到达顺序。
- 动态组批的请求 priority 没有 aging，持续到达的高优先级请求可能让低优先级请求等待直至 timeout；RateLimiter 的实例执行计数则会改变后续 scaled priority。
- 它与动态组批的请求 priority 不共享队列，也不会互相传递。

## 8. ResourceManager：抽象资源而非自动显存测量

### 8.1 资源配置和默认上限

每个实例可在 `rate_limiter.resources` 声明 `name/count/global`：

- `global: true`：全 Server 共享资源；
- 默认 false：按实例 DeviceId 统计的设备资源；
- 同一资源名不能同时作为 global 和 device-specific 资源。

若未通过 `--rate-limit-resource` 显式设置，上限取所有已注册实例中该资源的**最大单项需求**，不是需求总和。这样默认至少能让任一实例运行，同时限制同类实例无约束并行。

例如两个实例各需要 `R1=4`，默认上限为 4，只能同时运行一个；若 A 需要 4、B 需要 2，上限仍为 4，则 A 独占时 B 等待，B 可以两个并行。实际结果还受 staged priority 影响。

### 8.2 分配算法

`ResourceManager::AllocateResources`（`rate_limiter.cc:1084`）使用两阶段：

1. 检查该实例的每项资源在当前 device/global scope 是否都足够；
2. 全部满足后一次性增加 allocated count，否则不分配任何一项。

实例释放时按原计数归还。显式上限若低到使某个已注册实例永远无法运行，注册/加载会报错，而不是让该实例永久饥饿。

### 8.3 队首阻塞

`AttemptAllocation` 每次只检查 staged 队首：如果其资源不足，不会跳过它去选择低优先级实例。这保证高优先级语义，但可能产生 head-of-line blocking，即使低优先级实例本来能利用剩余资源。

未声明 resources 时，实例的资源需求为 0，不会被资源检查阻塞；此时开启 RateLimiter 仍可单独用于跨模型优先级调度。

资源名称和数量是用户定义的抽象调度额度，**不会自动反映权重、KV Cache 或真实显存**。要防 OOM，仍需按真实内存配置资源和实例数。

## 9. 请求队列策略的精确语义

### 9.1 `max_queue_size`

- 按 priority 对应的 PolicyQueue 独立计算，包含正常队列和 delayed queue，不是所有优先级共享一个总容量。
- 入队即超限返回 `UNAVAILABLE: Exceeds maximum queue size`，请求不会继续等待。
- 设置此项会关闭 payload 预取。

### 9.2 排队 timeout

- 默认期限来自该 priority 的 `default_timeout_microseconds`。
- 请求可通过 HTTP/gRPC 的 `timeout` 参数提供微秒值，但只有 `allow_timeout_override=true` 时才考虑覆盖。
- 覆盖只能把**非零默认期限缩短**：请求值必须非零且小于默认值；不能延长，默认值为 0 时当前代码也不会采用请求覆盖值。
- deadline 从进入 PolicyQueue 时计算，不包含此前在网关、网络或 frontend 的时间。
- 调度器在最近 timeout 附近唤醒；无 payload slot 时还会按 500 ms 周期清理。它不是硬实时精度承诺。
- 请求进入后端后，这个 queue timeout 不再限制模型执行时间。

### 9.3 `REJECT`、`DELAY` 和取消

| 策略 | 到期后的实现 | 预期结果 |
|---|---|---|
| `REJECT` | 移入 rejected queue | 返回 `UNAVAILABLE: Request timeout expired`，指标失败原因归为 REJECTED |
| `DELAY` | 移入 delayed queue | 不拒绝；在同优先级正常请求之后继续参与组批，不再保留原 timeout |
| 客户端取消 | 移入 cancelled queue | 返回 CANCELLED；动态组批等可压缩路径进入后端前还有取消终检，direct sequence 为保持 slot 位置不做该压缩 |

DELAY 会改变先到先服务结果，因此与 `preserve_ordering` 不兼容。配置校验还禁止 preserve ordering 与多个请求 priority level 同时使用。

### 9.4 `preserve_ordering`

`DelegateResponse` 在 scheduler 接收请求时就按到达顺序创建 completion slot。后完成的响应即使已就绪，也要等前面的 slot 完成后才由 `FinalizeResponses` 发出；缓存命中也进入同一排序路径。

它保证的是响应发送顺序，不会提升计算并行度，并可能带来：

- 前序慢请求造成的响应 head-of-line blocking；
- 已完成响应和 output buffer 的额外驻留；
- 与优先级/DELAY 的组合限制。

## 10. InstanceQueue 的二次合并不是再次等待

`instance_queue.cc:57` 在 BackendThread 出队一个 payload 后，可继续从队首合并其他 payload，条件包括：

- 模型 `max_batch_size > 1`，且配置了非零 `max_queue_delay_microseconds`；
- 当前 payload 和候选 payload 都未 saturated；
- 候选在队列中的年龄已超过组批 delay；
- 合并后的总 batch 不超限；
- 目标实例和相等输入约束兼容。

它只合并“已经准备好且已经等够时间”的队首 payload，**不会为了等待更多请求而阻塞 BackendThread**。这是动态调度器形成 READY payload 之后的补充优化，与前面的 pending batch 扫描不是同一阶段。

## 11. 几个典型场景

| 场景 | 实际等待点 | 预期行为 |
|---|---|---|
| 低流量、单实例、delay=100 μs | pending batch | 新请求可提前凑批；无新请求时到期发送当前批次 |
| 实例忙、默认队列策略 | 可预取的 payload queue | 不要求实例空闲，可提前准备至约 2×实例数的 generic payload 上限 |
| 配置 max queue size 或请求 timeout | idle consumer credit | 关闭预取；没有 backend consumer 时不提前取请求，并持续应用队列策略 |
| RateLimiter off | InstanceQueue | 实例空闲后取下一批，不做跨模型资源仲裁 |
| RateLimiter on、资源不足 | STAGED 队首 | payload 留在调度请求路径；资源释放后重试，队首不足时不绕过 |
| 同一序列必须绑定实例 | specific request/queue | 优先匹配指定实例，不能任意换实例 |
| preserve ordering | response completion queue | 后序响应等待前序请求完成，可能增加输出驻留和尾延迟 |

## 12. 调优和观测建议

1. **先区分排队阶段**：pending batch 等组批、无 idle credit 等消费者、RateLimiter 等资源、InstanceQueue 等后端，不是同一个队列。
2. **看吞吐同时看实际 batch**：用同一时间窗的 `nv_inference_count / nv_inference_exec_count` 增量比判断是否真正组成大批次。
3. **定位排队和计算**：使用 `nv_inference_queue_duration_us`、`nv_inference_pending_request_count` 及 compute input/infer/output 指标；queue delay 增长不能简单归因于 GPU 计算。
4. **过载时设置背压**：max queue size、REJECT timeout、客户端并发和网关限流共同使用；RateLimiter 不负责限制请求到达速率。
5. **低延迟谨慎预取和等待**：减少 queue delay、限制在途请求；preserve ordering 和大量预取可能增加尾延迟。
6. **跨模型资源要有实测依据**：用抽象资源限制已知会 OOM 或严重争用的组合，不要期待它自动学习显存。
7. **优先级先验证公平性**：RateLimiter 按执行批次计数，动态批大小不同会使实际请求容量比例偏离直觉。
8. **用真实负载验证**：调度语义可通过源码确定，但最佳 batch、delay、实例数和资源额度必须用 Perf Analyzer/Model Analyzer 实测。

相关端到端请求说明见 [请求全流程、模型实例与并发调优](request-lifecycle-and-concurrency.md)。

## 13. 代码索引

- `core/src/dynamic_batch_scheduler.cc:185`：入队、缓存、唤醒。
- `core/src/dynamic_batch_scheduler.cc:302`：batcher 主循环。
- `core/src/dynamic_batch_scheduler.cc:454`：等待 payload slot 和超时清理。
- `core/src/dynamic_batch_scheduler.cc:492`：pending batch 扫描、delay、preferred size。
- `core/src/dynamic_batch_scheduler.cc:676`：缓存与响应顺序 delegation。
- `core/src/scheduler_utils.cc:170`：容量与 timeout 入队。
- `core/src/scheduler_utils.cc:215`：REJECT/DELAY/取消。
- `core/src/scheduler_utils.cc:354`：预取支持条件。
- `core/src/rate_limiter.cc:208`：slot/prefetch/idle credit。
- `core/src/rate_limiter.cc:242`：payload 入队和直接/延迟调度。
- `core/src/rate_limiter.cc:298`：BackendThread 出队与 consumer 计数。
- `core/src/rate_limiter.cc:577`：staged 队首资源分配。
- `core/src/rate_limiter.cc:625`：可用实例和 specific/generic 请求匹配。
- `core/src/rate_limiter.cc:838`：scaled priority。
- `core/src/rate_limiter.cc:942`：默认资源上限。
- `core/src/rate_limiter.cc:1084`：两阶段资源分配。
- `core/src/instance_queue.cc:57`：出队时二次合并。
- `core/src/backend_model_instance.cc:608`：取消终检和后端执行。
- `core/src/backend_model_instance.cc:843`：BackendThread 主循环。
