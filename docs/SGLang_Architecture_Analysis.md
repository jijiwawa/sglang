# SGLang 软件架构分析

本文档提供 SGLang 的 4+1 视图架构分析，以及 Zero-Overhead CPU Scheduler 的详细实现分析。

---

## 目录

1. [4+1 视图架构分析](#1-41-视图架构分析)
   - [1.1 逻辑视图 (Logical View)](#11-逻辑视图-logical-view)
   - [1.2 开发视图 (Development View)](#12-开发视图-development-view)
   - [1.3 过程视图 (Process View)](#13-过程视图-process-view)
   - [1.4 物理视图 (Physical View)](#14-物理视图-physical-view)
   - [1.5 场景视图 (Scenarios)](#15-场景视图-scenarios)
2. [Zero-Overhead CPU Scheduler 分析](#2-zero-overhead-cpu-scheduler-分析)
   - [2.1 核心实现位置](#21-核心实现位置)
   - [2.2 关键代码路径分析](#22-关键代码路径分析)
   - [2.3 Zero-Overhead 三大关键技术](#23-zero-overhead-三大关键技术)
   - [2.4 CPU优化工程师关注点](#24-cpu优化工程师关注点)
3. [推荐 Skills](#3-推荐-skills)

---

## 1. 4+1 视图架构分析

### 1.1 逻辑视图 (Logical View)

核心抽象层次：

```
┌─────────────────────────────────────────────────────────────────┐
│                        用户请求层                                 │
│  GenerateReq / EmbeddingReq / ChatCompletionReq                  │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     API 入口层 (Entrypoints)                     │
│  OpenAI API / Anthropic API / Ollama API / gRPC                  │
│  [entrypoints/openai/, entrypoints/anthropic/]                   │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    请求管理层 (TokenizerManager)                  │
│  - 请求排队、Tokenization、状态追踪                                │
│  - 异步事件循环 (asyncio + uvloop)                                │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    调度层 (Scheduler)                             │
│  - 请求批处理 (ScheduleBatch)                                     │
│  - 调度策略 (FCFS/LPM/DFS-WEIGHT) [schedule_policy.py]           │
│  - KV缓存管理 (RadixCache)                                        │
│  - Zero-overlap CPU-GPU 流水线                                    │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   模型执行层 (ModelExecutor)                      │
│  - ModelRunner: 前向传播执行                                       │
│  - CudaGraphRunner: CUDA Graph 优化                               │
│  - ForwardBatch: 批次数据封装                                      │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    内核层 (Kernels)                               │
│  - sgl-kernel: AOT编译的CUDA/C++内核                               │
│  - jit_kernel: JIT Triton/CUTLASS DSL 内核                        │
│  - FlashAttention, MoE, Quantization                              │
└─────────────────────────────────────────────────────────────────┘
```

#### 关键组件职责

| 组件 | 类/文件 | 职责 |
|------|---------|------|
| Request | `Req` | 请求状态、token序列、输出追踪 |
| ScheduleBatch | `ScheduleBatch` | CPU侧批处理数据 |
| ForwardBatch | `ForwardBatch` | GPU侧张量数据 |
| RadixCache | `RadixCache` | 前缀共享的KV缓存 |
| Scheduler | `Scheduler` | 核心调度器（多Mixin组合） |

---

### 1.2 开发视图 (Development View)

项目代码组织结构：

```
sglang/
├── python/sglang/
│   ├── srt/                          # SGLang Runtime
│   │   ├── entrypoints/              # API 入口
│   │   │   ├── http_server.py        # FastAPI HTTP服务
│   │   │   ├── engine.py             # Python Engine API
│   │   │   ├── openai/               # OpenAI兼容API
│   │   │   └── anthropic/            # Anthropic兼容API
│   │   ├── managers/                 # 核心管理器
│   │   │   ├── scheduler.py          # ★ 调度器 (134KB)
│   │   │   ├── tokenizer_manager.py  # Tokenizer管理 (102KB)
│   │   │   ├── detokenizer_manager.py# Detokenizer管理
│   │   │   ├── schedule_batch.py     # 批次数据结构
│   │   │   └── schedule_policy.py    # 调度策略
│   │   ├── model_executor/           # 模型执行
│   │   │   ├── model_runner.py       # ★ 前向传播 (107KB)
│   │   │   ├── cuda_graph_runner.py  # CUDA Graph
│   │   │   └── forward_batch_info.py # 批次信息
│   │   ├── mem_cache/                # KV缓存
│   │   │   ├── radix_cache.py        # ★ RadixAttention
│   │   │   ├── memory_pool.py        # GPU内存池
│   │   │   └── allocator.py          # 内存分配器
│   │   ├── models/                   # 160+ 模型实现
│   │   ├── layers/                   # 神经网络层
│   │   └── distributed/              # 分布式通信
│   ├── jit_kernel/                   # JIT CUDA内核
│   └── lang/                         # 前端语言
├── sgl-kernel/                       # AOT CUDA/C++内核
│   ├── csrc/                         # CUDA源码
│   └── python/sgl_kernel/            # Python绑定
└── test/                             # 测试框架
    ├── registered/                   # CI注册测试
    └── srt/                          # SRT测试
```

#### 关键文件说明

| 路径 | 大小 | 核心功能 |
|------|------|----------|
| `srt/managers/scheduler.py` | 134KB | 核心调度器、事件循环、批处理 |
| `srt/managers/tokenizer_manager.py` | 102KB | 请求接收、状态管理、异步处理 |
| `srt/model_executor/model_runner.py` | 107KB | GPU前向传播、内核调度 |
| `srt/mem_cache/radix_cache.py` | 32KB | RadixAttention前缀缓存 |
| `srt/mem_cache/memory_pool.py` | 76KB | GPU KV缓存内存池 |

---

### 1.3 过程视图 (Process View)

#### 1.3.1 请求处理流程

```
┌──────────────┐     ┌────────────────┐     ┌───────────────┐
│  HTTP Server │────▶│TokenizerManager│────▶│  Scheduler    │
│  (FastAPI)   │     │  (uvloop)      │     │  (subprocess) │
│  主进程       │     │  主进程         │     │  GPU进程      │
└──────────────┘     └────────────────┘     └───────────────┘
       │                    │                      │
       │ 1. 接收请求         │ 2. Tokenize          │ 3. 批处理调度
       │                    │    异步排队           │    (ZMQ IPC)
       │                    │                      │
       │                    ▼                      ▼
       │            ┌────────────────┐     ┌───────────────┐
       │            │ ReqState       │     │ ScheduleBatch │
       │            │ (asyncio.Event)│     │ waiting_queue │
       │            └────────────────┘     │ running_batch │
       │                    │              └───────────────┘
       │                    │                      │
       │                    │                      ▼
       │                    │              ┌───────────────┐
       │                    │              │ ModelRunner   │
       │                    │              │ forward_batch │
       │                    │              └───────────────┘
       │                    │                      │
       │                    │              4. GPU Forward
       │                    │                      │
       │                    ▼                      ▼
       │            ┌────────────────┐     ┌───────────────┐
       │            │DetokenizerMgr  │◀────│ BatchOutput   │
       │            │  (subprocess)  │     │ token_ids     │
       │            └────────────────┘     └───────────────┘
       │                    │
       │ 5. 流式/批量响应    │ 6. Detokenize
       │                    │
       ▼                    ▼
┌──────────────────────────────────────────────────────────┐
│                    返回给客户端                            │
└──────────────────────────────────────────────────────────┘
```

#### 1.3.2 Zero-Overhead 调度器事件循环

```
event_loop_overlap() [scheduler.py:1143-1194]:
┌────────────────────────────────────────────────────────────┐
│ while True:                                                │
│   ┌──────────────────────────────────────────────────────┐ │
│   │ 1. recv_requests() - ZMQ非阻塞接收                   │ │
│   │    - 从TokenizerManager接收新请求                    │ │
│   │    - 从RPC通道接收控制命令                            │ │
│   └──────────────────────────────────────────────────────┘ │
│                         │                                   │
│                         ▼                                   │
│   ┌──────────────────────────────────────────────────────┐ │
│   │ 2. get_next_batch_to_run()                           │ │
│   │    - 策略排序 (LPM/FCFS/DFS-WEIGHT)                  │ │
│   │    - KV缓存匹配与分配                                 │ │
│   │    - 内存限制检查                                     │ │
│   └──────────────────────────────────────────────────────┘ │
│                         │                                   │
│   ┌─────────────────────┴─────────────────────────────────┐│
│   │           CPU-GPU 流水线重叠                          ││
│   │  ┌─────────────────┐    ┌──────────────────────────┐ ││
│   │  │ batch N (GPU)   │    │ batch N-1 (CPU处理)      │ ││
│   │  │ run_batch()     │▓▓▓▓│ process_batch_result()   │ ││
│   │  └─────────────────┘    └──────────────────────────┘ ││
│   │       异步GPU启动            同步CPU后处理            ││
│   └───────────────────────────────────────────────────────┘│
│                         │                                   │
│                         ▼                                   │
│   ┌──────────────────────────────────────────────────────┐ │
│   │ 3. 发送输出到 DetokenizerManager                     │ │
│   └──────────────────────────────────────────────────────┘ │
└────────────────────────────────────────────────────────────┘

关键：GPU计算 batch N 时，CPU 同时处理 batch N-1 的结果
```

---

### 1.4 物理视图 (Physical View)

#### 1.4.1 集群层部署

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              集群层                                      │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐    │
│  │   Node 0    │  │   Node 1    │  │   Node 2    │  │   Node N    │    │
│  │ (Prefill)   │  │ (Prefill)   │  │  (Decode)   │  │  (Decode)   │    │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘    │
│        │                │                │                │              │
│        └────────────────┴────────────────┴────────────────┘              │
│                         RDMA / NVLink / IB                               │
│                    (PD Disaggregation 通信)                               │
└─────────────────────────────────────────────────────────────────────────┘
```

#### 1.4.2 单节点内部架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              单GPU节点                                   │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │                         主进程 (Main Process)                       │ │
│  │  ┌──────────────┐  ┌─────────────────┐  ┌───────────────────────┐  │ │
│  │  │ HTTP Server  │  │ TokenizerManager│  │ DetokenizerManager    │  │ │
│  │  │  (FastAPI)   │  │   (uvloop)      │  │   (subprocess)        │  │ │
│  │  └──────────────┘  └─────────────────┘  └───────────────────────┘  │ │
│  │         │                  │                      ▲                │ │
│  │         └──────────────────┼──────────────────────┘                │ │
│  │                            │ ZMQ IPC                               │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                              │                                           │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │                    GPU进程 (每个TP rank一个)                         │ │
│  │  ┌──────────────────────────────────────────────────────────────┐  │ │
│  │  │                    Scheduler                                  │  │ │
│  │  │  ┌─────────────────────────────────────────────────────────┐ │  │ │
│  │  │  │                  ModelRunner                             │ │  │ │
│  │  │  │  ┌─────────────────────────────────────────────────────┐│ │  │ │
│  │  │  │  │          GPU Memory                                  ││ │  │ │
│  │  │  │  │  ┌─────────────┐  ┌──────────────────────────────┐  ││ │  │ │
│  │  │  │  │  │Model Weights│  │ KV Cache (RadixAttention)   │  ││ │  │ │
│  │  │  │  │  │   ~80%      │  │   ~20% (Paged, Prefix-sharing)│  ││ │  │ │
│  │  │  │  │  └─────────────┘  └──────────────────────────────┘  ││ │  │ │
│  │  │  │  └─────────────────────────────────────────────────────┘│ │  │ │
│  │  │  └─────────────────────────────────────────────────────────┘ │  │ │
│  │  └──────────────────────────────────────────────────────────────┘  │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                                                                         │
│  多GPU并行:                                                              │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐                    │
│  │  GPU 0   │ │  GPU 1   │ │  GPU 2   │ │  GPU 3   │  TP=4              │
│  │ TP rank 0│ │ TP rank 1│ │ TP rank 2│ │ TP rank 3│                    │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘                    │
│       └────────────┴────────────┴────────────┘                          │
│                    NCCL / NVLink                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

#### 1.4.3 进程间通信

| 通信方式 | 路径 | 用途 |
|----------|------|------|
| ZMQ PUSH/PULL | TokenizerManager → Scheduler | 请求分发 |
| ZMQ PUSH/PULL | Scheduler → DetokenizerManager | 输出token |
| ZMQ PUSH/PULL | DetokenizerManager → TokenizerManager | 响应返回 |
| NCCL | Scheduler各TP rank | 张量并行通信 |
| gloo/NCCL | DP Controller | 数据并行同步 |

---

### 1.5 场景视图 (Scenarios)

#### 场景1: 单请求推理

```
1. 客户端 POST /v1/chat/completions
2. HTTP Server → TokenizerManager (FastAPI)
3. TokenizerManager: Tokenize → ZMQ IPC
4. Scheduler:
   - match_prefix (RadixCache) → 命中/未命中
   - 创建 ScheduleBatch (prefill)
5. ModelRunner: forward_batch (GPU)
6. Scheduler: process_batch_result
7. DetokenizerManager: decode tokens
8. TokenizerManager: 组装响应
9. HTTP Server: SSE流式/批量返回
```

#### 场景2: 批量并发请求

```
1. 多个并发请求进入 TokenizerManager
2. Scheduler waiting_queue 积累请求
3. SchedulePolicy.calc_priority() 排序
   - LPM: 前缀最长的优先
   - FCFS: 先到先服务
4. get_next_batch_to_run():
   - KV缓存分配
   - 内存限制检查
   - chunked prefill
5. run_batch() + process_batch_result() 流水线重叠
```

#### 场景3: 分布式推理 (TP=4)

```
1. 主Scheduler (rank 0) 接收所有请求
2. broadcast_pyobj() 分发到所有TP ranks
3. 各 rank 独立 forward
4. all_reduce 同步中间结果
5. rank 0 发送输出到 DetokenizerManager
```

#### 场景4: PD Disaggregation (Prefill-Decode分离)

```
1. Prefill节点接收请求
2. 执行prefill，生成KV cache
3. 通过RDMA/NVLink传输KV cache到Decode节点
4. Decode节点接收KV cache，执行decode
5. 输出返回给客户端
```

---

## 2. Zero-Overhead CPU Scheduler 分析

### 2.1 核心实现位置

| 文件 | 行号 | 功能 |
|------|------|------|
| `scheduler.py` | 1143-1194 | `event_loop_overlap()` 主事件循环 |
| `scheduler.py` | 1115-1141 | `event_loop_normal()` 普通事件循环 |
| `scheduler.py` | 1225-1300 | `recv_requests()` ZMQ非阻塞接收 |
| `scheduler.py` | 2288+ | `run_batch()` GPU执行 |
| `schedule_policy.py` | 93-200 | `calc_priority()` 调度策略计算 |
| `schedule_batch.py` | 全文件 | 批次数据结构 |

### 2.2 关键代码路径分析

#### 2.2.1 主事件循环

```python
# scheduler.py:1143-1194
@DynamicGradMode()
def event_loop_overlap(self):
    """CPU处理与GPU计算重叠的调度器循环"""

    # 结果队列：存储上一批次结果，供当前批次GPU计算时处理
    self.result_queue: Deque[Tuple[ScheduleBatch, BatchResult]] = deque()

    def pop_and_process():
        # 处理上一批次结果
        tmp_batch, tmp_result = self.result_queue.popleft()
        self.process_batch_result(tmp_batch, tmp_result)

    while True:
        # ===== 阶段1: 非阻塞接收新请求 (纯CPU) =====
        recv_reqs = self.recv_requests()  # ZMQ NOBLOCK
        self.process_input_requests(recv_reqs)
        if self._engine_paused:
            continue

        # ===== 阶段2: 批次调度决策 (纯CPU) =====
        batch = self.get_next_batch_to_run()
        self.cur_batch = batch
        disable_overlap_for_batch = self.is_disable_overlap_for_batch(batch)

        # ===== 阶段3: CPU-GPU流水线重叠 =====
        # 如果当前批次不需要与上一批重叠，立即处理上一批结果
        if disable_overlap_for_batch:
            pop_and_process()

        # 启动当前批GPU计算 (异步，立即返回)
        if batch:
            batch_result = self.run_batch(batch)  # CUDA kernel launch
            self.result_queue.append((batch.copy(), batch_result))
        else:
            batch_result = None

        # 处理上一批结果 (与GPU计算并行)
        if self.last_batch:
            if not disable_overlap_for_batch:
                pop_and_process()
        elif batch is None:
            # 空闲时执行自检
            self.self_check_during_idle()

        # ===== 阶段4: 采样处理 =====
        if self.is_generation:
            self.launch_batch_sample_if_needed(batch_result)

        # 设置last_batch供下一轮使用
        self.last_batch = batch
```

#### 2.2.2 非阻塞请求接收

```python
# scheduler.py:1225-1300
def recv_requests(self):
    """ZMQ非阻塞接收请求"""
    if self.recv_skipper is not None:
        last_forward_mode = (
            self.last_batch.forward_mode if self.last_batch is not None else None
        )
        if not self.recv_skipper.handle(last_forward_mode):
            return []

    if self.pp_rank == 0:
        if self.attn_tp_rank == 0 and self.attn_cp_rank == 0:
            recv_reqs = []

            # 非阻塞接收新请求
            while True:
                try:
                    if self.recv_limit_reached(len(recv_reqs)):
                        break
                    recv_req = self.recv_from_tokenizer.recv_pyobj(zmq.NOBLOCK)
                    recv_req = unwrap_shm_features(recv_req)
                except zmq.ZMQError:
                    break  # 无消息时立即返回
                recv_reqs.append(recv_req)

            # 非阻塞接收RPC请求
            while True:
                try:
                    if self.recv_limit_reached(len(recv_reqs)):
                        break
                    recv_rpc = self.recv_from_rpc.recv_pyobj(zmq.NOBLOCK)
                except zmq.ZMQError:
                    break
                recv_reqs.append(recv_rpc)

            return recv_reqs
```

#### 2.2.3 调度策略计算

```python
# schedule_policy.py:114-156
def calc_priority(self, waiting_queue: List[Req], running_batch=None) -> bool:
    """计算请求优先级"""

    if self.policy == CacheAgnosticPolicy.FCFS:
        if self.enable_priority_scheduling:
            SchedulePolicy._sort_by_priority_and_fcfs(
                waiting_queue, self.priority_sign
            )
        return False

    policy = self._determine_active_policy(waiting_queue)

    prefix_computed = False
    if isinstance(policy, CacheAwarePolicy):
        prefix_computed = True
        temporary_deprioritized = self._compute_prefix_matches(
            waiting_queue, policy
        )
        if policy == CacheAwarePolicy.LPM:
            # 最长前缀匹配优先
            SchedulePolicy._sort_by_longest_prefix(
                waiting_queue, temporary_deprioritized
            )
        elif policy == CacheAwarePolicy.DFS_WEIGHT:
            # DFS权重排序
            SchedulePolicy._sort_by_dfs_weight(waiting_queue, self.tree_cache)
    else:
        if policy == CacheAgnosticPolicy.LOF:
            # 最长输出优先
            SchedulePolicy._sort_by_longest_output(
                waiting_queue,
                self.enable_priority_scheduling,
                self.priority_sign,
            )
        elif policy == CacheAgnosticPolicy.RANDOM:
            SchedulePolicy._sort_randomly(waiting_queue)
        elif policy == CacheAgnosticPolicy.ROUTING_KEY:
            if running_batch is not None:
                SchedulePolicy._sort_by_routing_key(waiting_queue, running_batch)

    return prefix_computed
```

### 2.3 Zero-Overhead 三大关键技术

#### 2.3.1 ZMQ 非阻塞接收

```python
# scheduler.py:1241-1249
while True:
    try:
        recv_req = self.recv_from_tokenizer.recv_pyobj(zmq.NOBLOCK)
    except zmq.ZMQError:
        break  # 无消息时立即返回，不阻塞
    recv_reqs.append(recv_req)
```

**优势：**
- 避免阻塞等待，保持CPU忙碌
- 批量收集请求，减少系统调用次数
- 配合 `max_recv_per_poll` 控制单次接收上限

#### 2.3.2 调度策略的自适应降级

```python
# schedule_policy.py:158-162
def _determine_active_policy(self, waiting_queue: List[Req]) -> Policy:
    if self.policy == CacheAwarePolicy.LPM and len(waiting_queue) > 128:
        # 队列过长时降级为FCFS，避免O(n log n)排序开销
        return CacheAgnosticPolicy.FCFS
    return self.policy
```

**优势：**
- 小队列时使用精确策略（LPM）
- 大队列时自动降级为简单策略（FCFS）
- 时间复杂度从 O(n²) 降至 O(n)

#### 2.3.3 CPU-GPU 流水线重叠

```
时间线:
────────────────────────────────────────────────────────────▶
       │ batch N-1 │ batch N   │ batch N+1 │
       │  GPU运行   │  GPU运行  │  GPU运行   │
       └────────────┴───────────┴───────────┘
            ▲              ▲
            │              │
       CPU处理        CPU处理
       N-2结果        N-1结果
```

**代码实现：**

```python
# 关键：GPU计算异步启动，立即返回
batch_result = self.run_batch(batch)  # CUDA kernel launch (异步)
self.result_queue.append((batch.copy(), batch_result))

# CPU处理上一批结果（与当前GPU计算并行）
if self.last_batch:
    tmp_batch, tmp_result = self.result_queue.popleft()
    self.process_batch_result(tmp_batch, tmp_result)  # CPU处理
```

### 2.4 CPU优化工程师关注点

#### 2.4.1 热点函数分析

| 函数 | 热点原因 | 优化方向 |
|------|----------|----------|
| `recv_requests()` | ZMQ poll开销 | 调整 `max_recv_per_poll` |
| `calc_priority()` | 排序算法 | 大队列时降级策略 |
| `process_batch_result()` | Python对象处理 | 减少对象创建/销毁 |
| `ScheduleBatch.copy()` | 深拷贝开销 | 浅拷贝或引用计数 |
| `match_prefix()` | RadixCache查找 | 内存局部性优化 |

#### 2.4.2 性能调优参数

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `SGLANG_SCHEDULER_MAX_RECV_PER_POLL` | -1 (无限制) | 单次poll最大接收请求数 |
| `SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP` | 0 | 禁用连续prefill重叠 |
| `IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD` | 32 | 批内前缀缓存检查阈值 |

#### 2.4.3 推荐优化方向

1. **ZMQ通信优化**
   - 使用 `ZMQ_SNDHWM` / `ZMQ_RCVHWM` 调整缓冲区大小
   - 考虑使用共享内存传输大数据

2. **Python对象池**
   - 对 `Req`、`ScheduleBatch` 等频繁创建的对象使用对象池
   - 减少 GC 压力

3. **内存布局优化**
   - `ScheduleBatch` 中的数组考虑使用 numpy array 替代 list
   - 提升 CPU 缓存命中率

4. **GIL 绕过**
   - 考虑将热点路径用 Cython/Numba 重写
   - 或使用多进程隔离 GIL 影响

---

## 3. 推荐 Skills

基于您的CPU优化工程师角色，推荐以下技能：

### 3.1 内置 Skills

| Skill | 用途 |
|-------|------|
| `/write-sglang-test` | 编写性能基准测试，测量调度器各阶段延迟 |
| `/add-jit-kernel` | 添加轻量级 JIT CUDA 内核 |
| `/add-sgl-kernel` | 添加重量级 AOT CUDA/C++ 内核 |

### 3.2 深度分析建议

如需更深入的性能分析，可以：

1. **添加 CPU Profiling 代码**
   ```python
   import cProfile
   import pstats

   profiler = cProfile.Profile()
   profiler.enable()
   # ... 目标代码 ...
   profiler.disable()
   stats = pstats.Stats(profiler)
   stats.sort_stats('cumulative')
   stats.print_stats(20)
   ```

2. **使用 perf 工具**
   ```bash
   perf record -g -p <scheduler_pid>
   perf report
   ```

3. **内存分析**
   ```python
   import tracemalloc
   tracemalloc.start()
   # ... 目标代码 ...
   snapshot = tracemalloc.take_snapshot()
   top_stats = snapshot.statistics('lineno')
   for stat in top_stats[:10]:
       print(stat)
   ```

---

## 附录：关键数据流

```
ScheduleBatch → ModelWorkerBatch → ForwardBatch

- ScheduleBatch (CPU): 高级调度数据，由 scheduler.py 管理
- ModelWorkerBatch (CPU→GPU): 模型前向传播相关数据子集
- ForwardBatch (GPU): 底层张量数据，由 model_runner.py 管理
```

---

*文档生成时间: 2026-03-19*
*基于 SGLang main 分支最新代码*
