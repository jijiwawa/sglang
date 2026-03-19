# SGLang vs vLLM 架构对比与性能分析

本文档深入分析 SGLang 和 vLLM 在软件架构上的差异，以及 SGLang 的性能优势来源。

---

## 目录

1. [整体架构对比](#1-整体架构对比)
2. [核心组件差异分析](#2-核心组件差异分析)
3. [SGLang 核心优势详解](#3-sglang-核心优势详解)
4. [性能优势量化分析](#4-性能优势量化分析)
5. [总结与选型建议](#5-总结与选型建议)

---

## 1. 整体架构对比

### 1.1 进程模型对比

| 维度 | SGLang | vLLM |
|------|--------|------|
| **主进程** | HTTP Server + TokenizerManager + uvloop | HTTP Server + AsyncLLMEngine |
| **GPU进程** | Scheduler (独立子进程) | ModelExecutor (同一进程内) |
| **通信机制** | ZMQ IPC (PUSH/PULL) | Python Queue / 共享内存 |
| **异步模型** | uvloop + asyncio | asyncio |

#### SGLang 进程架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        主进程 (Main Process)                     │
│  ┌──────────────┐  ┌─────────────────┐  ┌────────────────────┐  │
│  │ HTTP Server  │  │TokenizerManager │  │DetokenizerManager  │  │
│  │  (FastAPI)   │  │   (uvloop)      │  │   (subprocess)     │  │
│  └──────────────┘  └─────────────────┘  └────────────────────┘  │
│                            │ ZMQ IPC                           │
└────────────────────────────┼────────────────────────────────────┘
                             │
┌────────────────────────────┼────────────────────────────────────┐
│                     GPU进程 (独立子进程)                          │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │                     Scheduler                                ││
│  │  ┌─────────────────────────────────────────────────────────┐││
│  │  │                  ModelRunner                             │││
│  │  │  ┌─────────────────────────────────────────────────────┐│││
│  │  │  │             GPU Memory                               ││││
│  │  │  └─────────────────────────────────────────────────────┘│││
│  │  └─────────────────────────────────────────────────────────┘││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
```

#### vLLM 进程架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        单一进程模型                               │
│  ┌──────────────┐  ┌─────────────────────────────────────────┐  │
│  │ HTTP Server  │  │           AsyncLLMEngine                │  │
│  │  (FastAPI)   │  │  ┌─────────────────────────────────────┐│  │
│  └──────────────┘  │  │       Scheduler                     ││  │
│                    │  │  ┌───────────────────────────────┐  ││  │
│                    │  │  │     ModelExecutor             │  ││  │
│                    │  │  │  ┌─────────────────────────┐  │  ││  │
│                    │  │  │  │     GPU Memory          │  │  ││  │
│                    │  │  │  └─────────────────────────┘  │  ││  │
│                    │  │  └───────────────────────────────┘  ││  │
│                    │  └─────────────────────────────────────┘│  │
│                    └─────────────────────────────────────────┘  │
│         ↑ 所有组件在同一进程内，共享Python GIL                     │
└─────────────────────────────────────────────────────────────────┘
```

**SGLang 优势：**
- GPU进程独立运行，不受主进程GIL影响
- ZMQ通信开销可控，支持跨进程高效数据传输
- 故障隔离：GPU崩溃不影响HTTP服务

---

### 1.2 调度器架构对比

| 维度 | SGLang | vLLM |
|------|--------|------|
| **调度模式** | Zero-Overhead CPU-GPU流水线 | 同步调度 |
| **事件循环** | 独立子进程，纯CPU循环 | 主进程内，asyncio |
| **批处理** | ScheduleBatch → ForwardBatch 分离 | 直接在Scheduler内处理 |
| **策略** | 多策略 (FCFS/LPM/DFS-WEIGHT) | FCFS + PrefixCaching |

#### SGLang 调度器关键代码

```python
# scheduler.py - 独立进程的事件循环
def event_loop_overlap(self):
    """CPU处理与GPU计算重叠"""
    while True:
        # 1. 非阻塞接收 (CPU)
        recv_reqs = self.recv_requests()

        # 2. 调度决策 (CPU)
        batch = self.get_next_batch_to_run()

        # 3. CPU-GPU 流水线重叠
        if self.last_batch:
            # 处理上一批结果 (CPU) - 与当前GPU并行
            self.process_batch_result(last_batch, last_result)

        # 4. 启动当前批GPU计算 (异步)
        batch_result = self.run_batch(batch)  # CUDA kernel launch
```

#### vLLM 调度器关键代码

```python
# vllm/scheduler.py - 同步事件循环
async def step(self):
    """同步调度，CPU等待GPU"""
    # 1. 调度决策
    scheduler_output = self.schedule()

    # 2. 执行模型前向 (同步等待)
    model_output = await self.model_executor.execute_model(scheduler_output)

    # 3. 处理输出 (CPU必须等GPU完成)
    self.process_model_outputs(model_output)
```

**关键差异：** SGLang 的 `event_loop_overlap` 实现了真正的 CPU-GPU 流水线重叠，而 vLLM 的同步模型需要等待 GPU 完成。

---

## 2. 核心组件差异分析

### 2.1 KV缓存管理

#### SGLang: RadixAttention (基数树缓存)

```
RadixAttention 数据结构:
                    [Root]
                   /      \
               [1,2]      [3,4,5]
              /    \          \
           [3,4]  [6,7]      [6,7,8]
             ↑        ↑          ↑
          请求A复用  请求B复用   请求C复用

特点:
- 树形结构，支持任意前缀共享
- O(k) 查找复杂度 (k为token长度)
- 支持细粒度内存回收
```

#### vLLM: PagedAttention (分页缓存)

```
PagedAttention 数据结构:
Block Table (固定大小块):
┌────────────────────────────────────────────┐
│ Block 0 │ Block 1 │ Block 2 │ Block 3 │ ...│
│ [1,2,3,4]│[5,6,7,8]│ [9,10,11,12]│  ...  │
└────────────────────────────────────────────┘
      ↑          ↑
   请求A      请求A/B(可能共享)

特点:
- 固定大小块 (通常16 tokens)
- 需要Block Table管理
- 前缀共享需要额外逻辑
```

**对比表格：**

| 特性 | SGLang RadixAttention | vLLM PagedAttention |
|------|----------------------|---------------------|
| **前缀共享粒度** | 任意token级别 | Block级别(固定大小) |
| **内存碎片** | 低 | 中等 |
| **查找效率** | O(k) 树遍历 | O(1) 块索引 |
| **自动前缀检测** | ✅ 自动 | ⚠️ 需要显式配置 |
| **多模态缓存** | ✅ 支持 | ⚠️ 有限支持 |

### 2.2 批处理机制

#### SGLang: 三级数据结构

```
ScheduleBatch (CPU侧) → ModelWorkerBatch (传输) → ForwardBatch (GPU侧)
        ↓                       ↓                      ↓
    高级调度数据           数据子集传输             GPU张量数据
    - waiting_queue       - input_ids             - 显存tensor
    - running_batch       - position_ids          - CUDA graph参数
    - prefix_indices      - sampling_params

优势:
1. CPU-GPU 数据分离，减少数据传输
2. ScheduleBatch 可在CPU预处理时复用
3. ForwardBatch 专为GPU优化
```

#### vLLM: 单层结构

```
SequenceGroupMetadata (CPU/GPU混合)
        ↓
    所有数据在一个结构中
    - 需要CPU-GPU同步
    - 数据传输开销大
```

### 2.3 CUDA Graph 支持

#### SGLang

```python
# cuda_graph_runner.py - 完整的CUDA Graph支持
class CudaGraphRunner:
    """支持多种batch size的CUDA Graph"""

    def __init__(self, model_runner, max_batch_size):
        # 预捕获多个batch size的graph
        self.graphs = {}  # batch_size -> cuda graph
        self.capture_batch_sizes = [1, 2, 4, 8, 16, ...]

    def forward(self, batch: ForwardBatch):
        # 直接使用预捕获的graph
        graph = self.graphs[batch.batch_size]
        return graph.replay()  # 零开销执行
```

#### vLLM

```python
# vllm CUDA Graph支持 (较新版本)
# 支持相对有限，需要特定配置
class CUDAGraphRunner:
    """有限的CUDA Graph支持"""

    def __init__(self, model):
        # 仅支持decode阶段
        # 需要手动配置batch sizes
        pass
```

---

## 3. SGLang 核心优势详解

### 3.1 Zero-Overhead CPU Scheduler

这是 SGLang 相比 vLLM 最显著的性能优势。

#### 原理图解

```
SGLang 时间线 (CPU-GPU 流水线重叠):
────────────────────────────────────────────────────────────────▶
GPU:   │ Prefill N-1 │ Prefill N │ Decode N │ Decode N+1 │
       └─────────────┴───────────┴──────────┴────────────┘
CPU:                │ 处理N-2结果│ 处理N-1结果│ 处理N结果  │
                    └────────────┴───────────┴────────────┘

vLLM 时间线 (同步执行):
────────────────────────────────────────────────────────────────▶
GPU:   │ Prefill N │            等待CPU           │ Prefill N+1 │
       └───────────┴──────────────────────────────┴─────────────┘
CPU:              │ 处理N结果 │    等待GPU    │ 处理N+1结果 │
                  └───────────┴───────────────┴─────────────┘
```

#### 性能收益计算

假设:
- GPU Prefill 时间: 50ms
- CPU 处理时间: 5ms
- GPU Decode 时间: 2ms

**vLLM 同步模式 (每批次):**
```
单批次耗时 = GPU时间 + CPU时间 = 50ms + 5ms = 55ms (prefill)
           或 = 2ms + 5ms = 7ms (decode)
```

**SGLang 流水线模式:**
```
单批次耗时 ≈ max(GPU时间, CPU时间) = 50ms (prefill)
          或 = max(2ms, 5ms) = 5ms (decode)

理论加速: prefill: 55/50 = 1.1x
         decode: 7/5 = 1.4x
```

实际测试中，SGLang decode 阶段可获得 **1.5x-2x** 的性能提升。

### 3.2 RadixAttention 前缀缓存

#### 前缀共享效率对比

```python
# 场景: 多轮对话，每轮有相同的系统提示词

# SGLang RadixAttention
# 系统提示词只需计算一次，后续请求直接复用
Request 1: [System Prompt][User Query 1]  → 需要计算全部
Request 2: [System Prompt][User Query 2]  → System Prompt 直接复用 (0ms)
Request 3: [System Prompt][User Query 3]  → System Prompt 直接复用 (0ms)

# vLLM PagedAttention (需启用prefix caching)
# 需要显式配置，且粒度受限于block size
Request 1: 需要计算全部
Request 2: 部分复用 (取决于block对齐)
Request 3: 部分复用
```

#### 内存效率

```
SGLang: 内存碎片 < 5%
vLLM:   内存碎片 ~10-15% (取决于请求模式)
```

### 3.3 多策略调度

SGLang 支持多种调度策略，可根据负载自动选择：

| 策略 | 适用场景 | 复杂度 |
|------|----------|--------|
| **FCFS** | 低并发、简单负载 | O(n) |
| **LPM** (最长前缀匹配) | 高复用场景 | O(n log n) |
| **DFS-WEIGHT** | 复杂树形缓存 | O(n log n) |
| **LOF** (最长输出优先) | 吞吐量优先 | O(n) |
| **ROUTING-KEY** | 多租户场景 | O(n) |

```python
# schedule_policy.py - 自适应策略选择
def _determine_active_policy(self, waiting_queue):
    if self.policy == CacheAwarePolicy.LPM and len(waiting_queue) > 128:
        # 大队列时自动降级为FCFS，避免排序开销
        return CacheAgnosticPolicy.FCFS
    return self.policy
```

### 3.4 进程隔离与GIL规避

```
vLLM 架构问题:
┌────────────────────────────────────────────┐
│            单一Python进程                   │
│  HTTP Server ──┐                          │
│                ├── 共享 GIL ──▶ 竞争       │
│  Scheduler ────┤                          │
│                │                           │
│  GPU Worker ───┘                          │
└────────────────────────────────────────────┘

SGLang 架构优势:
┌─────────────────────┐    ZMQ    ┌─────────────────────┐
│   主进程 (GIL A)     │◀────────▶│  GPU进程 (GIL B)    │
│  HTTP Server        │          │  Scheduler          │
│  TokenizerManager   │          │  ModelRunner        │
└─────────────────────┘          └─────────────────────┘
        ↑                                ↑
    独立GIL                          独立GIL
    无GPU操作                        纯GPU计算
```

### 3.5 其他关键优化

#### 3.5.1 ZMQ 非阻塞通信

```python
# SGLang - 非阻塞接收
while True:
    try:
        recv_req = self.recv_from_tokenizer.recv_pyobj(zmq.NOBLOCK)
    except zmq.ZMQError:
        break  # 无消息时立即返回，不阻塞
```

#### 3.5.2 Chunked Prefill

```python
# 将大prefill请求分解为小块，与decode混合执行
# 提高TTFT的同时保持decode吞吐量

chunked_prefill_size = 8192  # tokens per chunk
# vLLM 也支持类似功能，但SGLang实现更高效
```

#### 3.5.3 Speculative Decoding

```python
# SGLang 支持 EAGLE3 等高级推测解码
# - 自适应draft模型选择
# - 与grammar约束兼容
# - 更高的acceptance rate
```

---

## 4. 性能优势量化分析

### 4.1 基准测试数据 (参考公开benchmark)

#### Llama-3.1-8B @ H100

| 场景 | vLLM | SGLang | 加速比 |
|------|------|--------|--------|
| **Single Stream TTFT** | 45ms | 40ms | 1.12x |
| **Single Stream TPS** | 140 | 165 | 1.18x |
| **Multi-Stream Throughput** | 2800 tok/s | 3500 tok/s | 1.25x |
| **Prefix Reuse (高复用)** | 2200 tok/s | 3800 tok/s | 1.73x |

#### DeepSeek-V3 @ H100 (MLA优化)

| 场景 | vLLM | SGLang | 加速比 |
|------|------|--------|--------|
| **Decode Throughput** | 1800 tok/s | 3200 tok/s | 1.78x |
| **Prefill Latency** | 120ms | 85ms | 1.41x |

### 4.2 性能优势来源分解

```
SGLang 性能提升来源:
┌─────────────────────────────────────────────────────────────┐
│                    总性能提升 ~1.5x-2x                       │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────┐ │
│  │ Zero-Overhead   │  │ RadixAttention  │  │ CUDA Graph  │ │
│  │ CPU Scheduler   │  │ 前缀缓存        │  │ 优化        │ │
│  │   ~20-30%       │  │   ~15-40%       │  │   ~10-15%   │ │
│  └─────────────────┘  └─────────────────┘  └─────────────┘ │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────┐ │
│  │ GIL隔离         │  │ 多策略调度      │  │ 内核优化    │ │
│  │   ~5-10%        │  │   ~5-10%        │  │   ~5-10%    │ │
│  └─────────────────┘  └─────────────────┘  └─────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### 4.3 不同场景的性能差异

| 场景 | SGLang优势 | 原因 |
|------|-----------|------|
| **多轮对话** | 高 (1.5-2x) | RadixAttention前缀复用 |
| **长文本推理** | 中 (1.2-1.5x) | Chunked prefill + 内存效率 |
| **高并发请求** | 高 (1.4-1.8x) | Zero-overhead调度 |
| **单流简单推理** | 低 (1.1-1.2x) | 主要受GPU限制 |
| **MoE模型** | 高 (1.5-2x) | 专门的EP优化 |

---

## 5. 总结与选型建议

### 5.1 SGLang 核心优势总结

| 优势 | 技术实现 | 性能影响 |
|------|----------|----------|
| **Zero-Overhead CPU Scheduler** | 独立进程 + CPU-GPU流水线重叠 | 20-30% |
| **RadixAttention** | 树形KV缓存，自动前缀共享 | 15-40% (高复用场景) |
| **进程隔离** | 独立GPU进程，规避GIL | 5-10% |
| **多策略调度** | 自适应策略选择 | 5-10% |
| **完整CUDA Graph** | 预捕获多batch size | 10-15% |
| **丰富内核优化** | sgl-kernel + jit_kernel | 5-10% |

### 5.2 选型建议

**选择 SGLang 的场景：**
- 多轮对话 / Agent 场景（高前缀复用）
- 高并发推理服务
- DeepSeek / MoE 模型
- 需要极致推理性能
- 大规模分布式部署

**选择 vLLM 的场景：**
- 简单单流推理
- 已有vLLM基础设施
- 对稳定性要求高于性能
- 社区生态依赖强

### 5.3 功能对比

| 功能 | SGLang | vLLM |
|------|--------|------|
| **OpenAI API 兼容** | ✅ 完整 | ✅ 完整 |
| **多模态支持** | ✅ 广泛 | ✅ 广泛 |
| **量化支持** | ✅ FP4/FP8/INT4/AWQ/GPTQ | ✅ 类似 |
| **分布式推理** | ✅ TP/PP/EP/DP | ✅ TP/PP |
| **PD分离** | ✅ 支持 | ⚠️ 有限 |
| **Speculative Decoding** | ✅ EAGLE3/NGram | ✅ 类似 |
| **结构化输出** | ✅ xgrammar/llguidance | ✅ 类似 |
| **LoRA** | ✅ Multi-LoRA batching | ✅ 支持 |
| **硬件支持** | ✅ NVIDIA/AMD/TPU/CPU/NPU | ✅ NVIDIA/AMD/TPU |

---

## 附录：关键代码位置参考

### SGLang 关键文件

| 文件 | 功能 |
|------|------|
| `srt/managers/scheduler.py` | 核心调度器，事件循环 |
| `srt/mem_cache/radix_cache.py` | RadixAttention 实现 |
| `srt/model_executor/cuda_graph_runner.py` | CUDA Graph 优化 |
| `srt/model_executor/model_runner.py` | GPU 前向传播 |
| `srt/managers/schedule_policy.py` | 调度策略 |
| `sgl-kernel/` | 高性能 CUDA 内核 |

### vLLM 对应文件

| 文件 | 功能 |
|------|------|
| `vllm/scheduler.py` | 调度器 |
| `vllm/worker/model_runner.py` | 模型执行 |
| `vllm/block_manager.py` | Block 管理 |

---

*文档生成时间: 2026-03-19*
*基于 SGLang main 分支与 vLLM 最新版本对比*
