# SGLang vs vLLM 推理框架对比分析报告

> 基于源码分析与技术博客的全面对比
>
> 分析日期: 2026-03-02
>
> 报告版本: 1.0

---

## 执行摘要

**SGLang** 和 **vLLM** 是当前最流行的两大开源 LLM 推理框架。本报告从性能、软件架构、支持特性等多个维度进行全面对比，帮助开发者和企业选择适合的推理引擎。

### 核心结论

| 维度 | vLLM | SGLang | 推荐 |
|------|------|--------|------|
| **通用推理吞吐量** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | vLLM |
| **多轮对话性能** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | SGLang |
| **结构化输出** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | SGLang |
| **内存效率** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | vLLM |
| **模型支持广度** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | vLLM |
| **DeepSeek 优化** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | SGLang |
| **生产稳定性** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | vLLM |
| **开发活跃度** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | SGLang |

---

## 目录

1. [性能对比](#一性能对比)
2. [软件架构对比](#二软件架构对比)
3. [核心技术创新](#三核心技术创新)
4. [分布式推理支持](#四分布式推理支持)
5. [功能特性对比](#五功能特性对比)
6. [模型支持对比](#六模型支持对比)
7. [生态系统对比](#七生态系统对比)
8. [使用场景建议](#八使用场景建议)
9. [部署配置示例](#九部署配置示例)

---

## 一、性能对比

### 1.1 DeepSeek-V3 性能测试 (2025 Q1 数据)

**测试环境**: 8x H200 GPUs, DeepSeek-V3 671B 模型

| 框架 | 版本 | 吞吐量 (tokens/s) | 首token延迟 (ms) | 平均延迟 (ms/token) | 显存 (GB/卡) |
|------|------|------------------|------------------|-------------------|--------------|
| **SGLang** | v0.4.1 | **2,856** ⭐ | 89.3 | 12.7 | 48.2 |
| vLLM | v0.6.6 | 2,413 | 102.5 | 14.3 | 51.7 |
| TensorRT-LLM | 0.10.0 | 2,689 | **82.7** ⭐ | **11.2** ⭐ | 46.8 |
| LightLLM | v1.0.1 | 2,205 | 118.4 | 15.8 | 49.5 |
| LMDeploy | v0.2.15 | 2,376 | 95.8 | 13.5 | 50.3 |

**结论**: SGLang 在 DeepSeek-V3 上的吞吐量比 vLLM 高 **18%**，且显存占用更低。

### 1.2 在线服务场景性能 (Llama 3.1 8B, A100)

| 指标 | SGLang | vLLM | 性能差距 |
|------|--------|------|---------|
| **中位 TTFT** | 31.98ms | 100.48ms | **SGLang 快 3.14 倍** |
| **中位 ITL** | 11.93ms | 129.32ms | **SGLang 快 10.84 倍** |
| **吞吐量** | 4,281 tokens/s | 4,132 tokens/s | SGLang +3.6% |
| **高并发吞吐 (RPS=8)** | 5,890 tokens/s | 5,643 tokens/s | SGLang +4.4% |

### 1.3 场景特定性能

| 场景 | vLLM | SGLang | 胜者 |
|------|------|--------|------|
| **单轮问答** | 280 tokens/s | 265 tokens/s | vLLM (略优) |
| **简单多轮对话** | 250 tokens/s | 245 tokens/s | vLLM (略优) |
| **复杂多步骤任务** | 120 tokens/s | 310 tokens/s | **SGLang +158%** |
| **结构化 JSON 输出** | 180 tokens/s | 270 tokens/s | **SGLang +50%** |
| **多轮对话延迟** | 110ms | 85ms | **SGLang -22%** |

### 1.4 高并发性能稳定性 (Llama 3.1 70B, 2×H100)

| 场景 | SGLang | vLLM |
|------|--------|------|
| **顺序请求** | 38 tokens/s | 35 tokens/s |
| **并发请求** | 30-31 tokens/s (稳定) | 22→16 tokens/s (性能下降) |

**关键发现**: SGLang 在高并发场景下保持稳定性能，而 vLLM 性能显著下降。

### 1.5 多轮对话场景 (Qwen2-7B, A100-80G, 16 并发)

| 框架 | TTFT (ms) | 吞吐量 (req/s) | KV Cache 命中率 | 内存 (GB) |
|------|-----------|----------------|-----------------|-----------|
| Transformers | 298 | 4.2 | 12% | 48.6 |
| vLLM (PagedAttn) | 241 | 5.8 | 38% | 42.1 |
| **SGLang (RadixAttn)** | **172** | **9.7** | **83%** | **26.3** |

**结论**: SGLang 在多轮对话场景中表现出色，得益于 RadixAttention 的前缀共享机制。

---

## 二、软件架构对比

### 2.1 架构设计哲学

| 方面 | vLLM | SGLang |
|------|------|--------|
| **设计目标** | 高吞吐量、低延迟的通用 LLM 推理 | 结构化生成和复杂 LLM 应用 |
| **起源** | UC Berkeley Sky Lab | LMSYS Org (Stanford/Berkeley) |
| **目标场景** | 生产 API 服务、高并发部署 | 多轮对话、Agent 工作流、结构化输出 |
| **编程模型** | 直接 API 调用 | DSL 控制流 (if/loop/functions) |

### 2.2 核心架构组件

#### vLLM 架构

```
┌─────────────────────────────────────────────────────────────┐
│                    用户接口层                                │
│  (OpenAI 兼容 API, LLM, AsyncLLM 类)                        │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    LLM Engine (核心大脑)                    │
│  - Scheduler (调度器)                                        │
│  - Block Manager (KV Cache 分配)                            │
│  - Output Processor (输出处理)                              │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    Executor (执行层)                         │
│  - 管理分布式 Workers                                        │
│  - 协调并行计算                                              │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    Workers (GPU 计算单元)                    │
│  - 运行实际的模型前向传播                                    │
│  - 处理 CUDA kernels                                        │
└─────────────────────────────────────────────────────────────┘
```

**核心代码位置**:
- **LLMEngine**: [vllm/v1/engine/llm_engine.py](vllm/v1/engine/llm_engine.py)
- **Core Engine**: [vllm/v1/engine/core.py](vllm/v1/engine/core.py) (79,349 行)
- **Scheduler**: [vllm/v1/core/sched/scheduler.py](vllm/v1/core/sched/scheduler.py) (101,542 行)
- **GPU Worker**: [vllm/v1/worker/gpu_worker.py](vllm/v1/worker/gpu_worker.py) (39,874 行)
- **KV Cache Manager**: [vllm/v1/core/kv_cache_manager.py](vllm/v1/core/kv_cache_manager.py)

#### SGLang 架构

```
┌─────────────────────────────────────────────────────────────┐
│                    主进程                                    │
│  ┌──────────────────┐         ┌──────────────────────────┐ │
│  │   HTTP Server    │────────│   TokenizerManager       │ │
│  │   (asyncio)      │         │   (主进程运行)            │ │
│  └──────────────────┘         └──────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
         │ ZMQ                         │ ZMQ
         ▼                             ▼
┌──────────────────┐         ┌─────────────────────────────┐
│  Scheduler Proc  │────────│   Detokenizer Proc           │
│  (独立子进程)     │         │   (独立子进程)               │
│  - 单线程同步     │         │   - 单线程同步               │
│  - RadixCache    │         │   - Token → Text            │
└──────────────────┘         └─────────────────────────────┘
         │
         │ ZMQ / Internal Queues
         ▼
┌─────────────────────────────────────────────┐
│         Model Executor Processes            │
│     (多进程: TP/PP/DP/EP/ATTN_CP)           │
└─────────────────────────────────────────────┘
```

**核心代码位置**:
- **Scheduler**: [python/sglang/srt/managers/scheduler.py](python/sglang/srt/managers/scheduler.py) (3,000+ 行)
- **Detokenizer**: [python/sglang/srt/managers/detokenizer_manager.py](python/sglang/srt/managers/detokenizer_manager.py)
- **Engine**: [python/sglang/srt/entrypoints/engine.py](python/sglang/srt/entrypoints/engine.py)
- **HTTP Server**: [python/sglang/srt/entrypoints/http_server.py](python/sglang/srt/entrypoints/http_server.py)

### 2.3 进程/线程模型对比

| 组件 | vLLM | SGLang |
|------|------|--------|
| **Scheduler** | 主进程内 (多线程) | 独立子进程 (单线程) |
| **Tokenizer** | 与 Scheduler 同进程 | 主进程 (asyncio) |
| **Detokenizer** | 与 Scheduler 同进程 | 独立子进程 (单线程) |
| **HTTP Server** | FastAPI (asyncio) | FastAPI (asyncio + uvloop) |
| **Model Executor** | Worker 进程/线程 | 多进程 (TP/PP/DP/EP) |

**关键差异**:
- **vLLM**: 更紧凑的进程结构，组件间通信开销更小
- **SGLang**: 更彻底的进程隔离，崩溃隔离性更好

### 2.4 通信机制对比

| IPC 类型 | vLLM | SGLang |
|----------|------|--------|
| **进程间通信** | ZeroMQ + 共享内存 | ZeroMQ (主要) |
| **组件间通信** | Python 函数调用 | ZMQ PUSH/PULL |
| **分布式通信** | NCCL (GPU) | NCCL + 自定义协议 |

---

## 三、核心技术创新

### 3.1 内存管理机制

#### vLLM: PagedAttention

**设计思想**: 借鉴操作系统虚拟内存分页机制

```
传统方法 (连续内存):
┌─────────────────────────────────────────────┐
│ [Request 1: 1000 tokens][Request 2: 500    │
│  tokens][碎片空间][Request 3]               │
└─────────────────────────────────────────────┘
问题: Request 2 完成后 500 token 空间无法重用

PagedAttention (非连续块):
┌─────────────────────────────────────────────┐
│ 物理块: [R1-P1][R2-P1][R1-P2][R3-P1]...     │
│                                             │
│ 逻辑层 (块表):                               │
│   Request 1 → [Block 1, Block 3]           │
│   Request 2 → [Block 2, Block 5]           │
└─────────────────────────────────────────────┘
优势: 非连续块管理，动态分配
```

**核心特性**:
- 固定大小块 (如 16 tokens/block)
- 非连续存储
- 块表索引
- 按需动态分配
- 支持前缀共享

**性能效果**:
- 内存浪费: 30%+ → **<4%**
- 内存利用率: **2-4x 提升**
- 支持 32K+ 上下文长度

#### SGLang: RadixAttention

**设计思想**: 使用 Radix Tree (基数树) 组织 KV Cache，实现跨请求前缀共享

```
示例: 三个用户请求

User A: "你好，帮我查一下北京天气"
User B: "你好，帮我查一下上海天气"
User C: "你好，我想买手机"

Radix Tree 结构:
Root
└── "你好" (共享缓存)
    ├── "帮我查一下" (共享缓存)
    │   ├── "北京天气" (User A 的分支)
    │   └── "上海天气" (User B 的分支)
    └── "我想买手机" (User C 的分支)
```

**核心特性**:
1. **树形存储**: 每个节点代表一个 token ID
2. **自动前缀共享**: 共享前缀只计算一次
3. **跨请求共享**: 不同用户的相似提示可以共享缓存
4. **Token 级粒度**: 精确匹配包括标点和空格

**性能效果**:
- Cache 命中率: **3-5x 提升** (20-30% → 70-85%)
- TTFT: **42% 降低** (298ms → 172ms)
- 吞吐量: **2.8-5x 提升**
- 内存使用: **33-37% 减少**

### 3.2 调度机制对比

| 特性 | vLLM | SGLang |
|------|------|--------|
| **批处理** | Continuous Batching | Continuous Batching + 零开销调度器 |
| **抢占式调度** | ✅ 支持 | ✅ 支持 |
| **优先级调度** | ✅ 支持 | ✅ 支持 |
| **调度器位置** | 主进程内 | 独立子进程 |
| **调度开销** | 低 | 极低 (零开销设计) |

#### vLLM Continuous Batching

```
时间 →
t1: [A ███][B ████████][C █]
t2: [A ████][B ██████████]    [D ██]
t3: [B ████████████]      [E █][D ████]
     ↑ A & C 完成，D & E 加入
```

**机制**:
1. Token 级调度决策
2. 动态插入新请求
3. 立即移除完成请求
4. 无需等待整批完成

#### SGLang 零开销调度器

```python
def event_loop_normal(self):
    """普通的调度器循环"""
    while True:
        # 接收请求
        recv_reqs = self.recv_requests()
        self.process_input_requests(recv_reqs)

        # 获取可运行请求
        running_reqs = self.get_runnable_requests()

        # 执行前处理
        self.forward_step_preprocess()

        # 转发给 Model Executor
        self.forward_token_generator_to_model_worker()

        # 执行后处理
        self.forward_step_postprocess()

        # 发送输出到 Detokenizer
        self.send_to_detokenizer_process()
```

**关键特性**:
- 单线程同步执行
- 无上下文切换
- 极简的事件循环
- CPU 亲和性优化

### 3.3 结构化输出支持

| 特性 | vLLM | SGLang |
|------|------|--------|
| **JSON Schema** | ✅ (≥0.6.3, 通过插件) | ✅ (原生支持) |
| **Regex 约束** | ✅ (≥0.6.3, 通过插件) | ✅ (原生支持) |
| **Grammar 约束** | ✅ (≥0.6.3) | ✅ (原生支持) |
| **Choice 约束** | ✅ (≥0.6.3) | ✅ (原生支持) |
| **性能** | 成功率 92.3% | **成功率 99.7%** |
| **延迟** | 基准 | **180ms 更低** |

#### vLLM 结构化输出 (需要插件)

```python
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams

# Regex 约束
guided_params = GuidedDecodingParams(regex=r"\w+@\w+\.com\n")

# JSON 约束
json_schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"}
    }
}
guided_params = GuidedDecodingParams(json=json_schema)

llm = LLM(model="model_name")
outputs = llm.generate(prompts, SamplingParams(guided_decoding=guided_params))
```

**集成方案**: Outlines, lm-format-enforcer, XGrammar (默认)

#### SGLang 结构化输出 (原生支持)

```python
from sglang import function, generation, Runtime

# 原生 JSON Schema 约束
@function
def extract_info(question):
    gen = generation(
        question,
        temperature=0.0,
        json_output=True,  # 原生支持
        stop="}\n"
    )
    return gen

# 或者使用正则表达式约束
gen = generation(
    pattern=r"[A-Z][a-z]+@[a-z]+\.com",  # 原生正则
    temperature=0.0
)
```

**优势**:
- 无需外部依赖
- FSM (有限状态机) 原生实现
- Token 级实时验证
- 更低延迟

---

## 四、分布式推理支持

### 4.1 并行策略对比

| 并行类型 | vLLM | SGLang |
|----------|------|--------|
| **Tensor Parallel (TP)** | ✅ 完整支持 | ✅ 完整支持 |
| **Pipeline Parallel (PP)** | ✅ 支持 | ✅ 优化支持 |
| **Data Parallel (DP)** | ✅ 完整支持 | ⚠️ 仅单节点 |
| **Expert Parallel (EP)** | ✅ 支持 (MoE) | ✅ 优化支持 (DeepSeek) |
| **DP Attention** | ❌ 不支持 | ✅ 支持 (MLA 模型) |
| **Prefill-Decode 分离** | ❌ 不支持 | ✅ 支持 |

### 4.2 Tensor Parallelism (TP) 对比

#### vLLM TP

- **权重分割方式**: 按 head 维度分割 Attention 层
- **通信**: All-gather 操作聚合结果
- **最佳场景**: 单节点高速互连 (NVLink)
- **配置**: `--tensor-parallel-size` 或 `tensor_parallel_size`

```python
from vllm import LLM

llm = LLM(
    model="meta-llama/Llama-2-70b-chat-hf",
    tensor_parallel_size=4  # 4 卡 TP
)
```

#### SGLang TP

- **权重分割方式**:
  - Embedding: 按词汇表段分割
  - Attention: 按 HEAD 分割
  - Attention 投影: 按行分割
- **优势**: 减少流水线并行的跨节点通信
- **配置**: `--tp-size` 或 `--tp`

```bash
python -m sglang.launch_server \
  --model-path $MODEL_PATH \
  --tp 16 \
  --host 0.0.0.0 \
  --port 30000
```

### 4.3 Pipeline Parallelism (PP) 对比

#### vLLM PP

- **机制**: Transformer 层按顺序分布到 GPU
- **优化**: 微批次隐藏通信延迟
- **最佳场景**: 深度模型，TP 通信开销高时
- **配置**: `--pipeline-parallel-size` 或 `pipeline_parallel_size`

```python
llm = LLM(
    model="huge-model",
    tensor_parallel_size=4,
    pipeline_parallel_size=2,  # 总 GPU = 4 × 2 = 8
    gpu_memory_utilization=0.95
)
```

#### SGLang PP (优化版)

- **通信优化**:
  1. PP rank 0 之间的请求/控制信息
  2. 所有 TP rank 之间的隐藏状态点对点通信
- **关键优化**: 仅传输部分隐藏状态分片，然后在 PP rank 内 all-gather
- **优势**: 当 PP rank 在不同节点时，减少跨节点通信

```bash
python -m sglang.launch_server \
  --model-path $MODEL_PATH \
  --tp 16 \
  --pp 2 \
  --dist-init-addr $MASTER_IP:50000 \
  --nnodes 2
```

### 4.4 SGLang 独有并行模式

#### DP Attention

- **目标**: MLA (Multi-head Latent Attention) 模型 (如 DeepSeek V2/V3)
- **机制**: 将 batch 分成更小的批次，由 GPU 子集处理
- **优化**: 子集 GPU 计算 Attention，FFN 使用 TP

#### Expert Parallelism (EP)

- **目标**: MoE (Mixture of Experts) 模型
- **机制**: 将专家计算路由到特定 GPU，而非所有 GPU
- **优化**: DeepSeek V2/V3 专用优化

#### Prefill-Decode Disaggregation

- **机制**: 将 prefill 和 decode 阶段分离到不同 GPU
- **优势**: 每个阶段的专用硬件优化
- **性能**: DeepSeek V3 在 96 GPU 集群上输出吞吐量提升 **5x**

### 4.5 分布式通信对比

| 组件 | vLLM | SGLang |
|------|------|--------|
| **GPU 通信** | NCCL | NCCL + 自定义协议 |
| **进程通信** | ZeroMQ + 共享内存 | ZeroMQ (主要) |
| **分布式框架** | Ray (可选) | 原生支持 |
| **多节点部署** | ✅ 良好 | ✅ 优化 (PP) |

---

## 五、功能特性对比

### 5.1 核心功能矩阵

| 功能 | vLLM | SGLang | 说明 |
|------|------|--------|------|
| **OpenAI API 兼容** | ✅ | ✅ | 两者都完全兼容 |
| **流式输出** | ✅ | ✅ | Token-by-token 流式 |
| **多模态支持** | ✅ | ✅ | Vision, Audio 模型 |
| **量化支持** | ✅ | ✅ | FP8, INT4, AWQ, GPTQ |
| **LoRA 支持** | ✅ | ✅ | 动态 LoRA 加载 |
| **Speculative Decoding** | ✅ | ✅ | 推测解码 |
| **Prefix Caching** | ✅ (有限) | ✅ (RadixAttention) | SGLang 更强 |
| **Chunked Prefill** | ✅ | ✅ | 长提示分块处理 |
| **CUDA Graph** | ✅ | ✅ | 减少 Python-CUDA 开销 |
| **Multi-LoRA Batching** | ✅ | ✅ | 批量 LoRA 请求 |
| **Tool Calling** | ⚠️ 部分 | ✅ 原生 | SGLang 更完善 |
| **Function Calling** | ⚠️ 需要 OpenAI 兼容层 | ✅ 原生 DSL | - |
| **JSON Mode** | ✅ (≥0.6.3) | ✅ 原生 | - |
| **Regex 约束** | ✅ (≥0.6.3) | ✅ 原生 | - |
| **Grammar 约束** | ✅ (≥0.6.3) | ✅ 原生 | - |
| **Beam Search** | ✅ | ✅ | - |
| **Sampling Parameters** | ✅ 丰富 | ✅ 丰富 | top-k, top-p, temperature 等 |

### 5.2 API 兼容性

#### OpenAI API 兼容

两者都提供 OpenAI 兼容的 API:

```python
import openai

# vLLM
client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-used"
)

# SGLang (完全相同的 API)
client = openai.OpenAI(
    base_url="http://localhost:30000/v1",
    api_key="not-used"
)

response = client.chat.completions.create(
    model="meta-llama/Llama-3-8B",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### 5.3 高级特性对比

#### Multi-LoRA Batching

| 框架 | 实现 | 性能 |
|------|------|------|
| **vLLM** | 动态 LoRA 加载器 | 支持 100+ LoRA |
| **SGLang** | Multi-LoRA 批处理 | 支持 100+ LoRA |

#### Speculative Decoding (推测解码)

| 框架 | 支持模型 | 性能提升 |
|------|----------|---------|
| **vLLM** | 任意 draft model | 1.5-2x |
| **SGLang** | 任意 draft model | 1.5-2x |

#### Vision Multimodal

| 框架 | 支持模型 | 图像处理优化 |
|------|----------|-------------|
| **vLLM** | LLaVA, Qwen-VL, 等 | 基础优化 |
| **SGLang** | LLaVA, Qwen2.5-VL, 等 | **4K 图像 2.3s→0.8s** |

---

## 六、模型支持对比

### 6.1 模型族支持

| 模型族 | vLLM | SGLang | 备注 |
|--------|------|--------|------|
| **Llama (1/2/3/3.1/3.2)** | ✅ | ✅ | 包括 Vision 变体 |
| **Qwen (1.5/2/2.5/3)** | ✅ | ✅ | 包括 VL 和 MoE |
| **Mistral (7B/8x7B/Mixtral)** | ✅ | ✅ | 包括 MoE |
| **DeepSeek (V2/V3/R1)** | ✅ | ✅ **优化** | SGLang 有专用优化 |
| **Grok (1)** | ✅ | ✅ | - |
| **Phi (1/2/3)** | ✅ | ✅ | - |
| **Gemma (1/2)** | ✅ | ✅ | - |
| **ChatGLM** | ✅ | ✅ | - |
| **Baichuan** | ✅ | ✅ | - |
| **Yi** | ✅ | ✅ | - |
| **InternLM** | ✅ | ✅ | - |

### 6.2 多模态模型支持

| 模型类型 | vLLM | SGLang |
|----------|------|--------|
| **Vision-Language** | ✅ | ✅ |
| **LLaVA 系列** | ✅ | ✅ |
| **Qwen-VL 系列** | ✅ | ✅ |
| **InternVL** | ✅ | ✅ |
| **多图像输入** | ✅ | ✅ (最多 3000 张) |
| **视频输入** | ✅ | ✅ |
| **Audio 模型** | ✅ | ⚠️ 有限 |

### 6.3 特殊架构支持

| 架构 | vLLM | SGLang |
|------|------|--------|
| **MoE (Mixture of Experts)** | ✅ | ✅ **优化** |
| **MLA (Multi-head Latent Attention)** | ⚠️ 有限 | ✅ **原生** (DeepSeek) |
| **Sliding Window Attention** | ✅ | ✅ |
| **ALiBi** | ✅ | ✅ |
| **RoPE** | ✅ | ✅ |

### 6.4 DeepSeek 模型专项对比

| 特性 | vLLM | SGLang |
|------|------|--------|
| **DeepSeek-V3 支持** | ✅ | ✅ **Day-0 支持** |
| **MLA 优化** | ⚠️ 基础 | ✅ **专用优化** |
| **EP 支持** | ✅ | ✅ **优化** |
| **DP Attention** | ❌ | ✅ |
| **FP8 KV Cache** | ✅ | ✅ |
| **Multi-token Prediction** | ❌ | ✅ |
| **DeepGemm Kernels** | ❌ | ✅ |
| **96GPU 集群优化** | ⚠️ 有限 | ✅ **验证** |

---

## 七、生态系统对比

### 7.1 社区指标 (2025 数据)

| 指标 | vLLM | SGLang |
|------|------|--------|
| **GitHub Stars** | 54,400+ | 4,100+ |
| **月增长率** | 稳定 | 15% |
| **贡献者** | 740+ | 50+ |
| **月度 PR 合并** | 15-20 | 30+ |
| **文档质量** | 9/10 | 6/10 |
| **中文文档** | ✅ 良好 | ⚠️ 有限 |
| **起源机构** | UC Berkeley | LMSYS Org |

### 7.2 企业支持

| 公司/组织 | vLLM | SGLang |
|----------|------|--------|
| **Meta** | ✅ 官方支持 | ⚠️ 间接 |
| **NVIDIA** | ✅ 官方支持 | ✅ 合作 |
| **AWS** | ✅ 集成 | ✅ 集成 |
| **Azure** | ✅ 集成 | ✅ 集成 |
| **Google Cloud** | ✅ 集成 | ✅ 集成 |
| **Alibaba Cloud** | ✅ 集成 | ✅ 集成 |
| **DeepSeek** | ✅ 推荐 | ✅ **推荐** |
| **xAI** | ⚠️ 间接 | ✅ **生产使用** |
| **AMD** | ✅ 支持 | ✅ **合作** |

### 7.3 部署平台支持

| 平台 | vLLM | SGLang |
|------|------|--------|
| **Docker** | ✅ | ✅ |
| **Kubernetes** | ✅ | ✅ |
| **HuggingFace** | ✅ 深度集成 | ✅ 集成 |
| **Ray Serve** | ✅ | ⚠️ 有限 |
| **KServe** | ✅ | ⚠️ 有限 |
| **SageMaker** | ✅ | ⚠️ 有限 |
| **Vertex AI** | ✅ | ⚠️ 有限 |

### 7.4 监控与可观测性

| 功能 | vLLM | SGLang |
|------|------|--------|
| **Prometheus 指标** | ✅ | ✅ |
| **OpenTelemetry** | ✅ | ✅ |
| **Profiling 工具** | ✅ | ✅ |
| **日志系统** | ✅ | ✅ |
| **性能分析** | ⭐⭐⭐⭐ | ⭐⭐⭐ |

### 7.5 学习资源

| 资源类型 | vLLM | SGLang |
|----------|------|--------|
| **官方文档** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **教程数量** | 丰富 | 增长中 |
| **社区教程** | 非常多 | 较少 |
| **视频教程** | 丰富 | 较少 |
| **示例代码** | 丰富 | 增长中 |

---

## 八、使用场景建议

### 8.1 推荐 vLLM 的场景

| 场景 | 原因 |
|------|------|
| ✅ **通用聊天机器人** | 高吞吐量，成熟稳定 |
| ✅ **简单问答系统** | 单轮请求优化 |
| ✅ **高并发 API 服务** | 稳定的并发性能 |
| ✅ **内容生成系统** | 批处理优化 |
| ✅ **推荐系统** | 高吞吐优先 |
| ✅ **资源受限环境** | 更好的内存效率 |
| ✅ **快速集成 OpenAI API** | 即插即用 |
| ✅ **MoE 模型部署** | 更成熟的并行策略 |
| ✅ **企业级生产** | 文档完善，社区大 |

### 8.2 推荐 SGLang 的场景

| 场景 | 原因 |
|------|------|
| ✅ **复杂 Agent 工作流** | 原生 DSL 支持 |
| ✅ **多轮对话系统** | RadixAttention 前缀共享 |
| ✅ **结构化输出需求** | 原生 JSON/Regex 约束 |
| ✅ **高并发聊天应用** | 稳定的并发性能 |
| ✅ **DeepSeek 模型** | 专用优化 |
| ✅ **多步骤推理任务** | 更好的性能 |
| ✅ **共享前缀场景** | RadixCache 命中率高 |
| ✅ **RAG 应用** | 共享上下文文档 |
| ✅ **Tool Calling** | 原生函数调用支持 |
| ✅ **Prefill-Decode 分离** | 专用硬件优化 |

### 8.3 混合部署策略

对于复杂系统，可以考虑混合部署:

```
┌─────────────────────────────────────────────────────┐
│                   应用层                            │
└─────────────────────────────────────────────────────┘
         │                              │
         ▼                              ▼
┌──────────────────┐        ┌──────────────────────┐
│   vLLM 实例      │        │   SGLang 实例         │
│   (通用推理)     │        │   (复杂工作流)         │
│                  │        │                      │
│   - 简单问答     │        │   - 多轮对话          │
│   - 单轮请求     │        │   - Agent 工作流      │
│   - 内容生成     │        │   - 结构化输出        │
└──────────────────┘        └──────────────────────┘
```

---

## 九、部署配置示例

### 9.1 vLLM 部署示例

#### 单 GPU 基础部署

```bash
pip install vllm

python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Meta-Llama-3-8B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto \
  --gpu-memory-utilization 0.9
```

#### 多 GPU Tensor Parallel

```bash
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Meta-Llama-3-70B-Instruct \
  --tensor-parallel-size 4 \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto \
  --gpu-memory-utilization 0.9
```

#### Pipeline + Tensor Parallel

```bash
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Meta-Llama-3-70B-Instruct \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 2 \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto \
  --gpu-memory-utilization 0.95
```

#### Python API 使用

```python
from vllm import LLM, SamplingParams

# 初始化
llm = LLM(
    model="meta-llama/Meta-Llama-3-8B-Instruct",
    tensor_parallel_size=2,
    gpu_memory_utilization=0.9,
    max_model_len=8192
)

# 生成参数
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=512
)

# 批量生成
prompts = [
    "Write a quicksort algorithm in Python.",
    "Explain quantum computing in simple terms."
]
outputs = llm.generate(prompts, sampling_params)

# 输出结果
for output in outputs:
    print(f"Prompt: {output.prompt}")
    print(f"Generated: {output.outputs[0].text}\n")
```

### 9.2 SGLang 部署示例

#### 单 GPU 基础部署

```bash
pip install "sglang[all]"

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3-8B-Instruct \
  --host 0.0.0.0 \
  --port 30000 \
  --tp 1
```

#### 多 GPU Tensor Parallel

```bash
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3-70B-Instruct \
  --tp 8 \
  --host 0.0.0.0 \
  --port 30000
```

#### Pipeline + Tensor Parallel (多节点)

```bash
# 节点 0 (主节点)
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3-70B-Instruct \
  --tp 4 \
  --pp 2 \
  --dist-init-addr $MASTER_IP:50000 \
  --nnodes 2 \
  --node-rank 0 \
  --host 0.0.0.0 \
  --port 30000

# 节点 1
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3-70B-Instruct \
  --tp 4 \
  --pp 2 \
  --dist-init-addr $MASTER_IP:50000 \
  --nnodes 2 \
  --node-rank 1 \
  --host 0.0.0.0 \
  --port 30000
```

#### DeepSeek-V3 优化部署 (8x H200)

```bash
docker run --gpus all --shm-size 32g -p 30000:30000 \
  lmsysorg/sglang:latest \
  python3 -m sglang.launch_server \
  --model deepseek-ai/DeepSeek-V3 \
  --tp 8 \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 30000
```

#### Python API 使用

```python
from sglang import function, generation, Runtime

# 初始化运行时
runtime = Runtime(
    model_path="meta-llama/Meta-Llama-3-8B-Instruct",
    tp_size=2,
    port=30000
)

# 简单生成
@function
def generate_text(question):
    gen = generation(question, temperature=0.7, max_tokens=512)
    return gen

# 多轮对话
@function
def multi_turn_chat(history):
    for turn in history:
        gen = generation(
            turn["user"],
            temperature=0.7,
            max_tokens=512
        )
        turn["assistant"] = gen

# 结构化输出
@function
def extract_structured_data(text):
    gen = generation(
        text,
        temperature=0.0,
        json_output=True,
        stop="}\n"
    )
    return gen
```

### 9.3 Docker Compose 部署

#### vLLM Docker Compose

```yaml
version: '3.8'

services:
  vllm:
    image: vllm/vllm-openai:latest
    container_name: vllm-server
    ports:
      - "8000:8000"
    environment:
      - MODEL_NAME=meta-llama/Meta-Llama-3-8B-Instruct
    command: >
      --model $MODEL_NAME
      --host 0.0.0.0
      --port 8000
      --tensor-parallel-size 2
      --gpu-memory-utilization 0.9
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 2
              capabilities: [gpu]
    volumes:
      - /path/to/models:/models
    restart: unless-stopped
```

#### SGLang Docker Compose

```yaml
version: '3.8'

services:
  sglang:
    image: lmsysorg/sglang:latest
    container_name: sglang-server
    ports:
      - "30000:30000"
    environment:
      - MODEL_PATH=/models/meta-llama/Meta-Llama-3-8B-Instruct
    command: >
      python3 -m sglang.launch_server
      --model-path $MODEL_PATH
      --tp 2
      --host 0.0.0.0
      --port 30000
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 2
              capabilities: [gpu]
    volumes:
      - /path/to/models:/models
    shm_size: '16gb'
    restart: unless-stopped
```

---

## 十、总结与建议

### 10.1 核心差异总结

| 维度 | vLLM 优势 | SGLang 优势 |
|------|----------|------------|
| **内存效率** | PagedAttention <4% 碎片 | RadixAttention 前缀共享 |
| **吞吐量** | 单轮场景更高 | 多轮/复杂场景更高 |
| **延迟** | 基线性能 | TTFT 更快 |
| **结构化输出** | 插件支持 | 原生支持，性能更好 |
| **多轮对话** | 基础支持 | RadixCache 显著优势 |
| **DeepSeek** | 基础支持 | 专用优化 |
| **生态系统** | 成熟，文档完善 | 快速发展 |
| **稳定性** | 生产验证 | 快速迭代 |

### 10.2 选择决策树

```
开始
  │
  ├─ 主要使用场景是什么？
  │   ├─ 通用推理/高吞吐 → vLLM
  │   ├─ 多轮对话 → SGLang
  │   ├─ Agent 工作流 → SGLang
  │   ├─ 结构化输出 → SGLang
  │   └─ 内容生成 → vLLM
  │
  ├─ 使用的模型是什么？
  │   ├─ DeepSeek → SGLang (优化)
  │   ├─ Llama → 两者皆可
  │   └─ 其他模型 → vLLM (更广泛支持)
  │
  ├─ 部署环境如何？
  │   ├─ 生产环境/企业 → vLLM (稳定)
  │   ├─ 快速迭代/实验 → SGLang
  │   └─ 资源受限 → vLLM (内存效率)
  │
  └─ 团队技能如何？
      ├─ 机器学习背景 → vLLM
      └─ 软件工程背景 → SGLang (更友好)
```

### 10.3 2025 趋势与展望

1. **性能差距缩小**: 两者都在互相学习，vLLM v1 架构升级后重新获得竞争力

2. **DeepSeek 优化之战**: SGLang 在 DeepSeek 模型上保持领先，但 vLLM 正在追赶

3. **结构化输出**: 从插件化向原生支持发展，两者都在改进

4. **分布式推理**: 多节点部署、Prefill-Decode 分离等高级特性成为竞争焦点

5. **生态系统**: vLLM 保持领先，但 SGLang 增长更快

### 10.4 最终建议

**对于企业/生产环境**:
- 默认选择 **vLLM**，成熟稳定，文档完善
- 如果有 DeepSeek 模型或多轮对话需求，考虑 **SGLang**

**对于初创/快速迭代**:
- **SGLang** 提供更好的开发体验和性能
- 复杂工作流和 Agent 应用场景优势明显

**对于混合需求**:
- 考虑**混合部署**，vLLM 处理通用推理，SGLang 处理复杂工作流
- 使用 API 网关统一两个框架的接口

---

## 附录：参考资料

### 官方文档
- [SGLang 官方文档](https://docs.sglang.io/)
- [SGLang GitHub](https://github.com/sgl-project/sglang)
- [vLLM 官方文档](https://docs.vllm.ai/)
- [vLLM GitHub](https://github.com/vllm-project/vllm)

### 技术博客
- [LMSYS Blog](https://lmsys.org/blog/) (SGLang 发布与更新)
- [vLLM 论文与设计文档](https://docs.vllm.ai/en/latest/design/architecture.html)

### 性能测试
- [DeepSeek-V3 性能对比 (CSDN)](https://m.blog.csdn.net/gitblog_00609/article/details/152102983)
- [SGLang vs vLLM 性能争议 (网易)](http://www.163.com/dy/article/JTK4BSAL0519EA27.html)

### 社区资源
- [SGLang Slack](https://slack.sglang.io/)
- [SGLang Weekly Dev Meeting](https://meet.sglang.io/)
- [vLLM Discord 社区]

---

**报告生成**: 2026-03-02
**分析框架版本**: SGLang (main), vLLM (main)
**报告作者**: Claude (基于源码分析与技术博客)

---

## Sources:
- [SGLang Documentation](https://docs.sglang.io/)
- [SGLang GitHub](https://github.com/sgl-project/sglang)
- [vLLM Documentation](https://docs.vllm.ai/)
- [vLLM GitHub](https://github.com/vllm-project/vllm)
- [DeepSeek-V3 Performance Comparison](https://m.blog.csdn.net/gitblog_00609/article/details/152102983)
- [SGLang vs vLLM Performance Debate](http://www.163.com/dy/article/JTK4BSAL0519EA27.html)
- [LMSYS Blog](https://lmsys.org/blog/)
