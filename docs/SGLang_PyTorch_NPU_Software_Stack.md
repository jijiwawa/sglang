# SGLang + PyTorch + torch_npu 软件栈与API调用关系

本文档详细梳理 SGLang、PyTorch 和 torch_npu/CUDA 的软件栈层次结构，以及高频API的调用关系。

---

## 目录

1. [软件栈全景图](#1-软件栈全景图)
2. [各层API详解](#2-各层api详解)
3. [高频API调用链分析](#3-高频api调用链分析)
4. [NPU特定实现](#4-npu特定实现)
5. [CUDA实现对比](#5-cuda实现对比)
6. [性能优化关键点](#6-性能优化关键点)

---

## 1. 软件栈全景图

### 1.1 完整软件栈层次

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              应用层 (Application Layer)                       │
│  HTTP Server / Engine API / OpenAI API                                      │
│  [http_server.py, engine.py]                                                │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            SGLang 调度层 (Scheduling Layer)                   │
│  ┌───────────────────┐  ┌───────────────────┐  ┌─────────────────────────┐  │
│  │   Scheduler       │  │ TokenizerManager  │  │  DetokenizerManager     │  │
│  │  [scheduler.py]   │  │ [tokenizer_       │  │ [detokenizer_manager.py]│  │
│  │                   │  │  manager.py]      │  │                         │  │
│  └───────────────────┘  └───────────────────┘  └─────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          SGLang 模型执行层 (Model Execution Layer)             │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                         ModelRunner                                    │  │
│  │  [model_executor/model_runner.py]                                     │  │
│  │  ┌─────────────────┐  ┌─────────────────┐  ┌───────────────────────┐  │  │
│  │  │ ForwardBatch    │  │ CudaGraphRunner │  │ NPUGraphRunner        │  │  │
│  │  │ [forward_batch] │  │ [cuda_graph_    │  │ [npu_graph_runner.py] │  │  │
│  │  │                 │  │  runner.py]     │  │                       │  │  │
│  │  └─────────────────┘  └─────────────────┘  └───────────────────────┘  │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          SGLang 算子层 (Operator Layer)                       │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                     RadixAttention                                     │  │
│  │  [layers/radix_attention.py]                                          │  │
│  │  ┌─────────────────────────────────────────────────────────────────┐  │  │
│  │  │              Attention Backend (抽象接口)                         │  │  │
│  │  │  [layers/attention/base_attn_backend.py]                        │  │  │
│  │  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────────────┐  │  │  │
│  │  │  │FlashInferBackend│ │TritonBackend │ │ AscendAttnBackend(NPU)│  │  │  │
│  │  │  │[flashinfer_   │ │[triton_      │ │[ascend_backend.py]    │  │  │  │
│  │  │  │ backend.py]   │ │backend.py]   │ │                       │  │  │  │
│  │  │  └───────────────┘ └───────────────┘ └───────────────────────┘  │  │  │
│  │  └─────────────────────────────────────────────────────────────────┘  │  │
│  │  ┌─────────────────┐  ┌─────────────────┐  ┌───────────────────────┐  │  │
│  │  │   KVCache       │  │  MemoryPool     │  │  RadixCache           │  │  │
│  │  │  [memory_pool]  │  │ [memory_pool.py]│  │ [radix_cache.py]      │  │  │
│  │  └─────────────────┘  └─────────────────┘  └───────────────────────┘  │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          内核封装层 (Kernel Wrapper Layer)                    │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                         sgl-kernel                                     │  │
│  │  [sgl-kernel/python/sgl_kernel/]                                      │  │
│  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐ ┌────────────┐  │  │
│  │  │ flash_attn.py │ │   gemm.py     │ │   moe.py      │ │ sampling.py │  │  │
│  │  │ [FA3/FA4接口] │ │ [FP8/INT8 MM] │ │ [MoE算子]     │ │ [采样算子]  │  │  │
│  │  └───────────────┘ └───────────────┘ └───────────────┘ └────────────┘  │  │
│  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐                 │  │
│  │  │  top_k.py     │ │ allreduce.py  │ │ attention.py  │                 │  │
│  │  │ [TopK采样]    │ │ [AllReduce]   │ │ [注意力后端]  │                 │  │
│  │  └───────────────┘ └───────────────┘ └───────────────┘                 │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                         jit_kernel (JIT编译)                           │  │
│  │  [python/sglang/jit_kernel/]                                          │  │
│  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐                 │  │
│  │  │   norm.py     │ │   rope.py     │ │   hicache.py  │                 │  │
│  │  │ [RMSNorm]     │ │ [RoPE]        │ │ [层级缓存]    │                 │  │
│  │  └───────────────┘ └───────────────┘ └───────────────┘                 │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          PyTorch 框架层 (PyTorch Framework Layer)             │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                         torch.nn                                       │  │
│  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐                 │  │
│  │  │ nn.Linear     │ │ nn.Embedding  │ │ nn.ModuleList │                 │  │
│  │  │ nn.LayerNorm  │ │ nn.Softmax    │ │ nn.Parameter  │                 │  │
│  │  └───────────────┘ └───────────────┘ └───────────────┘                 │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                         torch.ops                                      │  │
│  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐                 │  │
│  │  │ torch.matmul  │ │ torch.softmax │ │ torch.cat     │                 │  │
│  │  │ torch.split   │ │ torch.index   │ │ torch.gather  │                 │  │
│  │  └───────────────┘ └───────────────┘ └───────────────┘                 │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                       torch.cuda / torch_npu                           │  │
│  │  ┌─────────────────────────────────────────────────────────────────┐  │  │
│  │  │ torch.cuda.Stream() / torch_npu.npu.Stream()                    │  │  │
│  │  │ torch.cuda.Event() / torch_npu.npu.Event()                      │  │  │
│  │  │ torch.cuda.synchronize() / torch_npu.npu.synchronize()          │  │  │
│  │  └─────────────────────────────────────────────────────────────────┘  │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          设备抽象层 (Device Abstraction Layer)                │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │           CUDA                        │           NPU                  │  │
│  │  ┌─────────────────────┐             │  ┌─────────────────────┐       │  │
│  │  │ torch.cuda          │             │  │ torch_npu           │       │  │
│  │  │ ┌─────────────────┐ │             │  │ ┌─────────────────┐ │       │  │
│  │  │ │ cudaMalloc      │ │             │  │ │ aclrtMalloc     │ │       │  │
│  │  │ │ cudaMemcpy      │ │             │  │ │ aclrtMemcpy     │ │       │  │
│  │  │ │ cudaLaunchKernel│ │             │  │ │ aclrtLaunchKernel│ │       │  │
│  │  │ └─────────────────┘ │             │  │ └─────────────────┘ │       │  │
│  │  └─────────────────────┘             │  └─────────────────────┘       │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          硬件内核层 (Hardware Kernel Layer)                   │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │      CUDA Kernels                    │      NPU Kernels               │  │
│  │  ┌─────────────────────┐             │  ┌─────────────────────┐       │  │
│  │  │ FlashAttention 3/4  │             │  │ FIA (FlashInfer NPU)│       │  │
│  │  │ Cutlass GEMM        │             │  │ Ascend CANN 算子    │       │  │
│  │  │ Triton Kernels      │             │  │ AIC/AIV 算子        │       │  │
│  │  │ cuBLAS / cuDNN      │             │  │ ACL NN 算子         │       │  │
│  │  │ NCCL                 │             │  │ HCCL                │       │  │
│  │  └─────────────────────┘             │  └─────────────────────┘       │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 目录结构映射

```
sglang/
├── python/sglang/srt/                    # SGLang Runtime
│   ├── entrypoints/                      # 应用层入口
│   │   ├── http_server.py               # HTTP API
│   │   └── engine.py                    # Python Engine
│   ├── managers/                         # 调度层
│   │   ├── scheduler.py                 # 核心调度器
│   │   ├── tokenizer_manager.py         # Tokenizer管理
│   │   └── detokenizer_manager.py       # Detokenizer管理
│   ├── model_executor/                   # 模型执行层
│   │   ├── model_runner.py              # 模型运行器
│   │   ├── cuda_graph_runner.py         # CUDA Graph
│   │   └── forward_batch_info.py        # 前向批次信息
│   ├── layers/                           # 算子层
│   │   ├── radix_attention.py           # 注意力模块
│   │   ├── attention/                   # 注意力后端
│   │   │   ├── base_attn_backend.py     # 抽象基类
│   │   │   ├── flashinfer_backend.py    # FlashInfer后端
│   │   │   ├── triton_backend.py        # Triton后端
│   │   │   └── flashattention_backend.py # FlashAttention后端
│   │   └── quantization/                # 量化层
│   ├── mem_cache/                        # 内存缓存
│   │   ├── memory_pool.py               # 内存池
│   │   ├── radix_cache.py               # Radix缓存
│   │   └── allocator.py                 # 内存分配器
│   ├── hardware_backend/                 # 硬件后端
│   │   └── npu/                         # NPU专用实现
│   │       ├── memory_pool_npu.py       # NPU内存池
│   │       ├── attention/               # NPU注意力
│   │       │   └── ascend_backend.py    # Ascend后端
│   │       └── graph_runner/            # NPU图执行
│   └── distributed/                      # 分布式通信
│       └── device_communicators/        # 设备通信
│           └── npu_communicator.py      # NPU通信
├── sgl-kernel/                           # 内核封装层
│   └── python/sgl_kernel/               # Python绑定
│       ├── flash_attn.py                # FlashAttention
│       ├── gemm.py                      # GEMM算子
│       ├── moe.py                       # MoE算子
│       ├── sampling.py                  # 采样算子
│       └── allreduce.py                 # 通信算子
└── python/sglang/jit_kernel/             # JIT内核
    ├── norm.py                          # 归一化
    ├── rope.py                          # 位置编码
    └── hicache.py                       # 层级缓存
```

---

## 2. 各层API详解

### 2.1 SGLang 调度层 API

```python
# scheduler.py - 核心调度器
class Scheduler:
    # 高频调度的API

    def event_loop_overlap(self):
        """CPU-GPU流水线重叠的事件循环"""
        while True:
            recv_reqs = self.recv_requests()      # 接收请求
            batch = self.get_next_batch_to_run()  # 获取下一批次
            batch_result = self.run_batch(batch)  # 执行批次
            self.process_batch_result(...)        # 处理结果

    def recv_requests(self) -> List[Request]:
        """ZMQ非阻塞接收请求"""
        # 使用 zmq.NOBLOCK 标志

    def get_next_batch_to_run(self) -> Optional[ScheduleBatch]:
        """调度决策：从waiting_queue构建运行批次"""
        # 调用 schedule_policy.calc_priority()

    def run_batch(self, batch: ScheduleBatch) -> BatchResult:
        """执行模型前向传播"""
        # 调用 model_runner.forward()
```

### 2.2 SGLang 模型执行层 API

```python
# model_executor/model_runner.py
class ModelRunner:
    # 核心前向传播API

    def forward(self, forward_batch: ForwardBatch) -> LogitsProcessorOutput:
        """
        执行一次完整的模型前向传播
        调用频率：每个decode step一次
        """
        # 1. 嵌入层
        hidden_states = self.model.embed_tokens(input_ids)

        # 2. Transformer层循环
        for layer in self.model.layers:
            hidden_states = layer(hidden_states, forward_batch)

        # 3. LM Head
        logits = self.model.lm_head(hidden_states)

        return logits

    def forward_decode(self, forward_batch: ForwardBatch):
        """Decode阶段前向传播（使用CUDA Graph）"""

    def forward_extend(self, forward_batch: ForwardBatch):
        """Prefill阶段前向传播"""
```

```python
# model_executor/forward_batch_info.py
@dataclass
class ForwardBatch:
    """前向传播批次信息"""
    # 高频访问字段
    input_ids: torch.Tensor           # [num_tokens]
    positions: torch.Tensor           # [num_tokens]
    seq_lens: torch.Tensor            # [batch_size]
    block_tables: torch.Tensor        # [batch_size, max_blocks]

    # 前向模式
    forward_mode: ForwardMode         # DECODE / EXTEND / IDLE

    # KV缓存引用
    req_pool_indices: torch.Tensor
    out_cache_loc: torch.Tensor
```

### 2.3 SGLang 注意力层 API

```python
# layers/radix_attention.py
class RadixAttention(nn.Module):
    """SGLang核心注意力模块"""

    def forward(
        self,
        q: torch.Tensor,      # [num_tokens, num_heads, head_dim]
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """
        高频调用：每层Transformer调用一次
        """
        # 分发到具体后端
        return self.attn_backend.forward(q, k, v, self, forward_batch)
```

```python
# layers/attention/base_attn_backend.py
class AttentionBackend(ABC):
    """注意力后端抽象基类"""

    @abstractmethod
    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """初始化前向传播元数据"""

    @abstractmethod
    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """Decode阶段注意力计算"""

    @abstractmethod
    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """Prefill阶段注意力计算"""
```

```python
# layers/attention/flashinfer_backend.py
class FlashInferAttnBackend(AttentionBackend):
    """FlashInfer后端实现"""

    def forward_decode(self, q, k, v, layer, forward_batch):
        """
        Decode阶段使用FlashInfer paged KV cache
        高频调用：每个token生成调用一次
        """
        # 调用FlashInfer wrapper
        return self.decode_wrapper.run(
            q,
            self.kv_cache.get_key_buffer(layer.layer_id),
            self.kv_cache.get_value_buffer(layer.layer_id),
            ...
        )

    def forward_extend(self, q, k, v, layer, forward_batch):
        """
        Prefill阶段使用FlashInfer prefill
        """
        return self.prefill_wrapper.run(q, k, v, ...)
```

### 2.4 SGLang 内存管理 API

```python
# mem_cache/memory_pool.py
class MHATokenToKVPool:
    """KV缓存内存池"""

    # 高频API
    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        """获取指定层的Key缓存"""
        return self.k_buffer[layer_id]

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        """获取指定层的Value缓存"""
        return self.v_buffer[layer_id]

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc: torch.Tensor,    # 缓存位置索引
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """
        写入KV缓存
        高频调用：每个prefill token调用一次
        """
        # 调用优化的store_cache kernel
        store_cache(k, v, k_cache, v_cache, loc)
```

```python
# mem_cache/allocator.py
class BaseTokenToKVPoolAllocator:
    """Token到KV缓存的分配器"""

    def alloc(self, need_slots: int) -> torch.Tensor:
        """分配缓存槽位"""
        # 使用buddy allocator或simple allocator

    def free(self, free_indices: torch.Tensor) -> None:
        """释放缓存槽位"""
```

### 2.5 sgl-kernel 内核层 API

```python
# sgl-kernel/python/sgl_kernel/flash_attn.py
def flash_attn_with_kvcache(
    q: torch.Tensor,                    # [seq_len, num_heads, head_dim]
    k_cache: torch.Tensor,              # [max_seq_len, num_kv_heads, head_dim]
    v_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,        # [batch_size]
    page_table: Optional[torch.Tensor], # Paged attention页表
    softmax_scale: float,
    causal: bool = True,
    ...
) -> torch.Tensor:
    """
    带KV缓存的FlashAttention
    极高频调用：每个decode token调用一次

    底层实现：
    - CUDA: 调用 sgl_kernel::flash_ops::flash_attn_with_kvcache
    - NPU: 调用 torch_npu.npu_fusion_attention
    """
```

```python
# sgl-kernel/python/sgl_kernel/gemm.py
def fp8_scaled_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """
    FP8量化矩阵乘法
    高频调用：每个MoE/Linear层调用
    """
    return torch.ops.sgl_kernel.fp8_scaled_mm.default(...)

def int8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
    """INT8量化矩阵乘法"""
    return torch.ops.sgl_kernel.int8_scaled_mm.default(...)
```

```python
# sgl-kernel/python/sgl_kernel/sampling.py
def top_k_top_p_sampling(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
) -> torch.Tensor:
    """
    Top-K Top-P 采样
    高频调用：每个生成的token调用一次
    """
    return torch.ops.sgl_kernel.top_k_top_p_sampling.default(...)
```

### 2.6 PyTorch 核心API

```python
# PyTorch基础张量操作（高频调用）

# 矩阵乘法
torch.matmul(a, b)                    # 通用矩阵乘法
torch.nn.functional.linear(x, w, b)   # 线性层

# 注意力相关
torch.nn.functional.scaled_dot_product_attention(q, k, v)  # SDPA

# 索引操作
torch.gather(input, dim, index)       # 收集操作
torch.index_select(input, dim, index) # 索引选择
torch.scatter_add(input, dim, index, src)  # 散射加法

# 形状操作
torch.cat(tensors, dim)               # 拼接
torch.split(tensor, split_size, dim)  # 分割
torch.view(input, *shape)             # 视图变换
torch.transpose(input, dim0, dim1)    # 转置

# 设备操作
torch.cuda.synchronize()              # CUDA同步
torch.cuda.Stream()                   # CUDA流
torch.cuda.Event()                    # CUDA事件
```

### 2.7 torch_npu API (NPU专用)

```python
# torch_npu 核心API

import torch_npu

# 设备管理
torch_npu.npu.synchronize()           # NPU同步
torch_npu.npu.Stream()                # NPU流
torch_npu.npu.Event()                 # NPU事件
torch_npu.npu.current_stream()        # 当前流

# NPU专用算子
torch_npu.npu_fusion_attention(       # NPU融合注意力
    query, key, value,
    head_num, input_layout,
    pse=None, padding_mask=None,
    atten_mask=None, scale=1.0,
    ...
)

torch_npu.npu_bmmV2(                  # NPU批矩阵乘法
    x1, x2, output_sizes
)

torch_npu.npu_rotary_mul(             # NPU旋转位置编码
    x, r1, r2
)

# 内存管理
torch_npu.npu.mem_get_info()          # 获取内存信息
torch_npu.npu.set_per_process_memory_fraction(fraction)

# 分布式通信 (HCCL)
torch_npu.distributed.init_process_group(
    backend='hccl',
    init_method='env://',
)
```

---

## 3. 高频API调用链分析

### 3.1 Decode阶段完整调用链

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Decode阶段调用链                                    │
└─────────────────────────────────────────────────────────────────────────────┘

Scheduler.event_loop_overlap()
    │
    ├─▶ recv_requests()
    │       └─▶ ZMQ recv (zmq.NOBLOCK)
    │
    ├─▶ get_next_batch_to_run()
    │       ├─▶ SchedulePolicy.calc_priority()
    │       ├─▶ RadixCache.match_prefix()
    │       └─▶ ScheduleBatch.prepare_for_decode()
    │
    ├─▶ run_batch(batch)
    │       │
    │       │   [ModelRunner.forward()]
    │       └─▶ ModelRunner.forward(forward_batch)
    │               │
    │               ├─▶ model.embed_tokens(input_ids)
    │               │       └─▶ torch.nn.Embedding.forward()
    │               │
    │               ├─▶ for layer in model.layers:
    │               │       │
    │               │       ├─▶ layer.input_layernorm(hidden_states)
    │               │       │       └─▶ RMSNorm/LayerNorm (Triton kernel)
    │               │       │
    │               │       ├─▶ layer.self_attn(q, k, v)
    │               │       │       │
    │               │       │       └─▶ RadixAttention.forward()
    │               │       │               │
    │               │       │               └─▶ AttentionBackend.forward_decode()
    │               │       │                       │
    │               │       │                       ├─[CUDA]─▶ FlashInferAttnBackend
    │               │       │                       │       └─▶ flashinfer.decode.run()
    │               │       │                       │               └─▶ flash_attn_with_kvcache()
    │               │       │                       │                       └─▶ sgl_kernel::flash_ops
    │               │       │                       │                               └─▶ CUDA kernel
    │               │       │                       │
    │               │       │                       └─[NPU]──▶ AscendAttnBackend
    │               │       │                               └─▶ torch_npu.npu_fusion_attention()
    │               │       │                                       └─▶ ACL kernel
    │               │       │
    │               │       ├─▶ layer.post_attention_layernorm()
    │               │       │
    │               │       └─▶ layer.mlp(hidden_states)
    │               │               ├─▶ gate_proj @ up_proj  (torch.matmul)
    │               │               ├─▶ activation (silu/gelu)
    │               │               └─▶ down_proj
    │               │
    │               └─▶ model.lm_head(hidden_states)
    │                       └─▶ torch.nn.Linear.forward()
    │
    ├─▶ launch_batch_sample_if_needed(batch_result)
    │       └─▶ top_k_top_p_sampling(logits, temperatures, top_ps, top_ks)
    │               └─▶ torch.ops.sgl_kernel.top_k_top_p_sampling
    │                       └─▶ CUDA/NPU kernel
    │
    └─▶ process_batch_result(batch, result)
            ├─▶ update KV cache in RadixCache
            └─▶ send output to DetokenizerManager
                    └─▶ ZMQ send
```

### 3.2 Prefill阶段调用链

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Prefill阶段调用链                                   │
└─────────────────────────────────────────────────────────────────────────────┘

Scheduler.get_next_batch_to_run()
    │
    ├─▶ SchedulePolicy.calc_priority(waiting_queue)
    │       ├─▶ RadixCache.match_prefix(token_ids)
    │       │       └─▶ TreeNode traversal (O(k))
    │       └─▶ sort by LPM/FCFS
    │
    └─▶ ScheduleBatch.prepare_for_extend()
            ├─▶ alloc_for_extend(batch)
            │       └─▶ TokenToKVPoolAllocator.alloc(need_slots)
            │
            └─▶ prepare input_ids, positions, seq_lens

ModelRunner.forward(forward_batch)
    │
    └─▶ for layer in model.layers:
            │
            ├─▶ layer.input_layernorm(hidden_states)
            │
            ├─▶ RadixAttention.forward(q, k, v)
            │       │
            │       ├─▶ save_kv_cache: store_cache(k, v, k_cache, v_cache, loc)
            │       │       │
            │       │       ├─[CUDA]─▶ Triton kernel (store_cache)
            │       │       │       └─▶ sglang.jit_kernel.kvcache.store_cache
            │       │       │
            │       │       └─[NPU]──▶ torch_npu.npu.index_copy_
            │       │
            │       └─▶ AttentionBackend.forward_extend()
            │               │
            │               ├─[CUDA]─▶ FlashInferAttnBackend.forward_extend()
            │               │       └─▶ flashinfer.prefill.run()
            │               │               └─▶ flash_attn_varlen_func()
            │               │
            │               └─[NPU]──▶ AscendAttnBackend.forward_extend()
            │                       └─▶ torch_npu.npu_fusion_attention()
            │
            └─▶ layer.mlp(hidden_states)
```

### 3.3 KV缓存读写调用链

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          KV缓存操作调用链                                    │
└─────────────────────────────────────────────────────────────────────────────┘

# 写入KV缓存
MHATokenToKVPool.set_kv_buffer(layer, loc, k, v)
    │
    ├─▶ 检查是否可以使用优化kernel
    │       if can_use_store_cache(row_bytes):
    │
    ├─[CUDA]─▶ store_cache(k, v, k_cache, v_cache, loc)
    │               │
    │               └─▶ sglang.jit_kernel.kvcache.store_cache
    │                       │
    │                       └─▶ Triton kernel
    │                               @triton.jit
    │                               def store_cache_kernel(...)
    │                                   tl.store(k_cache_ptr + offsets, k_data)
    │                                   tl.store(v_cache_ptr + offsets, v_data)
    │
    └─[NPU]──▶ k_cache[loc] = k
                    v_cache[loc] = v  # 使用alt_stream并行写入
                    │
                    └─▶ torch_npu.npu.index_copy_

# 读取KV缓存
MHATokenToKVPool.get_key_buffer(layer_id)
    │
    └─▶ return self.k_buffer[layer_id]

AttentionBackend.forward_decode()
    │
    └─▶ flash_attn_with_kvcache(
            q,
            k_cache=self.kv_pool.get_key_buffer(layer_id),
            v_cache=self.kv_pool.get_value_buffer(layer_id),
            page_table=block_tables,
            cache_seqlens=seq_lens,
        )
```

### 3.4 采样调用链

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          采样调用链                                          │
└─────────────────────────────────────────────────────────────────────────────┘

ModelRunner.sample(logits, sampling_params)
    │
    ├─▶ apply_temperature(logits / temperature)
    │
    ├─▶ top_k_top_p_sampling(
    │       logits,
    │       temperatures,
    │       top_ps,
    │       top_ks,
    │   )
    │       │
    │       └─▶ torch.ops.sgl_kernel.top_k_top_p_sampling.default(...)
    │               │
    │               ├─[CUDA]─▶ sgl_kernel::top_k_top_p_sampling_cuda
    │               │
    │               └─[NPU]──▶ sgl_kernel_npu::top_k_top_p_sampling_npu
    │
    └─▶ apply_repetition_penalty(tokens, penalty)
```

---

## 4. NPU特定实现

### 4.1 NPU硬件后端目录结构

```
hardware_backend/npu/
├── allocator_npu.py           # NPU内存分配器
├── memory_pool_npu.py         # NPU内存池实现
├── cmo.py                     # 缓存维护操作
├── utils.py                   # NPU工具函数
├── attention/                 # 注意力实现
│   ├── ascend_backend.py      # Ascend注意力后端
│   ├── ascend_torch_native_backend.py
│   └── mla_preprocess.py      # MLA预处理
├── graph_runner/              # NPU图执行器
│   ├── npu_graph_runner.py
│   ├── eagle_draft_npu_graph_runner.py
│   └── eagle_draft_extend_npu_graph_runner.py
├── modules/                   # NPU专用模块
│   └── deepseek_v2_attention_mla_npu.py
├── quantization/              # NPU量化
│   ├── fused_moe_method_npu.py
│   └── linear_method_npu.py
└── moe/                       # NPU MoE实现
```

### 4.2 Ascend注意力后端核心实现

```python
# hardware_backend/npu/attention/ascend_backend.py
class AscendAttnBackend(AttentionBackend):
    """华为Ascend NPU注意力后端"""

    def __init__(self, model_runner: ModelRunner):
        super().__init__()
        self.device = model_runner.device
        self.page_size = model_runner.page_size
        self.use_fia = get_bool_env_var("ASCEND_USE_FIA", "False")

        # 初始化注意力掩码构建器
        self.ascend_attn_mask_builder = AscendAttnMaskBuilder(
            model_runner, self.device, self.use_fia, self.use_mla
        )

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ):
        """
        NPU Decode阶段注意力计算
        使用 torch_npu.npu_fusion_attention
        """
        # 获取KV缓存
        k_cache = forward_batch.req_to_token_pool.get_key_buffer(layer.layer_id)
        v_cache = forward_batch.req_to_token_pool.get_value_buffer(layer.layer_id)

        if self.use_fia:
            # 使用FlashInfer Ascend后端
            return self._fia_decode(q, k_cache, v_cache, forward_batch)
        else:
            # 使用原生torch_npu注意力
            return self._native_decode(q, k, v, layer, forward_batch)

    def _native_decode(self, q, k, v, layer, forward_batch):
        """原生NPU注意力实现"""
        # 调用 torch_npu 融合注意力算子
        output = torch_npu.npu_fusion_attention(
            q, k, v,
            head_num=layer.tp_q_head_num,
            input_layout="BSND",
            scale=layer.scaling,
            atten_mask=self.mask,
            ...
        )
        return output

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ):
        """NPU Prefill阶段注意力计算"""
        # 写入KV缓存
        if save_kv_cache:
            self._store_kv_cache(layer, k, v, forward_batch)

        # 执行prefill注意力
        return torch_npu.npu_fusion_attention(
            q, k, v,
            head_num=layer.tp_q_head_num,
            input_layout="BSND",
            scale=layer.scaling,
            atten_mask=self._get_prefill_mask(forward_batch),
        )
```

### 4.3 NPU内存池实现

```python
# hardware_backend/npu/memory_pool_npu.py
class NPUMHATokenToKVPool(MHATokenToKVPool):
    """NPU专用KV缓存内存池"""

    def __init__(self, ...):
        self.use_fia = get_bool_env_var("ASCEND_USE_FIA", "False")
        super().__init__(...)

    def _create_buffers(self):
        """创建NPU优化的KV缓存缓冲区"""
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            # NPU优化：使用连续内存布局
            # [2, layer_num, page_num, page_size, head_num, head_dim]
            self.kv_buffer = torch.zeros(
                (
                    2,
                    self.layer_num,
                    self.size // self.page_size + 1,
                    self.page_size,
                    self.head_num,
                    self.head_dim,
                ),
                dtype=self.store_dtype,
                device=self.device,
            )

            # FIA格式需要特殊处理
            if self.use_fia:
                self._prepare_fia_buffers()

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        """获取指定层的Key缓存（NPU优化格式）"""
        if self.use_fia:
            # FIA需要NZ格式
            return self.k_buffer[layer_id].view(
                -1, 1, self.head_num, self.head_dim
            )
        return self.kv_buffer[0][layer_id]
```

### 4.4 NPU图执行器

```python
# hardware_backend/npu/graph_runner/npu_graph_runner.py
class NPUGraphRunner:
    """NPU图执行器（类似CUDA Graph）"""

    def __init__(self, model_runner: ModelRunner, max_batch_size: int):
        self.model_runner = model_runner
        self.max_batch_size = max_batch_size
        self.graphs = {}  # batch_size -> captured graph

    def capture(self):
        """捕获NPU计算图"""
        for bs in self.capture_batch_sizes:
            # NPU图捕获
            with torch_npu.npu.graph():
                output = self.model_runner.forward(self._create_dummy_input(bs))
            self.graphs[bs] = ...

    def replay(self, batch_size: int, *args):
        """重放NPU计算图"""
        graph = self.graphs[batch_size]
        # 更新输入缓冲区
        self._update_inputs(*args)
        # 重放图
        graph.replay()
        return self._get_outputs()
```

### 4.5 NPU专用内核 (sgl_kernel_npu)

```python
# NPU专用内核包
# sgl-kernel-npu/attention/sinks_attention.py

from sgl_kernel_npu.attention.sinks_attention import (
    attention_sinks_prefill_triton,
    attention_sinks_triton,
)

def attention_sinks_prefill_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """
    NPU优化的prefill注意力
    使用Triton for NPU实现
    """
    ...
```

---

## 5. CUDA实现对比

### 5.1 CUDA vs NPU 注意力后端对比

| 特性 | CUDA (FlashInfer) | NPU (Ascend) |
|------|-------------------|--------------|
| **核心算子** | `flashinfer.decode.run()` | `torch_npu.npu_fusion_attention()` |
| **内存布局** | Paged KV Cache (灵活) | 连续内存 (优化) |
| **量化支持** | FP8/INT8/INT4 | FP16/BF16优先 |
| **CUDA Graph** | 完整支持 | NPU Graph |
| **流管理** | `torch.cuda.Stream` | `torch_npu.npu.Stream` |

### 5.2 CUDA FlashInfer后端实现

```python
# layers/attention/flashinfer_backend.py
class FlashInferAttnBackend(AttentionBackend):
    """CUDA FlashInfer后端"""

    def __init__(self, model_runner: ModelRunner):
        # 初始化FlashInfer wrapper
        self.decode_wrapper = BatchDecodeWithPagedKVCacheWrapper(
            workspace_buffer,
            kv_layout="NHD",
            dtype=model_runner.kv_cache_dtype,
        )
        self.prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(...)

    def forward_decode(self, q, k, v, layer, forward_batch):
        """CUDA Decode注意力"""
        # 使用FlashInfer优化的decode kernel
        return self.decode_wrapper.run(
            q,
            k_cache=forward_batch.token_to_kv_pool.get_key_buffer(layer.layer_id),
            v_cache=forward_batch.token_to_kv_pool.get_value_buffer(layer.layer_id),
            sm_scale=layer.scaling,
            ...
        )

    def forward_extend(self, q, k, v, layer, forward_batch):
        """CUDA Prefill注意力"""
        # 使用FlashInfer prefill kernel
        return self.prefill_wrapper.run(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            causal=True,
            sm_scale=layer.scaling,
        )
```

### 5.3 内存池对比

| 特性 | CUDA MemoryPool | NPU MemoryPool |
|------|-----------------|----------------|
| **缓冲区布局** | `[size, head_num, head_dim]` per layer | 连续 `[2, layer_num, ...]` |
| **存储优化** | Triton store_cache kernel | torch_npu.index_copy |
| **流并行** | alt_stream写入V | 类似实现 |
| **内存碎片** | ~5% | ~5% |

---

## 6. 性能优化关键点

### 6.1 高频API性能热点

| API | 调用频率 | 性能影响 | 优化方法 |
|-----|---------|---------|---------|
| `flash_attn_with_kvcache` | 每token | 极高 | 使用FlashAttention 3/4 |
| `store_cache` | 每prefill token | 高 | Triton kernel优化 |
| `top_k_top_p_sampling` | 每token | 中 | 融合kernel |
| `torch.matmul` | 每层 | 高 | FP8/INT8量化 |
| `RadixCache.match_prefix` | 每请求 | 中 | 树遍历优化 |

### 6.2 NPU优化建议

```python
# 1. 使用FIA (FlashInfer Ascend) 后端
export ASCEND_USE_FIA=True

# 2. 优化内存布局
# 使用连续内存布局提高传输效率
self.kv_buffer = torch.zeros(
    (2, layer_num, page_num, page_size, head_num, head_dim),
    dtype=dtype,
    device='npu',
)

# 3. 使用NPU Graph减少kernel launch开销
with torch_npu.npu.graph():
    output = model(input)

# 4. 使用alt_stream并行写入KV缓存
with torch_npu.npu.stream(alt_stream):
    v_cache[loc] = v
```

### 6.3 CUDA优化建议

```python
# 1. 使用CUDA Graph
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    output = model(static_input)

# 2. 使用PagedAttention优化内存
block_tables = torch.tensor(...)  # 页表

# 3. 使用Triton kernel优化自定义操作
@triton.jit
def custom_kernel(...):
    ...

# 4. 使用CUDA Stream并行
with torch.cuda.stream(alt_stream):
    v_cache[loc] = v
```

---

## 附录：关键API速查表

### SGLang层

| API | 文件 | 用途 |
|-----|------|------|
| `Scheduler.event_loop_overlap()` | scheduler.py | 主事件循环 |
| `ModelRunner.forward()` | model_runner.py | 模型前向传播 |
| `RadixAttention.forward()` | radix_attention.py | 注意力计算 |
| `AttentionBackend.forward_decode()` | base_attn_backend.py | Decode注意力 |
| `MHATokenToKVPool.set_kv_buffer()` | memory_pool.py | 写入KV缓存 |

### sgl-kernel层

| API | 文件 | 用途 |
|-----|------|------|
| `flash_attn_with_kvcache()` | flash_attn.py | FlashAttention |
| `fp8_scaled_mm()` | gemm.py | FP8矩阵乘法 |
| `top_k_top_p_sampling()` | sampling.py | 采样 |

### PyTorch层

| API | 用途 |
|-----|------|
| `torch.matmul()` | 矩阵乘法 |
| `torch.nn.functional.linear()` | 线性层 |
| `torch.cuda.synchronize()` | CUDA同步 |
| `torch.cuda.Stream()` | CUDA流 |

### torch_npu层

| API | 用途 |
|-----|------|
| `torch_npu.npu_fusion_attention()` | NPU融合注意力 |
| `torch_npu.npu.Stream()` | NPU流 |
| `torch_npu.npu.synchronize()` | NPU同步 |

---

*文档生成时间: 2026-03-19*
*基于 SGLang main 分支最新代码*
