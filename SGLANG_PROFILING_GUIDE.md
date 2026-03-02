# SGLang Profiling 功能启用指导文档

> **面向 NPU/CPU 优化分析工程师**
>
> 文档版本: 1.0
>
> 日期: 2026-03-02

---

## 目录

1. [Profiling 功能概述](#一profiling-功能概述)
2. [支持的硬件平台](#二支持的硬件平台)
3. [Profiling 功能启用步骤](#三profiling-功能启用步骤)
4. [Trace 文件格式与可视化](#四trace-文件格式与可视化)
5. [NPU 专用配置与优化](#五npu-专用配置与优化)
6. [CPU Profiling 指南](#六cpu-profiling-指南)
7. [实战案例分析](#七实战案例分析)
8. [常见问题与故障排除](#八常见问题与故障排除)

---

## 一、Profiling 功能概述

### 1.1 SGLang Profiling 架构

```
┌─────────────────────────────────────────────────────────────┐
│                    SGLang Profiling 架构                    │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────────┐         ┌──────────────────────────┐ │
│  │  OpenTelemetry   │         │   Torch Profiler         │ │
│  │  Tracing         │         │   (CPU/GPU/NPU)          │ │
│  │                  │         │                          │ │
│  │  - 分布式追踪     │         │  - Chrome Trace 格式     │ │
│  │  - OTLP 协议     │         │  - TensorBoard 格式      │ │
│  │  - Jaeger/Tempo  │         │  - Memory Profiling      │ │
│  └──────────────────┘         └──────────────────────────┘ │
│           │                              │                  │
│           │                              │                  │
│           ▼                              ▼                  │
│  ┌──────────────────────────────────────────────────────┐ │
│  │              ProfileManager (核心调度器)              │ │
│  │                                                        │ │
│  │  - Stage-based Trigger (Prefill/Decode)             │ │
│  │  - Multi-rank Trace Merging                          │ │
│  │  - Activity Profiling (CPU/GPU/NPU/MEM)              │ │
│  └──────────────────────────────────────────────────────┘ │
│           │                              │                  │
│           ▼                              ▼                  │
│  ┌──────────────────┐         ┌──────────────────────────┐ │
│  │   Profiler 后端   │         │    输出文件              │ │
│  │                  │         │                          │ │
│  │  - Torch Profiler│         │  - .trace.json.gz        │ │
│  │  - NPU Profiler  │         │  - .pickle (memory)      │ │
│  │  - CUDA Profiler │         │  - .rpd (ROCm)           │ │
│  │  - ROCm Profiler │         │  - TensorBoard logs      │ │
│  └──────────────────┘         └──────────────────────────┘ │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### 1.2 支持的 Profiling 类型

| Profiling 类型 | 说明 | 输出格式 | 可视化工具 |
|----------------|------|---------|-----------|
| **Torch Profiler** | PyTorch 原生 profiler | Chrome Trace JSON | Chrome Tracing, Perfetto |
| **NPU Profiling** | 华为 NPU 专用 | TensorBoard logs | TensorBoard |
| **CUDA Profiler** | NVIDIA GPU profiler | NVIDIA NSight | NSight Systems |
| **ROCm Profiling** | AMD GPU profiler | .rpd, Chrome Trace | ROCm Profiler, Perfetto |
| **Memory Profiling** | 内存分配追踪 | .pickle | 自定义分析脚本 |
| **OpenTelemetry** | 分布式追踪 | OTLP | Jaeger, Grafana Tempo |

### 1.3 核心源码文件

| 文件路径 | 功能描述 |
|---------|---------|
| [python/sglang/srt/utils/profile_utils.py](python/sglang/srt/utils/profile_utils.py) | 核心 profiling 工具 |
| [python/sglang/srt/utils/profile_merger.py](python/sglang/srt/utils/profile_merger.py) | 多 rank trace 合并 |
| [python/sglang/srt/utils/rpd_utils.py](python/sglang/srt/utils/rpd_utils.py) | ROCm RPD 转换工具 |
| [python/sglang/srt/observability/trace.py](python/sglang/srt/observability/trace.py) | OpenTelemetry 集成 |
| [python/sglang/srt/observability/metrics_collector.py](python/sglang/srt/observability/metrics_collector.py) | Prometheus 指标收集 |

---

## 二、支持的硬件平台

### 2.1 硬件支持矩阵

| 硬件平台 | 支持状态 | Profiling 类型 | 推荐工具 |
|---------|---------|----------------|----------|
| **华为 Ascend NPU** | ✅ 完整支持 | NPU Profiler, Torch Profiler | TensorBoard, Chrome Tracing |
| **NVIDIA GPU** | ✅ 完整支持 | CUDA Profiler, Torch Profiler | NSight Systems, Chrome Tracing |
| **AMD GPU (ROCm)** | ✅ 完整支持 | ROCm Profiler, RPD | ROCm Profiler, Perfetto |
| **CPU (x86_64)** | ✅ 基础支持 | Torch Profiler CPU | Chrome Tracing, Perfetto |
| **CPU (ARM64)** | ✅ 基础支持 | Torch Profiler CPU | Chrome Tracing, Perfetto |

### 2.2 NPU 设备支持详情

**支持的华为 Ascend NPU 型号**:

| NPU 型号 | 显存容量 | Tensor Parallel | 推荐配置 |
|---------|---------|-----------------|---------|
| Ascend 910B4 | ≤32GB | 支持 | `--device npu --tp 1-4` |
| Ascend 910B4_1 | ≤32GB | 支持 | `--device npu --tp 1-4` |
| Ascend 910B1/B2/B3 | ≤64GB | 支持 | `--device npu --tp 1-8` |
| Ascend 910B2C | ≤64GB | 支持 | `--device npu --tp 1-8` |

### 2.3 NPU 专用优化

SGLang 为华为 NPU 提供了以下专用优化：

- **NPUPagedTokenToKVPoolAllocator**: NPU 优化的 KV cache 分配器
- **ACL 格式优化**: ND 和 FRACTAL_NZ 格式自动转换
- **Attention 后端**: "ascend" 专用 attention 实现
- **DeepSeek MLA**: NPU 优化的 MLA attention 模块
- **量化支持**: FP4/FP8/INT4/AWQ/GPTQ

---

## 三、Profiling 功能启用步骤

### 3.1 环境准备

#### 步骤 1: 安装 SGLang

```bash
# 基础安装
pip install "sglang[all]"

# NPU 专用安装
pip install "sglang[all]" torch-npu

# 查看安装
python -c "import sglang; print(sglang.__version__)"
```

#### 步骤 2: 安装 Profiling 依赖

```bash
# OpenTelemetry 支持 (用于分布式追踪)
pip install opentelemetry-api opentelemetry-sdk opentelemetry-exporter-otlp

# NPU Profiling 依赖
pip install torch-npu

# 可视化工具
pip install tensorboard

# Chrome Trace 工具 (可选)
# Chrome 浏览器内置 chrome://tracing，无需安装
```

#### 步骤 3: 验证硬件支持

```bash
# 检查 NPU 可用性
python -c "import torch; import torch_npu; print(f'NPU available: {torch.npu.is_available()}')"

# 检查 NPU 设备信息
python -c "import torch_npu; print(f'NPU count: {torch_npu.device_count()}')"

# 检查 CPU 优化支持
python -c "import torch; print(f'AVX512: {torch.backends.cpu.get_cpu_capability()')}"
```

### 3.2 基础 Profiling 启用

#### 方法 1: 使用环境变量 (推荐)

```bash
# 设置 Profiling 环境变量
export SGLANG_TORCH_PROFILER_DIR=/tmp/sglang_profile
export SGLANG_PROFILE_WITH_STACK=true
export SGLANG_PROFILE_RECORD_SHAPES=true
export SGLANG_PROFILE_V2=true

# 启动 SGLang 服务器
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
    --device npu \
    --tp 1 \
    --host 0.0.0.0 \
    --port 30000
```

#### 方法 2: 使用 OpenTelemetry 追踪

```bash
# 启用 OpenTelemetry tracing
export SGLANG_ENABLE_TRACE=true
export SGLANG_OTLP_TRACES_ENDPOINT=localhost:4317

# 启动 SGLang (会自动发送 trace 到 OTLP collector)
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
    --device npu \
    --enable-trace \
    --otlp-traces-endpoint localhost:4317
```

### 3.3 高级 Profiling 配置

#### 配置 1: 阶段级 Profiling (Prefill/Decode)

```bash
# 启用阶段级 profiling
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
    --device npu \
    --enable-trace \
    --profile-by-stage \
    --profile-num-steps 10 \
    --profile-stages prefill,decode
```

**参数说明**:
- `--profile-by-stage`: 启用基于阶段的 profiling
- `--profile-num-steps`: 每个阶段记录的步数
- `--profile-stages`: 要 profile 的阶段 (prefill/decode)

#### 配置 2: 多 Activity Profiling

```bash
# 同时启用 CPU/GPU/Memory profiling
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
    --device npu \
    --enable-trace \
    --profile-activities CPU,GPU,MEM \
    --profile-num-steps 20
```

**支持的 Activity 类型**:
- `CPU`: CPU 操作 profiling
- `GPU`/`NPU`: 加速器操作 profiling
- `MEM`: 内存分配 profiling
- `CUDA_PROFILER`: CUDA profiler 集成 (GPU)
- `RPD`: ROCm Profile Data (AMD GPU)

#### 配置 3: NPU 专用 Profiling

```bash
# NPU 环境变量配置
export SGLANG_TORCH_PROFILER_DIR=/tmp/npu_profile
export TORCH_NPU_PROFILER_ENABLED=true

# 启动 NPU Profiling
python -m sglang.launch_server \
    --model-path deepseek-ai/DeepSeek-V3 \
    --device npu \
    --tp 4 \
    --enable-trace \
    --profile-by-stage \
    --profile-num-steps 10
```

### 3.4 Trace 文件生成

#### Trace 文件命名规则

```
{profile_id}-TP-{tp_rank}-DP-{dp_rank}-PP-{pp_rank}-EP-{ep_rank}-{stage}.trace.json.gz
```

**示例文件名**:
```
sglang_profile-TP-0-PP-0-prefill.trace.json.gz
sglang_profile-TP-0-PP-0-decode.trace.json.gz
sglang_profile-TP-1-PP-0-prefill.trace.json.gz
```

#### Trace 文件位置

| 环境变量 | 默认值 | 说明 |
|---------|--------|------|
| `SGLANG_TORCH_PROFILER_DIR` | `/tmp` | Torch profiler 输出目录 |
| `SGLANG_TRACE_DIR` | `/tmp` | OpenTelemetry trace 输出目录 |

---

## 四、Trace 文件格式与可视化

### 4.1 Chrome Trace JSON 格式

SGLang 生成的 `.trace.json.gz` 文件使用 Chrome Trace Format，这是 Perfetto 和 Chrome Tracing 支持的标准格式。

#### 文件格式示例

```json
{
  "traceEvents": [
    {
      "cat": "MY_SUBSYSTEM",
      "pid": 4260,
      "tid": 4776,
      "ts": 2168627922668,
      "ph": "B",
      "name": "doSomethingCostly",
      "args": {
        "someParam": "123"
      }
    },
    {
      "cat": "MY_SUBSYSTEM",
      "pid": 4260,
      "tid": 4776,
      "ts": 2168627949908,
      "ph": "E",
      "name": "doSomethingCostly",
      "args": {}
    }
  ]
}
```

**字段说明**:
- `cat`: 事件类别 (如 "kernel", "runtime", "memcpy")
- `pid`: 进程 ID
- `tid`: 线程 ID
- `ts`: 时间戳 (微秒)
- `ph`: 相位 (B=Begin, E=End, X=Complete)
- `name`: 事件名称
- `args`: 额外参数

### 4.2 可视化工具

#### 工具 1: Perfetto UI (推荐)

**优势**:
- 现代化的 Web 界面
- 支持大型 trace 文件
- 强大的过滤和搜索功能
- 跨平台支持

**使用步骤**:

1. 打开 Perfetto UI: https://ui.perfetto.dev
2. 点击 "Open trace file" 或拖拽 `.trace.json.gz` 文件
3. 分析 trace 数据

**常用功能**:
- **时间轴视图**: 查看 CPU/NPU 活动时间线
- ** flame graph**: 查看调用栈和热点
- **切片分析**: 选择特定时间段进行深入分析
- **SQL 查询**: 使用 SQL 查询 trace 数据

#### 工具 2: Chrome Tracing

1. 打开 Chrome 浏览器
2. 访问 `chrome://tracing`
3. 点击 "Load" 加载 trace 文件
4. 分析性能数据

**限制**: 不支持大型 trace 文件 (>500MB)

#### 工具 3: TensorBoard (NPU Profiling)

```bash
# 启动 TensorBoard
tensorboard --logdir /tmp/sglang_profile

# 浏览器访问
# http://localhost:6006
```

**适用场景**: NPU profiling 产生的 TensorBoard 格式日志

#### 工具 4: 多 Rank Trace 合并

对于分布式推理，需要合并多个 rank 的 trace:

```bash
# 合并多 rank trace
python -m sglang.srt.utils.profile_merger \
    --input-dir /tmp/sglang_profile \
    --output-dir /tmp/merged_traces \
    --output-prefix merged
```

### 4.3 Trace 分析要点

#### 查看 CPU vs NPU 活动

在 Perfetto UI 中:

1. **顶部面板**: 查看整体时间线
2. **CPU 轨道**: 显示 CPU 计算任务
3. **NPU 轨道**: 显示 NPU kernel 执行
4. **内存轨道**: 显示内存分配/释放

#### 识别性能瓶颈

| 指标 | 说明 | 优化建议 |
|------|------|---------|
| **High CPU Time** | CPU 计算占比高 | 考虑 kernel fusion 或量化 |
| **NPU Utilization Low** | NPU 利用率低 | 增加 batch size 或优化调度 |
| **Memory Copy** | 内存拷贝频繁 | 优化数据布局或使用 pinned memory |
| **Kernel Overhead** | Kernel 启动开销大 | 考虑 CUDA Graph 或 graph fusion |

---

## 五、NPU 专用配置与优化

### 5.1 NPU Profiling 启用

#### 完整配置脚本

```bash
#!/bin/bash
# npu_profiling_setup.sh

# 1. 设置 Profiling 目录
export SGLANG_TORCH_PROFILER_DIR=/tmp/npu_profile_$(date +%Y%m%d_%H%M%S)
mkdir -p $SGLANG_TORCH_PROFILER_DIR

# 2. NPU Profiler 配置
export TORCH_NPU_PROFILER_ENABLED=true
export TORCH_NPU_PROFILER_DIR=$SGLANG_TORCH_PROFILER_DIR

# 3. SGLang Profiling 配置
export SGLANG_PROFILE_WITH_STACK=true
export SGLANG_PROFILE_RECORD_SHAPES=true
export SGLANG_PROFILE_V2=true

# 4. 启动 SGLang with NPU profiling
python -m sglang.launch_server \
    --model-path deepseek-ai/DeepSeek-V3 \
    --device npu \
    --tp 4 \
    --enable-trace \
    --profile-by-stage \
    --profile-num-steps 10 \
    --profile-activities CPU,NPU,MEM \
    --host 0.0.0.0 \
    --port 30000 \
    2>&1 | tee $SGLANG_TORCH_PROFILER_DIR/server.log

echo "Trace files saved to: $SGLANG_TORCH_PROFILER_DIR"
```

### 5.2 NPU 特定 Activity Profiling

```bash
# NPU Memory profiling
python -m sglang.launch_server \
    --model-path deepseek-ai/DeepSeek-V3 \
    --device npu \
    --enable-trace \
    --profile-activities NPU,MEM \
    --profile-num-steps 10

# NPU Compute profiling
python -m sglang.launch_server \
    --model-path deepseek-ai/DeepSeek-V3 \
    --device npu \
    --enable-trace \
    --profile-activities NPU,CPU \
    --profile-num-steps 10
```

### 5.3 NPU Memory 优化分析

```bash
# 启用 NPU 内存 profiling
export SGLANG_TORCH_PROFILER_DIR=/tmp/npu_memory_profile

python -m sglang.launch_server \
    --model-path deepseek-ai/DeepSeek-V3 \
    --device npu \
    --enable-trace \
    --profile-activities MEM \
    --profile-num-steps 5

# 分析内存 snapshot
python -c "
import pickle
import sys

# Load memory snapshot
with open('/tmp/npu_memory_profile/*memory.pickle', 'rb') as f:
    mem_snapshot = pickle.load(f)

# 分析内存分配
print(f'Memory Usage: {mem_snapshot}')
"
```

### 5.4 NPU Kernel 级 Profiling

```bash
# 使用 NPU device info 获取详细信息
python -c "
import torch
import torch_npu

# 检查 NPU 设备
device_count = torch_npu.device_count()
for i in range(device_count):
    props = torch_npu.get_device_properties(i)
    print(f'NPU {i}:')
    print(f'  Name: {props.name}')
    print(f'  Total Memory: {props.total_memory / 1e9:.2f} GB')
    print(f'  Capability: {props.major}.{props.minor}')
"
```

### 5.5 NPU Multi-Rank Profiling

```bash
# 多 NPU Tensor Parallel 配置
export SGLANG_TORCH_PROFILER_DIR=/tmp/npu_tp4_profile

python -m sglang.launch_server \
    --model-path deepseek-ai/DeepSeek-V3 \
    --device npu \
    --tp 4 \
    --enable-trace \
    --profile-by-stage \
    --profile-num-steps 10 \
    --profile-activities CPU,NPU,MEM

# 合并多 rank trace
python -m sglang.srt.utils.profile_merger \
    --input-dir $SGLANG_TORCH_PROFILER_DIR \
    --output-dir /tmp/merged_tp4 \
    --output-prefix tp4_merged
```

---

## 六、CPU Profiling 指南

### 6.1 CPU 模式启用

```bash
# 启用 CPU 模式
export SGLANG_USE_CPU_ENGINE=1

# CPU Profiling 配置
export SGLANG_TORCH_PROFILER_DIR=/tmp/cpu_profile

python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
    --device cpu \
    --enable-trace \
    --profile-activities CPU \
    --profile-num-steps 10
```

**注意**: CPU 模式性能较低，主要用于调试和开发。

### 6.2 CPU 优化检测

```bash
# 检测 CPU 优化支持
python -c "
import torch
import torch.backends

# 检查 CPU 能力
capability = torch.backends.cpu.get_cpu_capability()
print(f'CPU Capability: {capability}')

# 检查 AVX512 支持
has_avx512 = torch.cpu.has_avx512
print(f'AVX512 Support: {has_avx512}')

# 检查 AMX 支持 (Intel)
try:
    has_amx = torch.cpu.has_amx
    print(f'AMX Support: {has_amx}')
except:
    print('AMX Support: Not available')
"
```

### 6.3 CPU 性能分析

```bash
# CPU Profiling with detailed stack traces
export SGLANG_PROFILE_WITH_STACK=true
export SGLANG_PROFILE_RECORD_SHAPES=true

python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
    --device cpu \
    --enable-trace \
    --profile-by-stage \
    --profile-num-steps 20 \
    --profile-activities CPU
```

### 6.4 CPU Flame Graph 生成

```python
# generate_cpu_flamegraph.py
import json
import gzip

# 读取 Chrome trace 文件
with gzip.open('/tmp/cpu_profile/*.trace.json.gz', 'rt') as f:
    trace_data = json.load(f)

# 分析 CPU events
cpu_events = [e for e in trace_data['traceEvents'] if 'cpu' in e.get('cat', '').lower()]

# 生成 flame graph 数据
flamegraph_data = []
for event in cpu_events:
    flamegraph_data.append({
        'name': event['name'],
        'value': event.get('dur', 0) / 1000,  # 转换为毫秒
        'category': event.get('cat', 'unknown')
    })

# 输出 flamegraph JSON
with open('/tmp/cpu_flamegraph.json', 'w') as f:
    json.dump(flamegraph_data, f, indent=2)

print("Flame graph data saved to: /tmp/cpu_flamegraph.json")
```

---

## 七、实战案例分析

### 7.1 案例 1: NPU 性能瓶颈分析

**场景**: DeepSeek-V3 在 Ascend 910B4 上推理性能不佳

**步骤 1: 启用 Profiling**

```bash
# 启用 NPU profiling
export SGLANG_TORCH_PROFILER_DIR=/tmp/deepseek_profile

python -m sglang.launch_server \
    --model-path deepseek-ai/DeepSeek-V3 \
    --device npu \
    --tp 4 \
    --enable-trace \
    --profile-by-stage \
    --profile-num-steps 10 \
    --profile-activities CPU,NPU,MEM
```

**步骤 2: 生成 Trace 文件**

```bash
# 发送测试请求
curl -X POST http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-ai/DeepSeek-V3",
    "messages": [{"role": "user", "content": "你好，请介绍一下你自己"}],
    "max_tokens": 100
  }'
```

**步骤 3: 分析 Trace 文件**

在 Perfetto UI 中打开 trace 文件:

1. **观察 NPU 利用率**: 如果 NPU 轨道有大量空闲，说明计算不是瓶颈
2. **检查 Memory Copy**: 如果有频繁的 H2D/D2H 拷贝，考虑优化数据传输
3. **分析 Kernel 执行时间**: 找出执行时间最长的 kernel

**步骤 4: 优化建议**

| 瓶颈类型 | 优化方案 |
|---------|---------|
| NPU 利用率低 | 增加 batch size 或使用更激进的调度策略 |
| Memory Copy 频繁 | 使用 pinned memory 或优化数据布局 |
| Kernel 执行时间长 | 考虑 kernel fusion 或使用优化后的 kernel |

### 7.2 案例 2: 分布式推理性能分析

**场景**: 4 卡 NPU Tensor Parallel 性能不如预期

**步骤 1: 启用 Multi-Rank Profiling**

```bash
export SGLANG_TORCH_PROFILER_DIR=/tmp/tp4_profile

python -m sglang.launch_server \
    --model-path deepseek-ai/DeepSeek-V3 \
    --device npu \
    --tp 4 \
    --enable-trace \
    --profile-by-stage \
    --profile-num-steps 10 \
    --profile-activities CPU,NPU,MEM
```

**步骤 2: 合并多 Rank Trace**

```bash
python -m sglang.srt.utils.profile_merger \
    --input-dir /tmp/tp4_profile \
    --output-dir /tmp/merged_tp4 \
    --output-prefix tp4_merged
```

**步骤 3: 分析通信开销**

在 Perfetto UI 中:

1. 查看 **collectiveKernel** 事件 (如 all-gather, all-reduce)
2. 比较不同 rank 的通信时间
3. 识别通信热点

**步骤 4: 优化建议**

| 问题 | 优化方案 |
|------|---------|
| 通信时间占比高 | 减少 TP size 或使用 gradient checkpointing |
| Load Imbalance | 调整数据分片策略或使用动态负载均衡 |
| 跨节点通信慢 | 检查网络带宽或使用更高效的通信后端 |

### 7.3 案例 3: 内存优化分析

**场景**: OOM (Out of Memory) 错误排查

**步骤 1: 启用 Memory Profiling**

```bash
export SGLANG_TORCH_PROFILER_DIR=/tmp/memory_profile

python -m sglang.launch_server \
    --model-path deepseek-ai/DeepSeek-V3 \
    --device npu \
    --tp 2 \
    --enable-trace \
    --profile-activities MEM \
    --profile-num-steps 5
```

**步骤 2: 分析内存分配**

```python
# 分析 memory pickle 文件
import pickle
import glob

# 查找最新的 memory snapshot
files = glob.glob('/tmp/memory_profile/*memory.pickle')
if files:
    with open(files[-1], 'rb') as f:
        mem_snapshot = pickle.load(f)

    # 分析内存分配
    print(f"Total Allocations: {len(mem_snapshot)}")
    print(f"Peak Memory: {max(m['size'] for m in mem_snapshot) / 1e9:.2f} GB")
```

**步骤 3: 优化建议**

| 问题 | 优化方案 |
|------|---------|
| KV Cache 占用大 | 减少 chunked prefill size 或使用 RadixAttention |
| 模型权重占用大 | 使用量化 (INT4/FP8) |
| 激活值占用大 | 减少 TP size 或使用 activation checkpointing |

---

## 八、常见问题与故障排除

### 8.1 Profiling 相关问题

#### 问题 1: Trace 文件未生成

**症状**: 设置了 profiling 但找不到 trace 文件

**排查步骤**:

```bash
# 1. 检查环境变量
echo $SGLANG_TORCH_PROFILER_DIR

# 2. 检查目录权限
ls -ld /tmp/sglang_profile

# 3. 检查日志
grep -i "profil" /tmp/sglang_profile/server.log
```

**解决方案**:

```bash
# 确保目录存在且可写
mkdir -p /tmp/sglang_profile
chmod 777 /tmp/sglang_profile

# 重新启动
export SGLANG_TORCH_PROFILER_DIR=/tmp/sglang_profile
python -m sglang.launch_server ...
```

#### 问题 2: Trace 文件过大

**症状**: `.trace.json.gz` 文件超过 1GB

**解决方案**:

```bash
# 1. 减少 profile 步数
--profile-num-steps 5  # 从 10 减少到 5

# 2. 禁用 stack traces
export SGLANG_PROFILE_WITH_STACK=false

# 3. 禁用 shape 记录
export SGLANG_PROFILE_RECORD_SHAPES=false

# 4. 仅 profile 特定阶段
--profile-stages prefill  # 只 profile prefill
```

#### 问题 3: Perfetto UI 无法打开文件

**症状**: 在 Perfetto UI 中加载文件失败

**解决方案**:

1. **检查文件格式**: 确保是 `.trace.json.gz` 或 `.json` 格式
2. **文件大小**: 如果文件 >500MB，考虑拆分
3. **浏览器兼容性**: 使用 Chrome 或 Edge

```bash
# 拆分大型 trace 文件
python -c "
import json
import gzip

# 读取 trace
with gzip.open('large_trace.trace.json.gz', 'rt') as f:
    trace = json.load(f)

# 拆分为多个文件
chunk_size = 100000
for i in range(0, len(trace['traceEvents']), chunk_size):
    chunk = {
        'traceEvents': trace['traceEvents'][i:i+chunk_size],
        'displayTimeUnit': 'ns'
    }
    with gzip.open(f'trace_part_{i//chunk_size}.trace.json.gz', 'wt') as f:
        json.dump(chunk, f)
"
```

### 8.2 NPU 相关问题

#### 问题 1: NPU 设备未检测到

**症状**: `torch.npu.is_available()` 返回 False

**排查步骤**:

```bash
# 1. 检查 NPU 驱动
npu-smi info

# 2. 检查 torch-npu 安装
python -c "import torch_npu; print(torch_npu.__version__)"

# 3. 检查设备权限
ls -l /dev/davinci*
```

**解决方案**:

```bash
# 重新安装 torch-npu
pip uninstall torch-npu
pip install torch-npu

# 添加设备权限
sudo chmod 666 /dev/davinci*
```

#### 问题 2: NPU Profiling 无输出

**症状**: NPU profiling 启用但没有 TensorBoard 日志

**解决方案**:

```bash
# 确保启用了 torch_npu profiler
export TORCH_NPU_PROFILER_ENABLED=true
export TORCH_NPU_PROFILER_DIR=/tmp/npu_profile

# 启动服务器
python -m sglang.launch_server \
    --device npu \
    --enable-trace \
    --profile-activities NPU

# 检查日志文件
ls -la /tmp/npu_profile/
```

### 8.3 性能相关问题

#### 问题 1: Profiling 导致性能下降

**症状**: 启用 profiling 后推理速度明显变慢

**解决方案**:

```bash
# 1. 减少 profiling 开销
export SGLANG_PROFILE_WITH_STACK=false
export SGLANG_PROFILE_RECORD_SHAPES=false

# 2. 减少 profile 频率
--profile-num-steps 3  # 只 profile 前 3 步

# 3. 使用采样而非全量 profiling
export SGLANG_PROFILE_SAMPLE_RATE=0.1  # 采样 10%
```

#### 问题 2: Trace 分析结果不直观

**症状**: Perfetto UI 中数据难以理解

**建议**:

1. **使用过滤器**: 只显示特定进程或线程
2. **时间切片**: 选择特定时间段深入分析
3. **SQL 查询**: 使用 SQL 查询特定事件

```sql
-- Perfetto UI SQL 查询示例
SELECT
    name,
    SUM(dur) as total_duration,
    COUNT(*) as count
FROM slice
WHERE cat = 'kernel'
GROUP BY name
ORDER BY total_duration DESC
LIMIT 10
```

---

## 九、快速参考

### 9.1 常用命令速查

```bash
# 基础 Profiling 启动
export SGLANG_TORCH_PROFILER_DIR=/tmp/profile
python -m sglang.launch_server \
    --model-path <model_path> \
    --device npu \
    --enable-trace

# NPU 完整 Profiling
export SGLANG_PROFILE_WITH_STACK=true
export SGLANG_PROFILE_RECORD_SHAPES=true
python -m sglang.launch_server \
    --model-path <model_path> \
    --device npu \
    --enable-trace \
    --profile-by-stage \
    --profile-num-steps 10 \
    --profile-activities CPU,NPU,MEM

# 合并多 Rank Trace
python -m sglang.srt.utils.profile_merger \
    --input-dir /tmp/profile \
    --output-dir /tmp/merged \
    --output-prefix merged

# TensorBoard 查看 NPU Profiling
tensorboard --logdir /tmp/npu_profile
```

### 9.2 环境变量速查

| 环境变量 | 默认值 | 说明 |
|---------|--------|------|
| `SGLANG_TORCH_PROFILER_DIR` | `/tmp` | Profiler 输出目录 |
| `SGLANG_PROFILE_WITH_STACK` | `true` | 是否记录调用栈 |
| `SGLANG_PROFILE_RECORD_SHAPES` | `true` | 是否记录 tensor 形状 |
| `SGLANG_PROFILE_V2` | `false` | 是否使用 V2 profiling 系统 |
| `SGLANG_USE_CPU_ENGINE` | `0` | 是否启用 CPU 模式 |
| `TORCH_NPU_PROFILER_ENABLED` | `false` | 是否启用 NPU profiler |
| `SGLANG_ENABLE_TRACE` | `false` | 是否启用 OpenTelemetry tracing |
| `SGLANG_OTLP_TRACES_ENDPOINT` | `localhost:4317` | OTLP collector 地址 |

### 9.3 CLI 参数速查

| 参数 | 说明 |
|------|------|
| `--enable-trace` | 启用 profiling |
| `--otlp-traces-endpoint` | OTLP collector 地址 |
| `--profile-by-stage` | 启用阶段级 profiling |
| `--profile-num-steps` | 每个 stage 记录的步数 |
| `--profile-stages` | 要 profile 的 stage (prefill/decode) |
| `--profile-activities` | Activity 类型 (CPU/GPU/NPU/MEM) |
| `--enable-profile-cuda-graph` | 启用 CUDA graph profiling |

---

## 十、附录

### 附录 A: 源码文件索引

| 文件路径 | 功能描述 |
|---------|---------|
| [python/sglang/srt/utils/profile_utils.py](python/sglang/srt/utils/profile_utils.py) | ProfileManager 核心实现 |
| [python/sglang/srt/utils/profile_merger.py](python/sglang/srt/utils/profile_merger.py) | 多 rank trace 合并 |
| [python/sglang/srt/utils/rpd_utils.py](python/sglang/srt/utils/rpd_utils.py) | ROCm RPD 转换 |
| [python/sglang/srt/observability/trace.py](python/sglang/srt/observability/trace.py) | OpenTelemetry 集成 |
| [python/sglang/srt/hardware_backend/npu/](python/sglang/srt/hardware_backend/npu/) | NPU 硬件后端 |
| [python/sglang/srt/server_args.py](python/sglang/srt/server_args.py) | CLI 参数定义 |

### 附录 B: 性能分析检查清单

**Profiling 启用**:
- [ ] 设置 `SGLANG_TORCH_PROFILER_DIR`
- [ ] 启用 `--enable-trace`
- [ ] 配置 `--profile-activities`
- [ ] 设置 `--profile-num-steps`

**Trace 文件生成**:
- [ ] 检查输出目录权限
- [ ] 验证 trace 文件已生成
- [ ] 确认文件格式正确

**NPU 专用**:
- [ ] 验证 NPU 设备可用
- [ ] 启用 NPU profiler
- [ ] 检查 NPU 内存使用

**Trace 分析**:
- [ ] 使用 Perfetto UI 打开 trace
- [ ] 检查 CPU/NPU 利用率
- [ ] 识别性能瓶颈
- [ ] 制定优化方案

### 附录 C: 参考资源

**官方文档**:
- [SGLang 官方文档](https://docs.sglang.io/)
- [SGLang GitHub](https://github.com/sgl-project/sglang)

**可视化工具**:
- [Perfetto UI](https://ui.perfetto.dev)
- [Chrome Tracing](chrome://tracing)
- [TensorBoard](https://www.tensorflow.org/tensorboard)

**相关工具**:
- [OpenTelemetry](https://opentelemetry.io/)
- [ROCm Profiler](https://github.com/ROCm/rocprofiler)
- [华为 NPU 文档](https://www.hiascend.com/document)

---

**文档生成**: 2026-03-02
**SGLang 版本**: main (latest)
**目标读者**: NPU/CPU 优化分析工程师

---

## Sources:
- [SGLang Documentation](https://docs.sglang.io/)
- [Perfetto UI](https://ui.perfetto.dev)
- [ROCm Profiler Documentation](https://github.com/ROCm/rocprofiler)
- [OpenTelemetry Standards](https://opentelemetry.io/)
- [华为 Ascend NPU 文档](https://www.hiascend.com/document)
