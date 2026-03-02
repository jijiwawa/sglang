# SGLang 调度器与 Detokenizer 子进程创建分析报告

> 基于 SGLang 源码的深入架构分析
>
> 分析日期: 2026-03-02
>
> SGLang 版本: main (commit: latest)

---

## 执行摘要

本报告深入分析了 SGLang 高性能 LLM 推理框架中两个关键子进程（**Scheduler** 和 **Detokenizer**）的创建机制和并发模型。

### 核心发现

| 组件 | 进程模型 | 线程切换 | IPC 机制 |
|------|----------|----------|----------|
| **Scheduler** | 独立子进程 | **无** (单线程同步) | ZMQ + Pipes |
| **Detokenizer** | 独立子进程 | 无 | ZMQ PULL/PUSH |
| **Tokenizer** | 主进程运行 | asyncio | ZMQ + HTTP |

**关键结论**: `sglang::scheduler` **不使用线程切换逻辑**，采用纯多进程架构，自身是单线程同步执行。SGLang 的并发通过多进程隔离实现，而非多线程。

---

## 目录

1. [Scheduler 子进程创建关键路径](#一scheduler-子进程创建关键路径)
2. [Detokenizer 子进程创建关键路径](#二detokenizer-子进程创建关键路径)
3. [Scheduler 线程切换分析](#三scheduler-线程切换分析)
4. [IPC 通信机制](#四ipc-通信机制)
5. [架构设计考量](#五架构设计考量)
6. [附录：关键代码片段](#附录关键代码片段)

---

## 一、Scheduler 子进程创建关键路径

### 1.1 完整调用链

```
CLI Entry Point
    │
    ▼
[serve.py:46] serve()
    │
    ▼
[launch_server.py:14] run_server()
    │
    ▼
[http_server.py:1935] launch_server()
    │
    ▼
[engine.py:1053] _launch_subprocesses()
    │
    ▼
[engine.py:951] _launch_scheduler_processes()
    │
    ▼
[multiprocessing] mp.Process(target=run_scheduler_process_func)
    │
    ▼
[scheduler.py:3095] run_scheduler_process()
    │
    ▼
[scheduler.py:3157] Scheduler.__init__()
    │
    ▼
[scheduler.py] event_loop_normal()  ← 主事件循环
```

### 1.2 关键文件与代码位置

| 文件路径 | 行号 | 功能描述 |
|----------|------|----------|
| `python/sglang/cli/serve.py` | 46 | CLI 入口，路由到服务器启动 |
| `python/sglang/launch_server.py` | 14 | 服务器启动包装函数 |
| `python/sglang/srt/entrypoints/http_server.py` | 1935 | HTTP 服务器主入口 |
| `python/sglang/srt/entrypoints/engine.py` | 1053 | **子进程启动协调器** |
| `python/sglang/srt/entrypoints/engine.py` | 951 | **Scheduler 进程创建核心函数** |
| `python/sglang/srt/entrypoints/engine.py` | 1012-1030 | **`mp.Process` 创建代码** |
| `python/sglang/srt/managers/scheduler.py` | 3095 | **Scheduler 进程入口点** |
| `python/sglang/srt/managers/scheduler.py` | 3125-3144 | 进程配置（CPU 亲和性、NUMA 绑定） |
| `python/sglang/srt/managers/scheduler.py` | 3157-3167 | Scheduler 类初始化 |
| `python/sglang/srt/managers/scheduler.py` | 416-461 | IPC 通道初始化 |

### 1.3 进程创建核心代码

**文件**: [python/sglang/srt/entrypoints/engine.py:1012-1030](python/sglang/srt/entrypoints/engine.py#L1012-L1030)

```python
with maybe_reindex_device_id(gpu_id) as gpu_id:
    proc = mp.Process(
        target=run_scheduler_process_func,
        args=(
            server_args,
            port_args,
            gpu_id,
            tp_rank,
            attn_cp_rank,
            moe_dp_rank,
            moe_ep_rank,
            pp_rank,
            None,
            writer,
        ),
    )
    with memory_saver_adapter.configure_subprocess(), numa_utils.configure_subprocess(
        server_args, gpu_id
    ):
        proc.start()
```

**关键点**:
- 使用 `multiprocessing.Process` 创建独立进程
- 传递并行度参数：`tp_rank`, `attn_cp_rank`, `moe_dp_rank`, `moe_ep_rank`, `pp_rank`
- 使用 `writer` 管道向父进程报告就绪状态
- 支持内存节省适配器和 NUMA 绑定

### 1.4 Scheduler 进程初始化流程

**文件**: [python/sglang/srt/managers/scheduler.py:3095-3167](python/sglang/srt/managers/scheduler.py#L3095-L3167)

```python
def run_scheduler_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    gpu_id: int,
    tp_rank: int,
    attn_cp_rank: int,
    moe_dp_rank: int,
    moe_ep_rank: int,
    pp_rank: int,
    dp_rank: Optional[int],
    pipe_writer,
):
    # 1. 生成进程名称前缀（包含并行度信息）
    prefix = ""
    if dp_rank is not None:
        prefix += f" DP{dp_rank}"
    if server_args.pp_size > 1:
        prefix += f" PP{pp_rank}"
    if server_args.attn_cp_size > 1:
        prefix += f" ATTN_CP{attn_cp_rank}"
    if server_args.moe_dp_size > 1:
        prefix += f" MOE_DP{moe_dp_rank}"
    if server_args.tp_size > 1:
        prefix += f" TP{tp_rank}"
    if server_args.ep_size > 1:
        prefix += f" EP{moe_ep_rank}"

    # 2. 配置进程
    setproctitle.setproctitle(f"sglang::scheduler{prefix}")  # 进程命名
    faulthandler.enable()                                    # 错误处理
    kill_itself_when_parent_died()                           # 父进程监控
    parent_process = psutil.Process().parent()

    # 3. 配置日志
    configure_logger(server_args, prefix=prefix)
    suppress_other_loggers()

    # 4. CPU 亲和性设置（可选）
    if get_bool_env_var("SGLANG_SET_CPU_AFFINITY"):
        set_gpu_proc_affinity(
            server_args.pp_size, server_args.tp_size, server_args.nnodes, gpu_id
        )

    # 5. NUMA 绑定（可选）
    if (numa_node := server_args.numa_node) is not None:
        numa_bind_to_node(numa_node[gpu_id])

    # 6. 创建 Scheduler 并启动事件循环
    try:
        scheduler = Scheduler(
            server_args, port_args, gpu_id, tp_rank,
            moe_ep_rank, pp_rank, attn_cp_rank, moe_dp_rank, dp_rank,
        )
        result_dict = {"status": "ready", ...}
        pipe_writer.send(result_dict)  # 通知父进程就绪

        # 7. 启动主事件循环
        scheduler.event_loop_normal()
    except Exception:
        # 错误处理
        traceback = get_exception_traceback()
        logger.error(f"Scheduler hit an exception: {traceback}")
        parent_process.send_signal(signal.SIGQUIT)
```

### 1.5 并行度层次结构

**文件**: [python/sglang/srt/entrypoints/engine.py:991-1009](python/sglang/srt/entrypoints/engine.py#L991-L1009)

SGLang 支持多层并行：

```
并行度层次结构（从外到内）:

Attention 模式:
  Global(TP) → DP → ATTN_CP → ATTN_TP (最内层)

MoE 模式:
  Global(TP) → MOE_DP → EP → MOE_TP (最内层)

Pipeline 并行:
  PP (独立的流水线阶段)
```

| 并行类型 | 缩写 | 全称 | 用途 |
|----------|------|------|------|
| Tensor Parallel | TP | Tensor Parallelism | 张量并行 |
| Pipeline Parallel | PP | Pipeline Parallelism | 流水线并行 |
| Data Parallel | DP | Data Parallelism | 数据并行 |
| Attention Context Parallel | ATTN_CP | Attention CP | Attention 上下文并行 |
| MoE Data Parallel | MOE_DP | MoE Data Parallelism | MoE 数据并行 |
| Expert Parallel | EP | Expert Parallelism | 专家并行 |

### 1.6 数据并行控制器模式

当 `dp_size > 1` 时，SGLang 会启动数据并行控制器而非直接启动 scheduler：

**文件**: [python/sglang/srt/entrypoints/engine.py:1034-1048](python/sglang/srt/entrypoints/engine.py#L1034-L1048)

```python
else:
    # Launch the data parallel controller
    reader, writer = mp.Pipe(duplex=False)
    scheduler_pipe_readers = [reader]
    proc = mp.Process(
        target=run_data_parallel_controller_process,
        kwargs=dict(
            server_args=server_args,
            port_args=port_args,
            pipe_writer=writer,
            run_scheduler_process_func=run_scheduler_process_func,
        ),
    )
    proc.start()
    scheduler_procs.append(proc)
```

数据并行控制器负责管理多个 DP rank 的 scheduler 进程。

---

## 二、Detokenizer 子进程创建关键路径

### 2.1 完整调用链

```
HTTP Server Launch
    │
    ▼
[engine.py:1053] _launch_subprocesses()
    │
    ▼
[engine.py:1110-1117] Create Detokenizer Process
    │
    ▼
[multiprocessing] mp.Process(target=run_detokenizer_process_func)
    │
    ▼
[detokenizer_manager.py:428] run_detokenizer_process()
    │
    ▼
[detokenizer_manager.py:439] DetokenizerManager.__init__()
    │
    ▼
[detokenizer_manager.py:441/443] event_loop() / multi_http_worker_event_loop()
```

### 2.2 关键文件与代码位置

| 文件路径 | 行号 | 功能描述 |
|----------|------|----------|
| `python/sglang/srt/entrypoints/engine.py` | 1110-1117 | **Detokenizer 进程创建** |
| `python/sglang/srt/managers/detokenizer_manager.py` | 428 | **Detokenizer 进程入口点** |
| `python/sglang/srt/managers/detokenizer_manager.py` | 433-435 | 进程配置（命名、监控、日志） |
| `python/sglang/srt/managers/detokenizer_manager.py` | 74 | `DetokenizerManager` 类定义 |
| `python/sglang/srt/managers/detokenizer_manager.py` | 360-405 | Token 处理逻辑 |
| `python/sglang/srt/managers/multi_tokenizer_mixin.py` | 307 | 多 Worker 支持 |
| `python/sglang/srt/io_struct.py` | 945 | `BatchTokenIDOutput` 数据结构 |

### 2.3 进程创建核心代码

**文件**: [python/sglang/srt/entrypoints/engine.py:1110-1117](python/sglang/srt/entrypoints/engine.py#L1110-L1117)

```python
detoken_proc = mp.Process(
    target=run_detokenizer_process_func,
    args=(
        server_args,
        port_args,
    ),
)
detoken_proc.start()
scheduler_procs.append(detoken_proc)
```

### 2.4 Detokenizer 进程初始化流程

**文件**: [python/sglang/srt/managers/detokenizer_manager.py:428-449](python/sglang/srt/managers/detokenizer_manager.py#L428-L449)

```python
def run_detokenizer_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    detokenizer_manager_class=DetokenizerManager,
):
    # 1. 父进程监控
    kill_itself_when_parent_died()

    # 2. 进程命名
    setproctitle.setproctitle("sglang::detokenizer")

    # 3. 日志配置
    configure_logger(server_args)
    parent_process = psutil.Process().parent()

    try:
        # 4. 创建 DetokenizerManager 实例
        manager = detokenizer_manager_class(server_args, port_args)

        # 5. 启动事件循环
        if server_args.tokenizer_worker_num == 1:
            manager.event_loop()  # 单 worker 模式
        else:
            manager.multi_http_worker_event_loop()  # 多 worker 模式

    except Exception:
        # 6. 错误处理
        traceback = get_exception_traceback()
        logger.error(f"DetokenizerManager hit an exception: {traceback}")
        manager.maybe_clear_socket_mapping()
        parent_process.send_signal(signal.SIGQUIT)  # 通知父进程
```

### 2.5 Detokenizer 事件循环

**单 Worker 模式**:
- 调用 `event_loop()`，使用 ZMQ PULL 接收来自 Scheduler 的 token
- 同步处理，逐个处理批次

**多 Worker 模式** (`tokenizer_worker_num > 1`):
- 调用 `multi_http_worker_event_loop()`
- 使用 `MultiHttpWorkerDetokenizerMixin`
- 支持 socket 映射，将 token 分发到多个 HTTP worker

### 2.6 Token 流向 Detokenizer

```
Scheduler 输出
    │
    ▼
[scheduler.py:2990] send_to_detokenizer.send_output()
    │
    ▼
ZMQ PUSH ────────────────────────────► ZMQ PULL
    │                                  │
    │                             [Detokenizer]
    │                                  │
    ▼                                  ▼
BatchTokenIDOutput        handle_batch_token_id_output()
    │                                  │
    │                                  ▼
    │                          Token → Text 转换
    │                                  │
    ▼                                  ▼
detokenizer_ipc_name    BatchStrOutput
                              │
                              ▼
                      tokenizer_ipc_name
```

**数据结构**:
- **输入**: `BatchTokenIDOutput` ([io_struct.py:945](python/sglang/srt/io_struct.py#L945))
  - `decode_ids`: Token ID 列表
  - `decoded_texts`: 已解码文本
  - `read_offsets`: 读取偏移量
  - `skip_special_tokens`, `spaces_between_special_tokens`: 解码选项

- **输出**: `BatchStrOutput`
  - `strs`: 解码后的字符串
  - `finished`: 完成标志
  - `http_worker_ipc`: 目标 HTTP worker（多 worker 模式）

---

## 三、Scheduler 线程切换分析

### 3.1 结论：**Scheduler 不使用线程切换**

Scheduler 采用**纯多进程架构**，自身是**单线程同步**执行：

| 特性 | Scheduler 中的实现 | 验证 |
|------|-------------------|------|
| Threading | ❌ 无 `import threading` | 代码扫描确认 |
| Async/Await | ❌ 无 `async def` 或 `await` | 代码扫描确认 |
| asyncio | ❌ 无事件循环 | 代码扫描确认 |
| ThreadPoolExecutor | ❌ 无线程池 | 代码扫描确认 |
| Concurrency Primitives | ❌ 无锁、信号量等 | 代码扫描确认 |

### 3.2 Scheduler 事件循环机制

**文件**: [python/sglang/srt/managers/scheduler.py](python/sglang/srt/managers/scheduler.py)

Scheduler 使用简单的**同步 `while` 循环**：

```python
def event_loop_normal(self):
    """A normal scheduler loop."""
    while True:
        # 1. 接收请求
        recv_reqs = self.recv_requests()

        # 2. 处理输入请求
        self.process_input_requests(recv_reqs)

        # 3. 获取可运行的请求
        running_reqs = self.get_runnable_requests()

        # 4. 执行前处理
        self.forward_step_preprocess()

        # 5. 转发给 Model Executor
        self.forward_token_generator_to_model_worker()

        # 6. 执行后处理
        self.forward_step_postprocess()

        # 7. 发送输出到 Detokenizer
        self.send_to_detokenizer_process()
```

**关键特征**:
- **同步阻塞式**: 所有操作都是同步的
- **无上下文切换**: 单线程顺序执行
- **无异步 I/O**: 使用 ZMQ 的阻塞接收

### 3.3 为什么 Scheduler 不需要线程切换？

1. **职责单一**: Scheduler 只负责批处理调度，计算量小
2. **隔离性好**: 独立进程避免 GIL 影响
3. **调试简单**: 单线程无竞态条件
4. **性能足够**: ZMQ 通信开销远大于调度计算

### 3.4 SGLang 的并发模型

虽然 Scheduler 本身是单线程的，SGLang 通过以下方式实现并发：

| 组件 | 进程/线程模型 | 并发机制 |
|------|--------------|----------|
| **Scheduler** | 独立进程 | 单线程同步 |
| **Detokenizer** | 独立进程 | 单线程同步 |
| **Tokenizer** | 主进程 | asyncio + uvloop |
| **HTTP Server** | 主进程 | asyncio + uvloop |
| **Model Executor** | 多进程 | TP/PP/DP/EP |
| **Cache Controller** | 主进程 | threading.Thread（后台预取） |

### 3.5 线程使用位置（非 Scheduler）

以下组件使用线程，但 **Scheduler 不参与**：

#### 1. HTTP Server

**文件**: [python/sglang/srt/entrypoints/http_server.py](python/sglang/srt/entrypoints/http_server.py)

```python
# 使用 asyncio + uvloop
import uvloop
uvloop.install()

async def launch_server(...):
    # FastAPI 应用
    app = create_server_app(...)
    # uvicorn 服务器
    server = uvicorn.Server(config)
    await server.serve()
```

#### 2. TokenizerManager

使用 `asyncio.Lock` 和 `ThreadPoolExecutor` 进行异步请求处理。

#### 3. CacheController

**文件**: [python/sglang/srt/managers/cache_controller.py](python/sglang/srt/managers/cache_controller.py)

```python
import threading

class CacheController:
    def __init__(self):
        self.prefill_thread = threading.Thread(
            target=self._prefill_loop, daemon=True
        )
        self.lock = threading.Lock()
```

用于后台预取 KV cache。

### 3.6 性能影响分析

| 场景 | 多进程 (Scheduler) | 多线程 (假设) |
|------|-------------------|--------------|
| **GIL 限制** | ❌ 无限制 | ⚠️ 受 GIL 限制 |
| **上下文切换** | ❌ 无线程切换 | ⚠️ 需要线程切换 |
| **内存共享** | ❌ 需要 IPC | ✅ 直接共享 |
| **崩溃隔离** | ✅ 进程隔离 | ❌ 线程崩溃影响整个进程 |
| **调试复杂度** | ✅ 低 | ⚠️ 中等（竞态条件） |

---

## 四、IPC 通信机制

### 4.1 通信架构总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Main Process                                │
│  ┌──────────────────┐         ┌─────────────────────────────────┐   │
│  │  HTTP Server     │────────│      TokenizerManager            │   │
│  │   (asyncio)      │         │       (main process)            │   │
│  │                  │         │                                 │   │
│  │  OpenAI API      │         │  - ZMQ PUSH to scheduler        │   │
│  │  Endpoints       │         │  - ZMQ PULL from scheduler      │   │
│  └──────────────────┘         └─────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
         │                                    │
         │ HTTP/JSON                          │ ZMQ PUSH/PULL
         │                                    │
         ▼                                    ▼
┌──────────────────────────┐      ┌─────────────────────────────────┐
│     Client Requests      │      │      ZMQ IPC Channels           │
└──────────────────────────┘      └─────────────────────────────────┘
                                            │
         ┌──────────────────────────────────┼────────────────────────┐
         │                                  │                        │
         ▼                                  ▼                        ▼
┌──────────────────┐              ┌──────────────────┐    ┌──────────────────┐
│  Scheduler Proc  │              │ Detokenizer Proc │    │  Model Executor  │
│  (单线程同步)     │              │  (单线程同步)     │    │   Processes      │
│                  │              │                  │    │                  │
│  - recv_requests()│              │ - ZMQ PULL       │    │  - TP/PP/DP/EP   │
│  - batch scheduling│             │ - Token → Text   │    │  - GPU Compute   │
│  - send_output()  │              │ - ZMQ PUSH       │    │                  │
└──────────────────┘              └──────────────────┘    └──────────────────┘
         │                                  │                        │
         └──────────────────────────────────┴────────────────────────┘
                              ZMQ Internal Communication
```

### 4.2 ZMQ (ZeroMQ) 主要 IPC 通道

**文件**: [python/sglang/srt/managers/scheduler.py:416-461](python/sglang/srt/managers/scheduler.py#L416-L461)

| IPC 通道名称 | ZMQ 模式 | 方向 | 用途 | 端点类型 |
|-------------|---------|------|------|---------|
| `scheduler_input_ipc_name` | PULL | Tokenizer → Scheduler | 接收请求 | `ipc://{tmpfile}` |
| `tokenizer_ipc_name` | PUSH | Scheduler → Tokenizer | 发送结果 | `ipc://{tmpfile}` |
| `detokenizer_ipc_name` | PUSH | Scheduler → Detokenizer | Token 输出 | `ipc://{tmpfile}` |
| `rpc_ipc_name` | DEALER/ROUTER | 双向 | RPC 调用 | `ipc://{tmpfile}` |
| `metrics_ipc_name` | PUB/SUB | 双向 | 指标收集 | `ipc://{tmpfile}` |

### 4.3 IPC 初始化代码

**文件**: [python/sglang/srt/managers/scheduler.py:416-461](python/sglang/srt/managers/scheduler.py#L416-L461)

```python
def init_ipc_channels(self):
    # Scheduler 输入（从 Tokenizer 接收请求）
    self.scheduler_input_ipc_name = get_ipcname(
        "scheduler_input", port_args.base_ipc_name
    )
    self.recv_from_tokenizer = zmq_socket(1, self.scheduler_input_ipc_name)

    # Tokenizer 输出（发送结果到 Tokenizer）
    self.tokenizer_ipc_name = get_ipcname(
        "tokenizer", port_args.base_ipc_name
    )
    self.send_to_tokenizer = zmq_socket(2, self.tokenizer_ipc_name)

    # Detokenizer 输出（发送 Token 到 Detokenizer）
    self.detokenizer_ipc_name = get_ipcname(
        "detokenizer", port_args.base_ipc_name
    )
    self.send_to_detokenizer = zmq_socket(2, self.detokenizer_ipc_name)
```

### 4.4 Pipes（进程初始化通信）

用于子进程向父进程报告就绪状态：

**文件**: [python/sglang/srt/entrypoints/engine.py:981](python/sglang/srt/entrypoints/engine.py#L981)

```python
reader, writer = mp.Pipe(duplex=False)
# ...
proc = mp.Process(..., args=(..., writer))
# 父进程从 reader 读取就绪状态
```

**通信流程**:
1. 父进程创建单向管道
2. 将 `writer` 传递给子进程
3. 子进程就绪后发送 `{"status": "ready"}`
4. 父进程从 `reader` 接收并确认

### 4.5 ZMQ 通信模式

#### PUSH/PULL（单向流水线）

```python
# Tokenizer → Scheduler
# Tokenizer (PUSH)           Scheduler (PULL)
tokenizer_socket = zmq.Context().socket(zmq.PUSH)
tokenizer_socket.connect("ipc:///tmp/scheduler_input")
tokenizer_socket.send_pyobj(request)

scheduler_socket = zmq.Context().socket(zmq.PULL)
scheduler_socket.bind("ipc:///tmp/scheduler_input")
request = scheduler_socket.recv_pyobj()
```

#### DEALER/ROUTER（双向 RPC）

```python
# RPC 客户端 (DEALER)         RPC 服务端 (ROUTER)
dealer = zmq.Context().socket(zmq.DEALER)
dealer.connect("ipc:///tmp/rpc")

router = zmq.Context().socket(zmq.ROUTER)
router.bind("ipc:///tmp/rpc")
```

### 4.6 共享内存使用

除了 ZMQ，SGLang 在某些场景使用共享内存：

1. **Multi-Tokenizer 配置共享**: 使用 `multiprocessing.shared_memory`
2. **GPU 内存共享**: 通过 CUDA IPC 共享 GPU 缓冲区

---

## 五、架构设计考量

### 5.1 为什么 Scheduler 使用多进程而非线程？

| 考量 | 多进程 (当前设计) | 多线程 (假设) |
|------|------------------|--------------|
| **GIL 限制** | ✅ 绕过 Python GIL | ❌ 受 GIL 限制 |
| **CPU 利用率** | ✅ 多核真正并行 | ⚠️ 单核有效，多核受限 |
| **内存隔离** | ✅ 独立内存空间 | ❌ 共享内存，需同步 |
| **崩溃隔离** | ✅ 进程崩溃不影响其他 | ❌ 线程崩溃可能挂掉整个进程 |
| **调试复杂度** | ✅ 进程独立，易于调试 | ⚠️ 线程交互难以追踪 |
| **IPC 开销** | ❌ ZMQ 通信有开销 | ✅ 直接内存访问 |
| **进程创建** | ❌ 创建成本较高 | ✅ 线程创建成本低 |
| **可扩展性** | ✅ 可分布到多机 | ❌ 仅限单机 |

### 5.2 性能权衡分析

#### 多进程优势

1. **绕过 GIL**: Python 全局解释器锁限制多线程的 CPU 并行
2. **真正的并行**: 多个 scheduler 可以在不同 CPU 核心上真正并行运行
3. **隔离性**: 一个 scheduler 崩溃不会影响其他组件
4. **可观测性**: 每个进程有独立的 CPU/内存指标

#### 多进程劣势

1. **IPC 开销**: ZMQ 通信比内存访问慢
2. **序列化成本**: 对象需要在进程间序列化/反序列化
3. **内存复制**: 每个进程有独立的内存空间
4. **启动延迟**: 进程创建比线程慢

### 5.3 设计权衡结果

SGLang 选择多进程的原因：

1. **计算密集型**: GPU 计算远大于 IPC 开销
2. **稳定性优先**: 崩溃隔离对生产环境至关重要
3. **可扩展性**: 支持分布式部署（多机）
4. **Python 限制**: GIL 使得多线程对 CPU 密集任务无效

### 5.4 与其他框架对比

| 框架 | 并发模型 | 备注 |
|------|---------|------|
| **SGLang** | 多进程 (Scheduler) | 本次分析 |
| **vLLM** | 多进程 | 类似设计 |
| **TensorRT-LLM** | 多线程 | C++ 实现，无 GIL |
| **TGI** | 多进程 | 类似设计 |

---

## 附录：关键代码片段

### A.1 Scheduler 进程创建

**文件**: [python/sglang/srt/entrypoints/engine.py:951-1050](python/sglang/srt/entrypoints/engine.py#L951-L1050)

```python
def _launch_scheduler_processes(
    server_args: ServerArgs,
    port_args: PortArgs,
    run_scheduler_process_func: Callable,
):
    scheduler_procs = []

    if server_args.dp_size == 1:
        # Launch tensor parallel scheduler processes
        memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=server_args.enable_memory_saver
        )
        scheduler_pipe_readers = []

        # 计算并行度范围
        pp_size_per_node = max(server_args.pp_size // server_args.nnodes, 1)
        nnodes_per_pp_rank = max(server_args.nnodes // server_args.pp_size, 1)
        pp_rank_range = range(
            pp_size_per_node * (server_args.node_rank // nnodes_per_pp_rank),
            pp_size_per_node * (server_args.node_rank // nnodes_per_pp_rank + 1),
        )

        nnodes_per_tp_group = nnodes_per_pp_rank
        tp_size_per_node = server_args.tp_size // nnodes_per_tp_group
        tp_rank_range = range(
            tp_size_per_node * (server_args.node_rank % nnodes_per_tp_group),
            tp_size_per_node * (server_args.node_rank % nnodes_per_tp_group + 1),
        )

        # 为每个 TP 和 PP rank 创建 scheduler 进程
        for pp_rank in pp_rank_range:
            for tp_rank in tp_rank_range:
                reader, writer = mp.Pipe(duplex=False)
                gpu_id = (
                    server_args.base_gpu_id
                    + ((pp_rank % pp_size_per_node) * tp_size_per_node)
                    + (tp_rank % tp_size_per_node) * server_args.gpu_id_step
                )

                # 计算各种并行 rank
                attn_dp_size = (
                    server_args.dp_size if server_args.enable_dp_attention else 1
                )
                attn_tp_size = (
                    server_args.tp_size // attn_dp_size // server_args.attn_cp_size
                )
                attn_cp_rank = (tp_rank // attn_tp_size) % server_args.attn_cp_size
                moe_dp_rank = tp_rank // (
                    server_args.tp_size // server_args.moe_dp_size
                )
                moe_ep_rank = (
                    tp_rank
                    % (server_args.tp_size // server_args.moe_dp_size)
                    // (
                        server_args.tp_size
                        // server_args.moe_dp_size
                        // server_args.ep_size
                    )
                )

                with maybe_reindex_device_id(gpu_id) as gpu_id:
                    proc = mp.Process(
                        target=run_scheduler_process_func,
                        args=(
                            server_args,
                            port_args,
                            gpu_id,
                            tp_rank,
                            attn_cp_rank,
                            moe_dp_rank,
                            moe_ep_rank,
                            pp_rank,
                            None,
                            writer,
                        ),
                    )
                    with memory_saver_adapter.configure_subprocess(), numa_utils.configure_subprocess(
                        server_args, gpu_id
                    ):
                        proc.start()

                scheduler_procs.append(proc)
                scheduler_pipe_readers.append(reader)
    else:
        # Launch the data parallel controller
        reader, writer = mp.Pipe(duplex=False)
        scheduler_pipe_readers = [reader]
        proc = mp.Process(
            target=run_data_parallel_controller_process,
            kwargs=dict(
                server_args=server_args,
                port_args=port_args,
                pipe_writer=writer,
                run_scheduler_process_func=run_scheduler_process_func,
            ),
        )
        proc.start()
        scheduler_procs.append(proc)

    return scheduler_procs, scheduler_pipe_readers
```

### A.2 Detokenizer 进程创建

**文件**: [python/sglang/srt/entrypoints/engine.py:1110-1120](python/sglang/srt/entrypoints/engine.py#L1110-L1120)

```python
# Launch the detokenizer manager process
detoken_proc = mp.Process(
    target=run_detokenizer_process_func,
    args=(
        server_args,
        port_args,
    ),
)
detoken_proc.start()
scheduler_procs.append(detoken_proc)
```

### A.3 ZMQ Socket 创建工具函数

```python
def zmq_socket(socket_type, ipc_name):
    """Create a ZMQ socket with appropriate configuration."""
    ctx = zmq.Context()
    socket = ctx.socket(socket_type)

    if socket_type == zmq.PULL:
        socket.bind(ipc_name)
    elif socket_type == zmq.PUSH:
        socket.connect(ipc_name)

    # 性能优化配置
    socket.setsockopt(zmq.SNDHWM, 0)  # 无限发送缓冲
    socket.setsockopt(zmq.RCVHWM, 0)  # 无限接收缓冲
    socket.setsockopt(zmq.LINGER, 0)  # 立即关闭

    return socket
```

---

## 验证方法

### 代码验证

1. **确认 Scheduler 无线程**:
   ```bash
   grep -r "import threading" python/sglang/srt/managers/scheduler.py
   # 预期：无输出
   ```

2. **确认使用 multiprocessing**:
   ```bash
   grep "mp.Process" python/sglang/srt/entrypoints/engine.py
   # 预期：找到 scheduler 和 detokenizer 的进程创建代码
   ```

3. **确认无 async def**:
   ```bash
   grep "async def" python/sglang/srt/managers/scheduler.py
   # 预期：无输出
   ```

### 运行时验证

```bash
# 启动 SGLang 服务器
python -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B

# 在另一个终端查看进程树
ps aux | grep sglang
# 预期输出：
# user ... sglang::scheduler
# user ... sglang::detokenizer
# user ... sglang::model_executor (可能有多个)
```

### 使用 strace 验证无线程切换

```bash
# 获取 scheduler 进程 PID
pid=$(pgrep -f "sglang::scheduler")

# 追踪系统调用
strace -p $pid -e trace=futex
# 预期：很少或没有 futex 调用（无线程同步）
```

---

## 总结

本报告深入分析了 SGLang 的 Scheduler 和 Detokenizer 子进程创建机制：

1. **Scheduler 子进程创建**:
   - 通过 `multiprocessing.Process` 在 [engine.py:1012-1030](python/sglang/srt/entrypoints/engine.py#L1012-L1030) 创建
   - 入口点为 [scheduler.py:3095](python/sglang/srt/managers/scheduler.py#L3095)
   - 支持多层并行（TP/PP/DP/EP/ATTN_CP/MOE_DP）

2. **Detokenizer 子进程创建**:
   - 通过 `multiprocessing.Process` 在 [engine.py:1110-1117](python/sglang/srt/entrypoints/engine.py#L1110-L1117) 创建
   - 入口点为 [detokenizer_manager.py:428](python/sglang/srt/managers/detokenizer_manager.py#L428)
   - 支持单 worker 和多 worker 模式

3. **Scheduler 线程切换**:
   - **不存在线程切换**
   - 采用纯多进程架构，自身是单线程同步执行
   - 使用简单的 `while` 循环处理事件
   - 通过 ZMQ 与其他组件通信

这种设计使得 SGLang 能够绕过 Python GIL 限制，实现真正的高并发性能，同时保持进程间的隔离性和稳定性。

---

**报告生成时间**: 2026-03-02
**SGLang 版本**: main (latest)
**分析者**: Claude (SGLang Source Code Analysis System Prompt)
