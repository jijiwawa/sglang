# SGLang 4+1 架构视图与 Ascend NPU 请求链路

本文面向希望快速建立 `sglang` 全局认知、并继续深入源码的开发者。文档聚焦标准 `srt` LLM serving 链路，不展开 diffusion 运行时，也不覆盖 MindSpore 独立实现。

本文回答五个核心问题：

- 一个请求从哪里进入 `sglang`。
- CLI、HTTP/OpenAI 协议层、`srt`、kernel 子项目分别负责什么。
- 主进程与 `TokenizerManager`、`Scheduler`、`Detokenizer` 如何协作。
- Ascend NPU / `torch_npu` 相关逻辑在什么阶段接入。
- 如果想继续读源码，应该从哪些入口文件开始。

## 背景与读者

`sglang` 是一个单仓、多子系统的高性能推理项目。仓库里既有主 Python 运行时，也有独立的 kernel 子项目和 gateway 子项目，因此仅靠目录树很难快速建立“谁负责什么”的整体图景。

适合阅读本文的对象：

- 新加入项目、希望建立全局认知的开发者。
- 需要定位请求链路、性能热点或硬件后端接入点的贡献者。
- 想为 Ascend NPU、`torch_npu`、attention backend 或调度逻辑做改动的工程师。

阅读本文前，建议先知道两个事实：

- Python 包入口在 `python/pyproject.toml`，脚本命令是 `sglang`。
- 标准 LLM 服务主链路在 `python/sglang/srt`，这是仓库最核心的运行时子系统。

## 系统总览

从仓库组织上看，`sglang` 可以分成五层：

1. 接入层：CLI、HTTP/gRPC、OpenAI/Anthropic/Ollama 协议兼容层。
2. 运行时层：`srt`，负责请求编排、tokenization、调度、模型执行、detokenization。
3. 模型与算子层：`models`、`layers`、`jit_kernel`、`sgl-kernel`。
4. 平台与硬件层：CUDA、AMD、Ascend NPU、CPU、TPU 等后端适配。
5. 辅助与生态层：`sgl-model-gateway`、`benchmark`、`examples`、`test/registered`。

关键入口文件：

- `python/sglang/cli/main.py`
- `python/sglang/cli/serve.py`
- `python/sglang/launch_server.py`
- `python/sglang/srt/entrypoints/http_server.py`
- `python/sglang/srt/entrypoints/openai/serving_chat.py`
- `python/sglang/srt/entrypoints/engine.py`

## 4+1 视图

### 1. 逻辑视图

逻辑上，`sglang` 不是“一个 FastAPI 服务加几段模型代码”，而是由协议接入、运行时编排、模型执行和硬件后端共同组成的服务平台。

```{mermaid}
flowchart LR
    User["Client / SDK / CLI"] --> CLI["CLI<br/>sglang"]
    User --> API["HTTP / gRPC API"]

    CLI --> Dispatch["Serve Dispatcher<br/>python/sglang/cli/serve.py"]
    API --> Protocol["Protocol Adapters<br/>OpenAI / Anthropic / Ollama"]

    Dispatch --> SRT["SRT Runtime<br/>python/sglang/srt"]
    Dispatch --> Diffusion["Diffusion Runtime<br/>python/sglang/multimodal_gen"]
    Protocol --> SRT

    SRT --> Managers["Managers<br/>Tokenizer / Scheduler / Detokenizer / Template"]
    SRT --> Models["Models<br/>python/sglang/srt/models"]
    SRT --> Layers["Layers<br/>python/sglang/srt/layers"]
    SRT --> Cache["KV Cache / HiCache / RadixAttention"]
    SRT --> Features["LoRA / Speculative / Disaggregation / Observability"]

    Layers --> JIT["jit_kernel"]
    Layers --> Kernel["sgl-kernel"]

    Gateway["sgl-model-gateway"] --> API
```

职责边界可以简化为：

- `cli` 负责命令入口与模型类型分流。
- `entrypoints` 负责协议适配和服务暴露。
- `managers` 负责请求的生命周期编排。
- `models` 和 `layers` 负责模型语义与执行路径。
- `jit_kernel` 与 `sgl-kernel` 负责更贴近硬件的算子能力。
- `sgl-model-gateway` 位于主服务之前，可选承担路由、治理与分流。

这里最重要的分流点是 `python/sglang/cli/serve.py`：

- `--model-type=auto|llm|diffusion` 决定走标准 LLM runtime 还是 diffusion runtime。
- LLM 默认继续进入 `python/sglang/launch_server.py` 和 `python/sglang/srt/entrypoints/http_server.py`。

### 2. 开发视图

从开发者视角，最值得先掌握的是代码如何分区，而不是先记住某个具体函数。

```{mermaid}
flowchart TD
    Repo["sglang repository"] --> Py["python/sglang"]
    Repo --> Kernel["sgl-kernel"]
    Repo --> Gateway["sgl-model-gateway"]
    Repo --> Test["test/registered"]
    Repo --> Bench["benchmark / examples"]

    Py --> SRT["srt<br/>主运行时"]
    Py --> MM["multimodal_gen<br/>扩散与多模态生成"]
    Py --> JIT["jit_kernel<br/>轻量 JIT kernel"]
    Py --> CLI["cli<br/>命令入口"]

    SRT --> Entry["entrypoints"]
    SRT --> Managers["managers"]
    SRT --> Exec["model_executor"]
    SRT --> Models["models"]
    SRT --> Layers["layers"]
    SRT --> Dist["distributed / disaggregation / eplb"]
    SRT --> Obs["observability"]
```

建议按下面顺序阅读：

1. `python/sglang/cli`
2. `python/sglang/srt/entrypoints`
3. `python/sglang/srt/managers`
4. `python/sglang/srt/model_executor`
5. `python/sglang/srt/models` 与 `python/sglang/srt/layers`
6. `python/sglang/srt/hardware_backend`

几个高价值开发分区：

- `python/sglang/srt`
  - 标准 LLM serving 核心。
- `python/sglang/multimodal_gen`
  - 扩散和生成式多模态运行时，和 `srt` 并列。
- `python/sglang/jit_kernel`
  - 仓内 JIT kernel 能力。
- `sgl-kernel`
  - 独立发布的 kernel 库，主包通过依赖方式使用。
- `sgl-model-gateway`
  - 独立网关子项目，面向生产治理与路由。
- `test/registered`
  - 按功能域、平台和规模组织的注册式测试。

### 3. 进程视图

标准 `srt` 服务不是单进程流水线，而是“主进程 + 子进程”的协同模型。这个设计决定了请求进入后不会直接在 FastAPI 线程里执行模型前向。

```{mermaid}
flowchart LR
    Client["HTTP Client"] --> HTTP["HTTP Server<br/>FastAPI"]
    HTTP --> TM["TokenizerManager<br/>main process"]
    TM -->|IPC / ZMQ| SCH["Scheduler process"]
    SCH --> MR["ModelRunner / ModelExecutor"]
    MR --> ATTN["Attention Backend / Layers / Kernels"]
    SCH -->|tokens / meta| DETOK["Detokenizer process"]
    DETOK -->|IPC / ZMQ| TM
    TM --> HTTP
    HTTP --> Client
```

`python/sglang/srt/entrypoints/http_server.py` 和 `python/sglang/srt/entrypoints/engine.py` 都对这个结构有明确说明：

- 主进程承载 HTTP server、`Engine` 和 `TokenizerManager`。
- `Scheduler` 在独立子进程中执行调度与前向。
- `Detokenizer` 在独立子进程中负责输出 token 的回译。
- 进程间通信通过 IPC + ZMQ 完成。

这也是为什么源码里会同时看到：

- `run_scheduler_process`
- `run_detokenizer_process`
- `_launch_subprocesses`
- `TokenizerManager.generate_request`

它们对应的是请求生命周期不同阶段，而不是同一层中的重复实现。

### 4. 物理视图

在物理部署上，`sglang` 支持从单机单卡到多节点多设备的扩展。这里用 Ascend NPU 为例说明部署轮廓，但同一逻辑也适用于其他硬件后端。

```{mermaid}
flowchart TB
    Client["Client / OpenAI SDK / CLI"] --> Gateway["Optional Gateway<br/>sgl-model-gateway"]
    Gateway --> Server["SGLang API Server"]

    Server --> Main["Main Process<br/>HTTP + TokenizerManager"]
    Main --> S1["Scheduler Proc"]
    Main --> D1["Detokenizer Proc"]

    S1 --> NPU["Ascend NPU Cards"]
    S1 --> Mem["KV Cache / Host Memory / HiCache"]
    S1 --> Dist["TP / DP / EP / PP<br/>Optional distributed resources"]
```

物理层面要点：

- `Client` 可以是 OpenAI SDK、本地 CLI、压测工具或其他服务。
- `sgl-model-gateway` 是可选前置层，不是所有部署都必须使用。
- 标准 server 内部会再拆成主进程与多个运行时子进程。
- `Scheduler` 进程才是真正与硬件资源、模型执行器、KV cache 和并行组交互的核心。

本文的 NPU 专题链路默认假设：

- `device=npu`
- `attention_backend=ascend`
- 标准 `srt` LLM serving
- 不展开 TP/DP/EP/PP 的细节拓扑

### 5. 场景视图

下面用最典型的 OpenAI Chat Completion 请求场景，将前面四个结构视图串起来。

```{mermaid}
sequenceDiagram
    participant C as Client
    participant H as HTTP Server
    participant O as OpenAI Serving
    participant T as TokenizerManager
    participant S as Scheduler
    participant D as Detokenizer

    C->>H: POST /v1/chat/completions
    H->>O: route to serving_chat
    O->>O: convert request to GenerateReqInput
    O->>T: generate_request(adapted_request)
    T->>T: normalize / tokenize / validate lora
    T->>S: send TokenizedGenerateReqInput
    S->>S: create Req and schedule batch
    S->>D: emit output token stream
    D->>T: detokenized text chunks
    T->>O: yield content/meta_info
    O->>H: build OpenAI response or stream chunk
    H->>C: JSON / SSE response
```

这个场景对应的源码入口：

- OpenAI 协议适配：`python/sglang/srt/entrypoints/openai/serving_chat.py`
- 请求进入 `TokenizerManager`：`python/sglang/srt/managers/tokenizer_manager.py`
- 调度落点：`python/sglang/srt/managers/scheduler.py`
- HTTP 服务整体装配：`python/sglang/srt/entrypoints/http_server.py`

## Ascend NPU / torch_npu 请求链路时序图

下面的时序图专门描述标准 LLM serving 在 Ascend NPU 上的请求主链路。图中将“通用 serving 路径”和“NPU 专属接入点”明确分开。

适用范围：

- `device=npu`
- `attention_backend=ascend`
- OpenAI Chat 请求路径
- 标准 `srt` LLM serving

不覆盖：

- diffusion runtime
- MindSpore 专题链路
- TP/DP/EP/PP 的详细并行子拓扑

```{mermaid}
sequenceDiagram
    participant C as Client
    participant H as HTTP Server
    participant O as OpenAI Serving Chat
    participant T as TokenizerManager
    participant S as Scheduler Proc
    participant M as ModelRunner
    participant A as AscendAttnBackend
    participant N as torch_npu / sgl_kernel_npu
    participant D as Detokenizer Proc

    Note over H,S: 服务启动阶段
    H->>H: parse ServerArgs
    alt server_args.device == "npu"
        H->>H: set_default_server_args()
        Note over H: 默认强制 attention_backend / prefill / decode = "ascend"
    end
    H->>T: init_tokenizer_manager()
    H->>S: _launch_subprocesses()
    S->>M: init ModelRunner
    alt NPU backend initialization
        M->>N: init_npu_backend()
        Note over N: load torch_npu and sgl_kernel_npu
    end
    M->>A: create attention backend via attention_registry
    A->>A: select AscendAttnBackend
    M->>M: choose NPUPiecewiseBackend for graph compilation

    Note over C,D: 请求处理阶段
    C->>H: POST /v1/chat/completions
    H->>O: dispatch to serving_chat
    O->>O: _convert_to_internal_request()
    O->>O: build GenerateReqInput
    O->>T: generate_request(adapted_request)
    T->>T: normalize_batch_and_arguments()
    T->>T: tokenize + sampling param normalize
    T->>S: send TokenizedGenerateReqInput
    S->>S: handle_generate_request()
    S->>S: create Req and schedule batch
    S->>M: execute prefill / decode
    M->>A: run attention / model forward
    A->>N: call Ascend kernels via torch_npu / sgl_kernel_npu
    N-->>A: logits / kv / intermediate results
    A-->>M: forward outputs
    M-->>S: token outputs + meta
    S->>D: send token stream
    D-->>T: detokenized text / finish reason
    T-->>O: yield content + meta_info
    O-->>H: build JSON or SSE chunk
    H-->>C: OpenAI-compatible response
```

这条链路中，最值得关注的 NPU 专属接入点有四个：

### 1. `ServerArgs` 归一化阶段

当 `server_args.device == "npu"` 时，`python/sglang/srt/server_args.py` 会调用 `python/sglang/srt/hardware_backend/npu/utils.py` 中的 `set_default_server_args()`，自动设置：

- `attention_backend = "ascend"`
- `prefill_attention_backend = "ascend"`
- `decode_attention_backend = "ascend"`

同时还会根据 NPU 显存容量调整默认的：

- `page_size`
- `chunked_prefill_size`
- `cuda_graph_max_bs`
- `hicache_io_backend`

这一步发生在服务真正开始处理请求之前，属于“硬件相关的参数归一化”。

### 2. `ModelRunner` 初始化阶段

在 `python/sglang/srt/model_executor/model_runner.py` 中，如果运行环境检测为 NPU，会在初始化早期调用 `init_npu_backend()`。这一步完成：

- 加载 `sgl_kernel_npu`
- 加载 `torch_npu`
- 初始化 Ascend NPU 所需的运行时行为

因此，`torch_npu` 并不是在每次请求进入时临时导入，而是在模型执行器初始化阶段接入。

### 3. attention backend 选择阶段

`python/sglang/srt/layers/attention/attention_registry.py` 里注册了 `"ascend"` attention backend。NPU 请求主链路并不会落到 CUDA 的 `flashinfer` / `fa3` / `triton` attention 路径，而是通过 registry 选择 `AscendAttnBackend`。

对应实现位于：

- `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py`

这也是 NPU 链路与其他硬件后端真正分叉的位置之一。

### 4. 图编译后端选择阶段

`python/sglang/srt/compilation/backend.py` 会在 NPU 环境下切换到 `NPUPiecewiseBackend`，而不是默认的 `CUDAPiecewiseBackend`。这说明即使在“图编译/图执行”这一层，NPU 也不是复用 CUDA 路径，而是有自己的专用后端。

## 关键代码入口索引

如果你希望继续顺着源码往下读，建议优先看下面这些文件。

### 命令与服务入口

1. `python/sglang/cli/main.py`
   - CLI 总入口，定义 `serve`、`generate`、`version`。
2. `python/sglang/cli/serve.py`
   - 服务启动分流点，决定进入标准 LLM runtime 还是 diffusion runtime。
3. `python/sglang/launch_server.py`
   - 标准 LLM 服务启动装配点，继续分发到 HTTP、gRPC 或 encode server。

### 运行时主链路

4. `python/sglang/srt/entrypoints/http_server.py`
   - FastAPI 入口与服务装配总线。
5. `python/sglang/srt/entrypoints/openai/serving_chat.py`
   - OpenAI Chat Completion 请求适配层。
6. `python/sglang/srt/entrypoints/engine.py`
   - `Engine` 入口与子进程装配逻辑。
7. `python/sglang/srt/managers/tokenizer_manager.py`
   - 请求规范化、tokenization、向 scheduler 发送请求。
8. `python/sglang/srt/managers/scheduler.py`
   - 请求对象构建、批调度、前向执行组织。

### NPU / 硬件专属入口

9. `python/sglang/srt/server_args.py`
   - 硬件相关参数归一化，NPU 默认参数在这里生效。
10. `python/sglang/srt/model_executor/model_runner.py`
    - 执行器初始化，`init_npu_backend()` 接入点。
11. `python/sglang/srt/hardware_backend/npu/utils.py`
    - NPU 默认参数与后端初始化逻辑。
12. `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py`
    - Ascend attention backend 实现。

### 继续深挖的阅读建议

如果你的目标是：

- 理解请求生命周期：优先读 `serving_chat.py -> tokenizer_manager.py -> scheduler.py`。
- 理解进程模型：优先读 `http_server.py -> engine.py`。
- 理解 NPU 接入：优先读 `server_args.py -> hardware_backend/npu/utils.py -> model_runner.py -> ascend_backend.py`。
- 理解算子执行：继续进入 `python/sglang/srt/layers`、`python/sglang/jit_kernel` 和 `sgl-kernel`。

## 小结

用一句话总结：`sglang` 的标准 LLM serving 可以看成“协议接入层 + 运行时编排层 + 模型执行层 + 硬件后端层”的分层系统，而 Ascend NPU / `torch_npu` 的接入不是局部补丁，而是从参数归一化、backend 选择、执行器初始化到 attention 实现都完整贯穿了主链路。

因此，想理解 NPU 路径时，不要只盯着某个 kernel 文件；更高效的方式是沿着下面这条链路读：

`serve.py -> http_server.py -> serving_chat.py -> tokenizer_manager.py -> scheduler.py -> model_runner.py -> hardware_backend/npu`
