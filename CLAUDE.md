# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SGLang is a high-performance serving framework for large language models and multimodal models. It provides efficient inference with features like RadixAttention (prefix caching), zero-overhead CPU scheduler, prefill-decode disaggregation, speculative decoding, tensor/pipeline/expert parallelism, and quantization support.

## Build and Install

```bash
# Install from source (GPU version)
pip install -e python/

# Install with development dependencies
pip install -e "python/[dev]"

# Install sgl-kernel from source (requires CMake >=3.31)
cd sgl-kernel && make build
```

## Testing

SGLang uses Python's built-in `unittest` framework and pytest.

```bash
# Run a single test file
cd test/srt && python3 test_embed_interpolate_unittest.py

# Run a specific test
python3 -m unittest test_srt_endpoint.TestSRTEndpoint.test_simple_decode

# Run a test suite (per-commit tests)
python3 test/run_suite.py --hw cuda --suite stage-b-test-small-1-gpu

# Run nightly tests
python3 test/run_suite.py --hw cuda --suite nightly-1-gpu --nightly
```

### CI Test Registration

Tests in `test/registered/` use a registry-based CI system. Add decorators at module level:

```python
from sglang.test.ci.ci_register import register_cuda_ci, register_amd_ci

# Per-commit test on 5090 (preferred for most 1-GPU tests)
register_cuda_ci(est_time=80, suite="stage-b-test-small-1-gpu")

# Per-commit test on H100 (for large models or 5090-incompatible features)
register_cuda_ci(est_time=120, suite="stage-b-test-large-1-gpu")

# 2-GPU test
register_cuda_ci(est_time=200, suite="stage-b-test-large-2-gpu")

# Nightly-only test
register_cuda_ci(est_time=200, suite="nightly-1-gpu", nightly=True)
```

### Test Writing Guidelines

- Use `CustomTestCase` from `sglang.test.test_utils` as base class
- Use `popen_launch_server()` to start servers; clean up with `kill_process_tree()`
- Reuse servers across test cases to reduce overhead
- Use smaller models (e.g., `DEFAULT_SMALL_MODEL_NAME_FOR_TEST = "meta-llama/Llama-3.2-1B-Instruct"`)
- Add `unittest.main()` at file end for unittest, `sys.exit(pytest.main([__file__]))` for pytest

## Linting and Formatting

Pre-commit hooks enforce code style:
```bash
# Run all pre-commit checks
pre-commit run --all-files

# Individual tools
black .              # Python formatting
isort .              # Import sorting
ruff check --fix     # Linting (F401, F821)
clang-format         # C++/CUDA formatting
```

## Code Architecture

### Core Components (`python/sglang/`)

| Directory | Purpose |
|-----------|---------|
| `srt/` | **SGLang Runtime** - Backend engine for model serving |
| `srt/models/` | Model implementations (160+ models: Llama, Qwen, DeepSeek, etc.) |
| `srt/layers/` | Neural network layers (attention, MoE, quantization) |
| `srt/managers/` | Scheduler, tokenizer manager, cache controller |
| `srt/entrypoints/` | HTTP/gRPC servers, OpenAI-compatible API |
| `srt/mem_cache/` | KV cache with RadixAttention |
| `lang/` | Frontend language for structured generation |
| `jit_kernel/` | Lightweight JIT-compiled CUDA kernels (Triton, CUTLASS DSL) |
| `test/` | Test utilities and CI registration helpers |

### sgl-kernel/ (AOT CUDA/C++ Kernels)

Separate package (`sgl-kernel`) containing pre-compiled kernels:
- `csrc/` - CUDA/C++ implementations
- `python/sgl_kernel/` - Python bindings
- `tests/` - pytest tests for kernels
- `benchmark/` - Triton benchmarks

### Key Runtime Flow

1. **HTTP Server** (`srt/entrypoints/http_server.py`) receives requests
2. **Tokenizer Manager** (`srt/managers/tokenizer_manager.py`) queues and preprocesses
3. **Scheduler** (`srt/managers/scheduler.py`) batches requests, manages KV cache
4. **Model Executor** (`srt/model_executor/`) runs forward passes
5. **Detokenizer Manager** (`srt/managers/detokenizer_manager.py`) converts tokens to text

### Adding New Models

Model files go in `python/sglang/srt/models/`. Each model:
1. Inherits from base classes in `srt/models/`
2. Registers via `@register_model("model-name")` decorator
3. Implements forward pass and weight loading

### Adding CUDA Kernels

Two options:

**Lightweight JIT kernels** (`python/sglang/jit_kernel/`):
- Use Triton or CUTLASS DSL
- Compiled at runtime
- For smaller, frequently-changing kernels

**Heavyweight AOT kernels** (`sgl-kernel/`):
1. Implement in `sgl-kernel/csrc/`
2. Declare in `sgl-kernel/include/sgl_kernel_ops.h`
3. Bind in `sgl-kernel/csrc/common_extension.cc`
4. Update `CMakeLists.txt`
5. Expose Python API in `sgl-kernel/python/sgl_kernel/`
6. Add tests in `sgl-kernel/tests/`

## Server Launch

```bash
# Using CLI (recommended)
sglang serve --model-path meta-llama/Llama-3.2-1B-Instruct

# Or legacy entrypoint
python -m sglang.launch_server --model-path <model> [options]
```

Key server arguments (see `srt/server_args.py`):
- `--tp`, `--dp`, `--ep` - Tensor/data/expert parallelism
- `--mem-fraction-static` - GPU memory fraction for model weights
- `--chunked-prefill-size` - Chunk size for prefill
- `--enable-prefix-caching` - Enable RadixAttention

## Default Test Models

From `python/sglang/test/test_utils.py`:
- `DEFAULT_SMALL_MODEL_NAME_FOR_TEST` = "meta-llama/Llama-3.2-1B-Instruct"
- `DEFAULT_MODEL_NAME_FOR_TEST` = "meta-llama/Llama-3.1-8B-Instruct"
- `DEFAULT_MLA_MODEL_NAME_FOR_TEST` = "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct"

## CI Workflow

Tests run in stages:
- **Stage A**: Fast unit tests, no GPU required
- **Stage B**: Per-commit GPU tests (1-2 GPUs)
- **Stage C**: Large-scale tests (4-8 GPUs)

Hardware-specific suites exist for CUDA (5090/H100/H200/B200), AMD (MI300/MI35x), and NPU.
