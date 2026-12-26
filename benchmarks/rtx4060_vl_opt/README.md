# Qwen3-VL Multimodal Inference Optimization Benchmark (RTX 4060 8GB)

Self-contained, reproducible benchmark and profiling suite for evaluating **Qwen3-VL-2B-Instruct** multimodal inference optimization across **Vision Encoder + LLM Decode** stages on consumer 8GB VRAM GPUs (NVIDIA RTX 4060, Ada Lovelace `sm_89`).

## Directory Structure

```text
benchmarks/rtx4060_vl_opt/
├── configs/
│   └── testset_manifest.json   # 9-sample standard testset (SHA256 + Apache-2.0 provenance)
├── scripts/
│   └── check_env.py            # One-click hardware/CUDA/Python/testset readiness check
├── src/
│   ├── dataset.py              # Manifest loader, SHA256 verifier, deterministic PyAV video sampler
│   ├── profiler.py             # CUDA Event Vision Encoder profiler, TTFT streamer, VRAM tracker
│   ├── quality.py              # Objective keyword-group accuracy/regression evaluator
│   └── runner_hf.py            # Unified HF Transformers benchmark runner (JSON/CSV/MD logging)
├── tests/
│   └── test_benchmark_core.py  # pytest unit test suite
├── results/                    # Structured JSON/CSV/Markdown summaries
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Environment Setup
```bash
# Using Python 3.10+ with PyTorch CUDA 12.6+
pip install -e ../../qwen-vl-utils
pip install -r requirements.txt
```

### 2. Verify Hardware & Testset
```bash
python benchmarks/rtx4060_vl_opt/scripts/check_env.py \
  --model-path ../artifacts/models/Qwen3-VL-2B-Instruct
```

### 3. Run Unit Tests
```bash
pytest benchmarks/rtx4060_vl_opt/tests -v
```

### 4. Run Native BF16 Baseline
```bash
python benchmarks/rtx4060_vl_opt/src/runner_hf.py \
  --model-path ../artifacts/models/Qwen3-VL-2B-Instruct \
  --run-name baseline_bf16_sdpa \
  --output-dir benchmarks/rtx4060_vl_opt/results/baseline_bf16_sdpa \
  --dtype bf16 \
  --attn-impl sdpa \
  --video-num-frames 8 \
  --max-new-tokens 128 \
  --warmup 1 \
  --repeats 3
```

## Metrics & Measurement Methodology

- **Vision Encoder Latency (`vision_encoder_ms`)**: Exact GPU kernel time of `model.model.visual` recorded via `torch.cuda.Event(enable_timing=True)` forward hooks.
- **TTFT (`ttft_ms`)**: Time from `model.generate()` entry to completion of the first generated token (includes Vision Encoder + LLM Prefill + 1st token sampling), synchronized via `TTFTStreamer` without per-step decode stalls.
- **LLM Prefill (`llm_prefill_ms`)**: `max(0, ttft_ms - vision_encoder_ms)`.
- **Decode Throughput (`decode_tps`) & TPOT (`tpot_ms`)**: Strictly measured over `generated_tokens - 1` autoregressive decode steps (excluding the 1st token attributed to prefill).
- **Peak VRAM**: Separately reports PyTorch allocator peak (`torch.cuda.max_memory_allocated` / `reserved`), whole-GPU NVML polling peak (`20 ms` interval, noting Windows WDDM semantics), and host process RSS.
- **Quality Verification**: Objective multi-alias keyword group matching across all 9 samples (Image Understanding, Document/OCR, Short-Frame Video), alongside preserved raw outputs.
