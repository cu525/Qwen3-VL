# Qwen3-VL Multimodal Inference Optimization Benchmark (RTX 4060 8GB)

Self-contained, reproducible benchmark, ablation, and plotting suite for optimizing **Qwen3-VL-2B-Instruct** multimodal inference across **Vision Encoder + LLM Prefill + Autoregressive Decode** on consumer 8GB VRAM GPUs (**NVIDIA RTX 4060 Laptop GPU**, Ada Lovelace `sm_89`).

- **Upstream Repository**: `https://github.com/QwenLM/Qwen3-VL` (Apache-2.0, pinned commit `9658872`)
- **Upstream PR Submitted**: `https://github.com/QwenLM/Qwen3-VL/pull/2164` (`fix(web_demo): load HF model with dtype='auto' to avoid FP32 OOM`)
- **Companion Materials Repository**: `https://github.com/cu525/Qwen3-VL-materials`

---

## Directory Structure

```text
benchmarks/rtx4060_vl_opt/
├── configs/
│   ├── testset_manifest.json   # 9-sample standard testset (SHA256 + Apache-2.0 provenance)
│   └── experiments.yaml        # Declarative matrix covering Baseline + Stages 3.1–3.4
├── scripts/
│   ├── check_env.py            # One-click hardware/CUDA/Python/VRAM/testset check
│   ├── run_matrix.py           # One-click parameterized matrix orchestrator (--dry-run / --stage)
│   └── plot_results.py         # Data-driven 300-DPI chart & master CSV/MD table generator
├── src/
│   ├── dataset.py              # Manifest loader, SHA256 verifier, deterministic PyAV video sampler
│   ├── profiler.py             # CUDA Event Vision Encoder hook, TTFTStreamer, 3-tier VRAM tracker
│   ├── quality.py              # Multi-alias objective keyword accuracy/regression evaluator
│   ├── runner_hf.py            # Unified HF Transformers runner (BF16/FP16/FP8/INT8/NF4, SDPA/Eager)
│   ├── runner_batch_hf.py      # Left-padded multi-image batching runner (bs=1, 2, 4)
│   └── runner_llamacpp.py      # Unified real-request llama.cpp CUDA server runner (Q8_0/Q4_K_M)
├── tests/
│   └── test_benchmark_core.py  # pytest unit test suite (11 tests)
├── results/                    # Structured JSON/CSV/Markdown logs & auto-generated figures/
├── requirements.txt
└── README.md
```

---

## Quick Start & One-Click Reproduction

### 1. Environment Setup
```bash
# Python 3.10+ with PyTorch CUDA 12.6+ (tested on PyTorch 2.14.0+cu126, transformers 5.20.2)
pip install -e ../../qwen-vl-utils
pip install -r benchmarks/rtx4060_vl_opt/requirements.txt
# Optional for Stage 3.2 quantization:
pip install bitsandbytes torchao
```

### 2. Verify Hardware, CUDA, Model & Testset
```bash
python benchmarks/rtx4060_vl_opt/scripts/check_env.py \
  --model-path ../artifacts/models/Qwen3-VL-2B-Instruct
```

### 3. Run Unit Tests
```bash
pytest benchmarks/rtx4060_vl_opt/tests -v
```

### 4. Reproduce Any Stage or Full Matrix
```bash
# Preview all 19 experiment commands without running
python benchmarks/rtx4060_vl_opt/scripts/run_matrix.py --stage all --dry-run

# Reproduce Stage 2 BF16 native baseline
python benchmarks/rtx4060_vl_opt/scripts/run_matrix.py --stage baseline

# Reproduce individual optimization stages (3.1 / 3.2 / 3.3 / 3.4)
python benchmarks/rtx4060_vl_opt/scripts/run_matrix.py --stage 3.1 3.2 3.3 3.4 --skip-existing
```

### 5. Regenerate All 5 Figures & Master Summary Table
```bash
python benchmarks/rtx4060_vl_opt/scripts/plot_results.py
```

---

## Key Experimental Results (RTX 4060 Laptop 8GB, Measured VRAM BW = 198.7 GB/s)

All comparisons use identical prompts, greedy decoding, `warmup=1`, `repeats=3`, and identical objective quality evaluation (`src/quality.py`):

| Optimization Stage & Config | Scope | Vision/Prompt (ms) | Decode TPS | TPOT (ms) | Model E2E (ms) | Peak Alloc / NVML (MiB) | Quality | Speedup vs Baseline |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline: HF BF16 + SDPA (Unclipped)** | 6 Img/Doc | 1195.9 (Vis 848.4) | 5.74 | 174.16 | 8336.0 | 5175.7 / 7887.6 | 100.0% | `1.00×` |
| **3.1 Vision: `max_pixels=512×32²` (Pareto Knee)** | 6 Img/Doc | **455.4** (Vis **250.2**) | 5.66 | 176.80 | 9766.1* | 4187.3 / 6779.7 | **100.0%** | **TTFT 2.63×** (`doc_03` Vis **7.85×**) |
| **3.2 Quant: TorchAO FP8 Weight-Only** | 9 All | 1010.2 (Vis 633.4) | 4.88 | 204.88 | 6837.9 | **3472.8** / 6204.3 | **100.0%** | **VRAM -32.9%** |
| **3.2 Quant: BitsAndBytes NF4 (4-bit DQ)** | 9 All | 1067.1 (Vis 696.0) | 5.36 | 186.71 | 5963.0 | **2621.8** / ~5000 | **100.0%** | **VRAM -49.3%** |
| **3.3 Attn: `Eager` vs `SDPA-MemEff` (`p512`)** | 6 Img/Doc | 594.2 → **460.6** | 5.14 → **5.83** | 194.6 → 171.5 | 10484 → 9496 | 4725 → **4187** | **100.0%** | Full-res `Eager` OOMs @ 11.54 GiB |
| **3.4A Batching: HF NF4 (`bs=4`, `p512`)** | 4 Reqs | Total Vis -53.4% | **17.38** (Agg) | — | 15444 (4-req) | **1963.6** / 3783.5 | 95.0% | **3.62×** vs `bs=1` |
| **3.4C Engine: `llama.cpp` CUDA `Q8_0` (Full)** | 6 Img/Doc | 632.9 | **102.91** | **9.72** | **1102.1** | — / 6033.5 | **100.0%** | **Decode 17.9× / E2E 7.56×** (90.7% BW Roofline) |
| **3.4D Engine: `llama.cpp` CUDA `Q4_K_M` (Full)** | 6 Img/Doc | 637.3 | **144.69** | **6.91** | **1016.9** | — / 5319.0 | **100.0%** | **Decode 25.2× / E2E 8.20×** |
| **3.4E Combined: `llama.cpp` `Q4_K_M` + `p512`** | 6 Img/Doc | **166.5** | **155.15** | **6.45** | **518.1** | — / **4999.0** | 94.5% | **Decode 27.0× / E2E 16.09×** |

---

## Measurement Methodology & Integrity Guarantees

- **Vision Encoder Latency (`vision_encoder_ms`)**: Exact GPU kernel time of `model.model.visual` via `torch.cuda.Event(enable_timing=True)` forward hooks.
- **TTFT (`ttft_ms`)**: Synchronized strictly on the 1st generated token inside `TTFTStreamer`, avoiding per-token synchronization overhead during autoregressive decoding.
- **Decode Throughput (`decode_tps`) & TPOT (`tpot_ms`)**: Computed over `generated_tokens - 1` decode steps (first token attributed to prefill).
- **3-Tier VRAM Accounting**: Separately logs PyTorch allocator peaks (`max_memory_allocated`, `max_memory_reserved`), whole-GPU NVML 20ms-polled peak (documenting Windows WDDM semantics), and host RSS.
- **Data Provenance**: All 9 test samples are bundled in `QwenLM/Qwen3-VL` (`9658872`, Apache-2.0) and SHA256-verified on load; model weights are revision-pinned and excluded from Git via `.gitignore`.
