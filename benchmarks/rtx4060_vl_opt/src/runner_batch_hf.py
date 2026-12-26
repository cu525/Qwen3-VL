"""Multi-image batch inference benchmark runner for Qwen3-VL on RTX 4060 (8GB VRAM).

Tests batch_size = 1, 2, 4 with left-padding under identical prompts, pixel cap,
precision/quantization, and greedy decoding, reporting aggregate decode throughput,
per-request latency, Vision Encoder scaling, VRAM peaks, and quality scores.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForImageTextToText, AutoProcessor

BENCH_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BENCH_DIR.parent.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from src.dataset import BenchmarkSample, build_hf_messages, load_manifest  # noqa: E402
from src.profiler import MemoryTracker, TTFTStreamer, VisionEncoderProfiler  # noqa: E402
from src.quality import evaluate_output_quality  # noqa: E402
from src.runner_hf import DTYPE_MAP  # noqa: E402

DEFAULT_BATCH_SAMPLES = [
    "img_01_birds",
    "img_02_food",
    "doc_01_receipt",
    "doc_02_tech_report",
]


def load_batch_model(args: argparse.Namespace):
    torch_dtype = DTYPE_MAP[args.dtype]
    load_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "attn_implementation": args.attn_impl,
        "device_map": {"": "cuda:0"},
    }
    if args.quant == "bnb_nf4":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )
    elif args.quant == "bnb_int8":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    model = AutoModelForImageTextToText.from_pretrained(str(args.model_path), **load_kwargs)
    model.eval()
    processor = AutoProcessor.from_pretrained(str(args.model_path))
    processor.tokenizer.padding_side = "left"
    return model, processor


def run_batch_once(
    model: Any,
    processor: Any,
    batch_samples: list[BenchmarkSample],
    args: argparse.Namespace,
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    t_pre0 = time.perf_counter()

    texts: list[str] = []
    all_images: list[Any] = []
    for s in batch_samples:
        msgs, _ = build_hf_messages(s, min_pixels=args.min_pixels, max_pixels=args.max_pixels)
        texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        imgs, _, _ = process_vision_info(
            msgs,
            image_patch_size=processor.image_processor.patch_size,
            return_video_kwargs=True,
            return_video_metadata=True,
        )
        if imgs:
            all_images.extend(imgs)

    inputs = processor(
        text=texts,
        images=all_images,
        padding=True,
        do_resize=False,
        return_tensors="pt",
    )
    inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
    torch.cuda.synchronize()
    preprocess_ms = (time.perf_counter() - t_pre0) * 1000.0

    bs = len(batch_samples)
    padded_in_len = int(inputs["input_ids"].shape[1])
    img_tid = getattr(model.config, "image_token_id", 151655)
    total_visual_tokens = int((inputs["input_ids"] == img_tid).sum().item())

    streamer = TTFTStreamer(use_cuda=True)
    gen_kwargs: dict[str, Any] = {
        **inputs,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "streamer": streamer,
    }
    if args.ignore_eos:
        gen_kwargs["eos_token_id"] = None
        gen_kwargs["min_new_tokens"] = args.max_new_tokens

    with MemoryTracker() as mem:
        with VisionEncoderProfiler(model) as vis_prof:
            with torch.inference_mode():
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                gen_ids = model.generate(**gen_kwargs)
                torch.cuda.synchronize()
                t_end = streamer.end_time or time.perf_counter()
            vis_ms, vis_calls = vis_prof.elapsed_ms()

    steps_generated = int(gen_ids.shape[1] - padded_in_len)
    # Count non-pad generated tokens per sequence
    pad_id = processor.tokenizer.pad_token_id
    eos_ids = model.generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_set = {eos_ids}
    elif isinstance(eos_ids, list):
        eos_set = set(eos_ids)
    else:
        eos_set = set()

    per_seq_tokens: list[int] = []
    outputs: list[str] = []
    qual_scores: list[float] = []
    for i, s in enumerate(batch_samples):
        seq = gen_ids[i, padded_in_len:].tolist()
        valid = []
        for tid in seq:
            if pad_id is not None and tid == pad_id:
                break
            valid.append(tid)
            if not args.ignore_eos and tid in eos_set:
                break
        per_seq_tokens.append(len(valid))
        text_out = processor.tokenizer.decode(
            valid, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()
        outputs.append(text_out)
        qual_scores.append(evaluate_output_quality(text_out, s.expected_keyword_groups).score)

    model_e2e_ms = (t_end - t0) * 1000.0
    ttft_ms = ((streamer.first_token_time - t0) * 1000.0) if streamer.first_token_time else model_e2e_ms
    decode_ms = max(0.0, model_e2e_ms - ttft_ms)
    total_gen_tokens = sum(per_seq_tokens)
    total_decode_tokens = sum(max(0, n - 1) for n in per_seq_tokens)
    # Also compute active batch-step decode throughput (bs * (steps - 1) / decode_s)
    decode_steps = max(0, steps_generated - 1)

    agg_valid_decode_tps = (total_decode_tokens / (decode_ms / 1000.0)) if (total_decode_tokens > 0 and decode_ms > 0) else 0.0
    agg_step_decode_tps = ((bs * decode_steps) / (decode_ms / 1000.0)) if (decode_steps > 0 and decode_ms > 0) else 0.0
    agg_e2e_tps = (total_gen_tokens / (model_e2e_ms / 1000.0)) if model_e2e_ms > 0 else 0.0

    del inputs, gen_ids
    torch.cuda.empty_cache()

    return {
        "batch_size": bs,
        "preprocess_ms": round(preprocess_ms, 3),
        "vision_encoder_ms": round(vis_ms, 3),
        "vision_per_img_ms": round(vis_ms / bs, 3),
        "ttft_ms": round(ttft_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "model_e2e_ms": round(model_e2e_ms, 3),
        "e2e_per_req_ms": round(model_e2e_ms / bs, 3),
        "total_visual_tokens": total_visual_tokens,
        "total_generated_tokens": total_gen_tokens,
        "total_decode_tokens": total_decode_tokens,
        "decode_steps": decode_steps,
        "agg_valid_decode_tps": round(agg_valid_decode_tps, 3),
        "agg_step_decode_tps": round(agg_step_decode_tps, 3),
        "agg_e2e_tps": round(agg_e2e_tps, 3),
        "memory": mem.snapshot.to_dict(),
        "quality_avg_score": round(statistics.mean(qual_scores), 4),
        "sample_ids": [s.id for s in batch_samples],
        "outputs": outputs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multi-image batching benchmark for Qwen3-VL.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=REPO_ROOT.parent / "artifacts" / "models" / "Qwen3-VL-2B-Instruct",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=BENCH_DIR / "configs" / "testset_manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BENCH_DIR / "results" / "opt_3_4_batching",
    )
    parser.add_argument("--run-name", type=str, default="opt_3_4_batching_bf16")
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--quant", choices=["none", "bnb_int8", "bnb_nf4"], default="none")
    parser.add_argument("--attn-impl", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--min-pixels", type=int, default=65536)
    parser.add_argument("--max-pixels", type=int, default=524288)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _, samples = load_manifest(args.manifest, REPO_ROOT, verify_hashes=True, sample_ids=DEFAULT_BATCH_SAMPLES)
    # Keep deterministic order
    sample_map = {s.id: s for s in samples}
    ordered = [sample_map[sid] for sid in DEFAULT_BATCH_SAMPLES]

    model, processor = load_batch_model(args)
    results_by_bs: list[dict[str, Any]] = []

    for bs in args.batch_sizes:
        # Partition the 4 samples into 4/bs batches so total workload = same 4 requests across all bs!
        chunks = [ordered[i : i + bs] for i in range(0, len(ordered), bs)]
        # Warmup
        for _ in range(args.warmup):
            run_batch_once(model, processor, chunks[0], args)

        rep_summaries: list[dict[str, Any]] = []
        for _ in range(args.repeats):
            chunk_runs = [run_batch_once(model, processor, ch, args) for ch in chunks]
            total_e2e_ms = sum(c["model_e2e_ms"] for c in chunk_runs)
            total_vis_ms = sum(c["vision_encoder_ms"] for c in chunk_runs)
            total_decode_ms = sum(c["decode_ms"] for c in chunk_runs)
            total_gen = sum(c["total_generated_tokens"] for c in chunk_runs)
            total_dec_tok = sum(c["total_decode_tokens"] for c in chunk_runs)
            total_step_tok = sum(c["batch_size"] * c["decode_steps"] for c in chunk_runs)
            rep_summaries.append(
                {
                    "total_e2e_ms": total_e2e_ms,
                    "total_vis_ms": total_vis_ms,
                    "avg_ttft_ms": statistics.mean(c["ttft_ms"] for c in chunk_runs),
                    "total_decode_ms": total_decode_ms,
                    "agg_valid_decode_tps": total_dec_tok / (total_decode_ms / 1000.0) if total_decode_ms > 0 else 0.0,
                    "agg_step_decode_tps": total_step_tok / (total_decode_ms / 1000.0) if total_decode_ms > 0 else 0.0,
                    "agg_e2e_tps": total_gen / (total_e2e_ms / 1000.0) if total_e2e_ms > 0 else 0.0,
                    "peak_alloc_mb": max(c["memory"]["torch_allocated_peak_mb"] for c in chunk_runs),
                    "peak_res_mb": max(c["memory"]["torch_reserved_peak_mb"] for c in chunk_runs),
                    "nvml_peak_mb": max(
                        (c["memory"]["nvml_used_peak_mb"] or 0.0) for c in chunk_runs
                    ),
                    "quality_avg_score": statistics.mean(c["quality_avg_score"] for c in chunk_runs),
                }
            )

        agg = {
            "batch_size": bs,
            "num_requests": len(ordered),
            "total_e2e_ms_mean": round(statistics.mean(r["total_e2e_ms"] for r in rep_summaries), 2),
            "total_vis_ms_mean": round(statistics.mean(r["total_vis_ms"] for r in rep_summaries), 2),
            "avg_ttft_ms_mean": round(statistics.mean(r["avg_ttft_ms"] for r in rep_summaries), 2),
            "agg_valid_decode_tps_mean": round(statistics.mean(r["agg_valid_decode_tps"] for r in rep_summaries), 3),
            "agg_step_decode_tps_mean": round(statistics.mean(r["agg_step_decode_tps"] for r in rep_summaries), 3),
            "agg_e2e_tps_mean": round(statistics.mean(r["agg_e2e_tps"] for r in rep_summaries), 3),
            "peak_alloc_mb": round(max(r["peak_alloc_mb"] for r in rep_summaries), 2),
            "peak_res_mb": round(max(r["peak_res_mb"] for r in rep_summaries), 2),
            "nvml_peak_mb": round(max(r["nvml_peak_mb"] for r in rep_summaries), 2),
            "quality_avg_score": round(statistics.mean(r["quality_avg_score"] for r in rep_summaries), 4),
            "raw_reps": rep_summaries,
        }
        results_by_bs.append(agg)
        print(
            f"  [bs={bs}] 4-req total_e2e={agg['total_e2e_ms_mean']:.1f}ms | vis={agg['total_vis_ms_mean']:.1f}ms | "
            f"agg_valid_tps={agg['agg_valid_decode_tps_mean']:.2f} | agg_step_tps={agg['agg_step_decode_tps_mean']:.2f} | "
            f"alloc_peak={agg['peak_alloc_mb']:.1f}MiB | qual={agg['quality_avg_score']:.0%}"
        )

    payload = {
        "schema_version": "1.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "run_name": args.run_name,
            "model_path": str(args.model_path),
            "dtype": args.dtype,
            "quant": args.quant,
            "attn_impl": args.attn_impl,
            "min_pixels": args.min_pixels,
            "max_pixels": args.max_pixels,
            "max_new_tokens": args.max_new_tokens,
            "ignore_eos": args.ignore_eos,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "sample_ids": DEFAULT_BATCH_SAMPLES,
        },
        "results": results_by_bs,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        f"# Batching Benchmark: `{args.run_name}`",
        "",
        "| Batch Size | 4-Req Total E2E (ms) | Total Vision (ms) | Avg TTFT (ms) | Agg Valid Decode TPS | Agg Step Decode TPS | Agg E2E TPS | Peak Alloc (MiB) | NVML Peak (MiB) | Quality |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results_by_bs:
        md.append(
            f"| {r['batch_size']} | {r['total_e2e_ms_mean']} | {r['total_vis_ms_mean']} | "
            f"{r['avg_ttft_ms_mean']} | {r['agg_valid_decode_tps_mean']} | {r['agg_step_decode_tps_mean']} | "
            f"{r['agg_e2e_tps_mean']} | {r['peak_alloc_mb']} | {r['nvml_peak_mb']} | {r['quality_avg_score']:.1%} |"
        )
    (args.output_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
