"""Unified Hugging Face Transformers benchmark runner for Qwen3-VL on RTX 4060 (8GB VRAM).

Measures stage-level latency (Preprocess, Vision Encoder, LLM Prefill, TTFT, Decode TPOT/TPS,
End-to-End), peak VRAM (PyTorch allocated/reserved + NVML whole-GPU + Process RSS), visual
token counts, and automated output quality regression on the standard 9-sample multimodal set.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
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

from scripts.check_env import collect_env_info  # noqa: E402
from src.dataset import BenchmarkSample, build_hf_messages, load_manifest  # noqa: E402
from src.profiler import (  # noqa: E402
    MemoryTracker,
    TTFTStreamer,
    VisionEncoderProfiler,
    compute_timing_metrics,
)
from src.quality import evaluate_output_quality  # noqa: E402

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def validate_args(args: argparse.Namespace) -> None:
    if args.repeats < 1:
        raise ValueError(f"--repeats must be >= 1, got {args.repeats}")
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if args.max_new_tokens < 1:
        raise ValueError(f"--max-new-tokens must be >= 1, got {args.max_new_tokens}")
    if args.video_num_frames < 2:
        raise ValueError(f"--video-num-frames must be >= 2, got {args.video_num_frames}")
    if args.min_pixels is not None and args.min_pixels <= 0:
        raise ValueError(f"--min-pixels must be > 0, got {args.min_pixels}")
    if args.max_pixels is not None and args.max_pixels <= 0:
        raise ValueError(f"--max-pixels must be > 0, got {args.max_pixels}")
    if (
        args.min_pixels is not None
        and args.max_pixels is not None
        and args.min_pixels > args.max_pixels
    ):
        raise ValueError(
            f"--min-pixels ({args.min_pixels}) cannot exceed --max-pixels ({args.max_pixels})"
        )


def _sdpa_context(sdpa_backend: str):
    if sdpa_backend == "auto" or not torch.cuda.is_available():
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    mapping = {
        "flash": [SDPBackend.FLASH_ATTENTION],
        "mem_efficient": [SDPBackend.EFFICIENT_ATTENTION],
        "math": [SDPBackend.MATH],
    }
    return sdpa_kernel(mapping[sdpa_backend])


def load_model_and_processor(args: argparse.Namespace) -> tuple[Any, Any, dict[str, Any]]:
    torch_dtype = DTYPE_MAP[args.dtype]
    load_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "attn_implementation": args.attn_impl,
    }

    if args.device == "cuda":
        load_kwargs["device_map"] = {"": "cuda:0"}
    elif args.device == "auto":
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = {"": "cpu"}

    quant_meta: dict[str, Any] = {"mode": args.quant}
    if args.quant == "bnb_int8":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif args.quant == "bnb_nf4":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )
    elif args.quant == "torchao_int8":
        from torchao.quantization import Int8WeightOnlyConfig
        from transformers import TorchAoConfig

        load_kwargs["quantization_config"] = TorchAoConfig(Int8WeightOnlyConfig())
    elif args.quant == "torchao_fp8":
        from torchao.quantization import Float8WeightOnlyConfig
        from transformers import TorchAoConfig

        load_kwargs["quantization_config"] = TorchAoConfig(Float8WeightOnlyConfig())
    elif args.quant == "pretrained_fp8":
        # Official Qwen3-VL-*-FP8 checkpoint handles quantization config from config.json
        load_kwargs["dtype"] = "auto"

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(str(args.model_path), **load_kwargs)
    model.eval()
    load_sec = time.perf_counter() - t0

    processor = AutoProcessor.from_pretrained(str(args.model_path))

    if args.torch_compile != "none":
        model.model.language_model = torch.compile(model.model.language_model, backend=args.torch_compile)

    devices = sorted({str(p.device) for p in model.parameters()})
    dtypes = sorted({str(p.dtype) for p in model.parameters()})
    total_params = sum(p.numel() for p in model.parameters())
    vision_params = (
        sum(p.numel() for p in model.model.visual.parameters())
        if hasattr(model, "model") and hasattr(model.model, "visual")
        else 0
    )

    model_load_info = {
        "load_time_sec": round(load_sec, 3),
        "devices": devices,
        "all_on_cuda": all(d.startswith("cuda") for d in devices),
        "param_dtypes": dtypes,
        "total_params": total_params,
        "vision_params": vision_params,
        "llm_params": total_params - vision_params,
        "attn_implementation_resolved": getattr(model.config, "_attn_implementation", args.attn_impl),
        "quantization": quant_meta,
        "torch_allocated_after_load_mb": (
            round(torch.cuda.memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
        ),
        "torch_reserved_after_load_mb": (
            round(torch.cuda.memory_reserved() / (1024**2), 2) if torch.cuda.is_available() else 0.0
        ),
    }
    return model, processor, model_load_info


def prepare_inputs(
    sample: BenchmarkSample,
    processor: Any,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    t0 = time.perf_counter()
    messages, media_meta = build_hf_messages(
        sample,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        video_num_frames=args.video_num_frames,
        video_max_pixels=args.video_max_pixels,
    )
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True,
    )

    videos = None
    video_metadatas = None
    if video_inputs is not None:
        videos_tuple, metas_tuple = zip(*video_inputs)
        videos, video_metadatas = list(videos_tuple), list(metas_tuple)

    proc_kwargs: dict[str, Any] = {
        "text": [text],
        "images": image_inputs,
        "videos": videos,
        "return_tensors": "pt",
        "do_resize": False,
    }
    if video_metadatas is not None:
        proc_kwargs["video_metadata"] = video_metadatas
    if video_kwargs:
        proc_kwargs.update(video_kwargs)

    inputs = processor(**proc_kwargs)
    inputs_dict = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
    if device.type == "cuda":
        torch.cuda.synchronize()
    preprocess_ms = (time.perf_counter() - t0) * 1000.0
    return inputs_dict, media_meta, preprocess_ms


def run_single_iteration(
    *,
    model: Any,
    processor: Any,
    sample: BenchmarkSample,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, Any], str]:
    inputs, media_meta, preprocess_ms = prepare_inputs(sample, processor, args, device)
    input_ids = inputs["input_ids"]
    input_tokens = int(input_ids.shape[1])

    img_tid = getattr(model.config, "image_token_id", 151655)
    vid_tid = getattr(model.config, "video_token_id", 151656)
    visual_tokens = int(((input_ids == img_tid) | (input_ids == vid_tid)).sum().item())

    streamer = TTFTStreamer(use_cuda=(device.type == "cuda"))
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

    with MemoryTracker() as mem_tracker:
        with VisionEncoderProfiler(model) as vis_prof:
            with torch.inference_mode(), _sdpa_context(args.sdpa_backend):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_gen_start = time.perf_counter()
                generated_ids = model.generate(**gen_kwargs)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_gen_end = streamer.end_time or time.perf_counter()
            vision_ms, vision_calls = vis_prof.elapsed_ms()

    out_ids = generated_ids[0, input_tokens:]
    generated_tokens = int(out_ids.shape[0])
    output_text = processor.tokenizer.decode(
        out_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()

    timing = compute_timing_metrics(
        preprocess_ms=preprocess_ms,
        vision_ms=vision_ms,
        vision_calls=vision_calls,
        t_gen_start=t_gen_start,
        t_first_token=streamer.first_token_time,
        t_gen_end=t_gen_end,
        input_tokens=input_tokens,
        visual_tokens=visual_tokens,
        generated_tokens=generated_tokens,
    )
    quality = evaluate_output_quality(output_text, sample.expected_keyword_groups)

    record = {
        "timing": timing.to_dict(),
        "memory": mem_tracker.snapshot.to_dict(),
        "media_meta": media_meta,
        "quality": {
            "matched_groups": quality.matched_groups,
            "total_groups": quality.total_groups,
            "score": quality.score,
            "passed": quality.passed,
            "missing_groups": quality.missing_groups,
        },
        "streamer_steps": streamer.generated_steps,
    }

    del inputs, generated_ids, out_ids
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return record, output_text


def _mean_std(vals: list[float | None]) -> dict[str, float | None]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return {"mean": None, "std": None}
    mean_v = statistics.mean(clean)
    std_v = statistics.stdev(clean) if len(clean) > 1 else 0.0
    return {"mean": round(mean_v, 3), "std": round(std_v, 3)}


def aggregate_sample_runs(
    sample: BenchmarkSample,
    runs: list[dict[str, Any]],
    output_text: str,
) -> dict[str, Any]:
    timing_keys = [
        "preprocess_ms",
        "vision_encoder_ms",
        "llm_prefill_ms",
        "ttft_ms",
        "decode_ms",
        "model_e2e_ms",
        "total_e2e_ms",
        "tpot_ms",
        "decode_tps",
        "e2e_tps",
    ]
    timing_agg = {k: _mean_std([r["timing"][k] for r in runs]) for k in timing_keys}

    last = runs[-1]
    return {
        "id": sample.id,
        "category": sample.category,
        "modality": sample.modality,
        "relative_path": sample.relative_path,
        "sha256": sample.sha256,
        "input_tokens": last["timing"]["input_tokens"],
        "visual_tokens": last["timing"]["visual_tokens"],
        "text_tokens": last["timing"]["text_tokens"],
        "generated_tokens": last["timing"]["generated_tokens"],
        "decode_tokens": last["timing"]["decode_tokens"],
        "vision_encoder_calls": last["timing"]["vision_encoder_calls"],
        "timing": timing_agg,
        "memory_peak": {
            "torch_allocated_peak_mb": max(r["memory"]["torch_allocated_peak_mb"] for r in runs),
            "torch_reserved_peak_mb": max(r["memory"]["torch_reserved_peak_mb"] for r in runs),
            "nvml_used_peak_mb": (
                max(r["memory"]["nvml_used_peak_mb"] for r in runs if r["memory"]["nvml_used_peak_mb"] is not None)
                if any(r["memory"]["nvml_used_peak_mb"] is not None for r in runs)
                else None
            ),
            "process_rss_mb": max(r["memory"]["process_rss_mb"] for r in runs),
        },
        "quality": last["quality"],
        "output_text": output_text,
        "media_meta": last["media_meta"],
        "raw_runs": runs,
    }


def aggregate_group(sample_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    def _m(path: str) -> float | None:
        vals = [s["timing"][path]["mean"] for s in sample_summaries if s["timing"][path]["mean"] is not None]
        return round(statistics.mean(vals), 3) if vals else None

    total_decode_tokens = sum(s["decode_tokens"] for s in sample_summaries)
    total_decode_ms = sum(
        (s["timing"]["decode_ms"]["mean"] or 0.0) for s in sample_summaries if s["decode_tokens"] > 0
    )
    weighted_decode_tps = (
        round(total_decode_tokens / (total_decode_ms / 1000.0), 3)
        if (total_decode_tokens > 0 and total_decode_ms > 0)
        else None
    )
    weighted_tpot_ms = (
        round(total_decode_ms / total_decode_tokens, 3) if total_decode_tokens > 0 else None
    )

    nvml_peaks = [
        s["memory_peak"]["nvml_used_peak_mb"]
        for s in sample_summaries
        if s["memory_peak"]["nvml_used_peak_mb"] is not None
    ]

    return {
        "num_samples": len(sample_summaries),
        "avg_visual_tokens": round(statistics.mean(s["visual_tokens"] for s in sample_summaries), 1),
        "avg_input_tokens": round(statistics.mean(s["input_tokens"] for s in sample_summaries), 1),
        "avg_generated_tokens": round(statistics.mean(s["generated_tokens"] for s in sample_summaries), 1),
        "avg_preprocess_ms": _m("preprocess_ms"),
        "avg_vision_encoder_ms": _m("vision_encoder_ms"),
        "avg_llm_prefill_ms": _m("llm_prefill_ms"),
        "avg_ttft_ms": _m("ttft_ms"),
        "avg_decode_ms": _m("decode_ms"),
        "avg_model_e2e_ms": _m("model_e2e_ms"),
        "avg_total_e2e_ms": _m("total_e2e_ms"),
        "avg_tpot_ms": _m("tpot_ms"),
        "avg_decode_tps": _m("decode_tps"),
        "weighted_tpot_ms": weighted_tpot_ms,
        "weighted_decode_tps": weighted_decode_tps,
        "max_torch_allocated_peak_mb": round(
            max(s["memory_peak"]["torch_allocated_peak_mb"] for s in sample_summaries), 2
        ),
        "max_torch_reserved_peak_mb": round(
            max(s["memory_peak"]["torch_reserved_peak_mb"] for s in sample_summaries), 2
        ),
        "max_nvml_used_peak_mb": round(max(nvml_peaks), 2) if nvml_peaks else None,
        "quality_avg_score": round(statistics.mean(s["quality"]["score"] for s in sample_summaries), 4),
        "quality_pass_rate": round(
            sum(1 for s in sample_summaries if s["quality"]["passed"]) / len(sample_summaries), 4
        ),
    }


def write_outputs(output_dir: Path, payload: dict[str, Any]) -> None:
    # Always create output directory before writing any file
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Structured JSON
    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Flat CSV per sample
    csv_path = output_dir / "samples.csv"
    fieldnames = [
        "id",
        "category",
        "modality",
        "visual_tokens",
        "input_tokens",
        "generated_tokens",
        "preprocess_ms_mean",
        "vision_ms_mean",
        "llm_prefill_ms_mean",
        "ttft_ms_mean",
        "decode_ms_mean",
        "model_e2e_ms_mean",
        "total_e2e_ms_mean",
        "tpot_ms_mean",
        "decode_tps_mean",
        "torch_alloc_peak_mb",
        "torch_res_peak_mb",
        "nvml_peak_mb",
        "quality_score",
        "quality_passed",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in payload["samples"]:
            writer.writerow(
                {
                    "id": s["id"],
                    "category": s["category"],
                    "modality": s["modality"],
                    "visual_tokens": s["visual_tokens"],
                    "input_tokens": s["input_tokens"],
                    "generated_tokens": s["generated_tokens"],
                    "preprocess_ms_mean": s["timing"]["preprocess_ms"]["mean"],
                    "vision_ms_mean": s["timing"]["vision_encoder_ms"]["mean"],
                    "llm_prefill_ms_mean": s["timing"]["llm_prefill_ms"]["mean"],
                    "ttft_ms_mean": s["timing"]["ttft_ms"]["mean"],
                    "decode_ms_mean": s["timing"]["decode_ms"]["mean"],
                    "model_e2e_ms_mean": s["timing"]["model_e2e_ms"]["mean"],
                    "total_e2e_ms_mean": s["timing"]["total_e2e_ms"]["mean"],
                    "tpot_ms_mean": s["timing"]["tpot_ms"]["mean"],
                    "decode_tps_mean": s["timing"]["decode_tps"]["mean"],
                    "torch_alloc_peak_mb": s["memory_peak"]["torch_allocated_peak_mb"],
                    "torch_res_peak_mb": s["memory_peak"]["torch_reserved_peak_mb"],
                    "nvml_peak_mb": s["memory_peak"]["nvml_used_peak_mb"],
                    "quality_score": s["quality"]["score"],
                    "quality_passed": s["quality"]["passed"],
                }
            )

    # 3. Markdown report table
    cfg = payload["config"]
    ov = payload["overall"]
    lines = [
        f"# Benchmark Summary: `{cfg['run_name']}`",
        "",
        f"- **Timestamp (UTC)**: {payload['timestamp_utc']}",
        f"- **Model**: `{cfg['model_path']}` (all_on_cuda={payload['model_load']['all_on_cuda']}, "
        f"dtypes={payload['model_load']['param_dtypes']})",
        f"- **Config**: dtype=`{cfg['dtype']}`, quant=`{cfg['quant']}`, attn=`{cfg['attn_impl']}`, "
        f"sdpa_backend=`{cfg['sdpa_backend']}`, min_pixels=`{cfg['min_pixels']}`, max_pixels=`{cfg['max_pixels']}`, "
        f"video_frames=`{cfg['video_num_frames']}`, max_new_tokens=`{cfg['max_new_tokens']}`, "
        f"ignore_eos=`{cfg['ignore_eos']}`, warmup=`{cfg['warmup']}`, repeats=`{cfg['repeats']}`",
        "",
        "## Category & Overall Summary",
        "",
        "| Scope | Samples | Avg VisTok | Vision (ms) | LLM Prefill (ms) | TTFT (ms) | Decode TPS | TPOT (ms) | Model E2E (ms) | Peak Alloc (MiB) | Peak Res (MiB) | NVML Peak (MiB) | Quality Score |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scope_name, g in list(payload["by_category"].items()) + [("OVERALL", ov)]:
        lines.append(
            f"| {scope_name} | {g['num_samples']} | {g['avg_visual_tokens']} | "
            f"{g['avg_vision_encoder_ms']} | {g['avg_llm_prefill_ms']} | {g['avg_ttft_ms']} | "
            f"{g['weighted_decode_tps']} | {g['weighted_tpot_ms']} | {g['avg_model_e2e_ms']} | "
            f"{g['max_torch_allocated_peak_mb']} | {g['max_torch_reserved_peak_mb']} | "
            f"{g['max_nvml_used_peak_mb']} | {g['quality_avg_score']:.2%} ({g['quality_pass_rate']:.0%}) |"
        )

    lines.extend(
        [
            "",
            "## Per-Sample Breakdown",
            "",
            "| Sample ID | Category | VisTok | GenTok | Vision (ms) | TTFT (ms) | Decode TPS | TPOT (ms) | Model E2E (ms) | Alloc Peak (MiB) | Pass |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for s in payload["samples"]:
        lines.append(
            f"| {s['id']} | {s['category']} | {s['visual_tokens']} | {s['generated_tokens']} | "
            f"{s['timing']['vision_encoder_ms']['mean']} | {s['timing']['ttft_ms']['mean']} | "
            f"{s['timing']['decode_tps']['mean']} | {s['timing']['tpot_ms']['mean']} | "
            f"{s['timing']['model_e2e_ms']['mean']} | {s['memory_peak']['torch_allocated_peak_mb']} | "
            f"{'PASS' if s['quality']['passed'] else 'PARTIAL'} ({s['quality']['score']:.0%}) |"
        )

    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run unified Qwen3-VL multimodal benchmark on RTX 4060.")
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
        default=BENCH_DIR / "results" / "baseline_bf16_sdpa",
    )
    parser.add_argument("--run-name", type=str, default="baseline_bf16_sdpa")
    parser.add_argument("--device", choices=["cuda", "auto", "cpu"], default="cuda")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument(
        "--quant",
        choices=["none", "bnb_int8", "bnb_nf4", "torchao_int8", "torchao_fp8", "pretrained_fp8"],
        default="none",
    )
    parser.add_argument("--attn-impl", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    parser.add_argument("--sdpa-backend", choices=["auto", "flash", "mem_efficient", "math"], default="auto")
    parser.add_argument("--torch-compile", choices=["none", "inductor", "cudagraphs", "aot_eager"], default="none")
    parser.add_argument("--min-pixels", type=int, default=None)
    parser.add_argument("--max-pixels", type=int, default=None)
    parser.add_argument("--video-num-frames", type=int, default=8)
    parser.add_argument("--video-max-pixels", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--ignore-eos", action="store_true", help="Force fixed max_new_tokens generation.")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--sample-ids", nargs="*", default=None)
    parser.add_argument("--no-verify-hashes", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    validate_args(args)

    # Pre-create output directory immediately so bad paths fail fast before loading model
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_raw, samples = load_manifest(
        manifest_path=args.manifest,
        repo_root=REPO_ROOT,
        verify_hashes=not args.no_verify_hashes,
        categories=args.categories,
        sample_ids=args.sample_ids,
    )
    env_info = collect_env_info(model_path=args.model_path, manifest_path=args.manifest)

    print(f"[{args.run_name}] Loading model from {args.model_path} ...")
    model, processor, model_load_info = load_model_and_processor(args)
    device = torch.device("cuda:0") if (args.device in ("cuda", "auto") and torch.cuda.is_available()) else torch.device("cpu")
    print(
        f"[{args.run_name}] Loaded in {model_load_info['load_time_sec']}s | "
        f"all_on_cuda={model_load_info['all_on_cuda']} | "
        f"alloc={model_load_info['torch_allocated_after_load_mb']} MiB"
    )

    # Global warmup on first sample
    if args.warmup > 0:
        print(f"[{args.run_name}] Running {args.warmup} warmup pass(es) on {samples[0].id} ...")
        for _ in range(args.warmup):
            run_single_iteration(model=model, processor=processor, sample=samples[0], args=args, device=device)

    sample_summaries: list[dict[str, Any]] = []
    for idx, sample in enumerate(samples, 1):
        runs: list[dict[str, Any]] = []
        last_text = ""
        for rep in range(args.repeats):
            rec, text = run_single_iteration(
                model=model, processor=processor, sample=sample, args=args, device=device
            )
            runs.append(rec)
            last_text = text

        agg = aggregate_sample_runs(sample, runs, last_text)
        sample_summaries.append(agg)
        t = agg["timing"]
        print(
            f"  [{idx}/{len(samples)}] {sample.id:18s} | visTok={agg['visual_tokens']:4d} | "
            f"vis={t['vision_encoder_ms']['mean']:6.1f}ms | ttft={t['ttft_ms']['mean']:7.1f}ms | "
            f"tps={str(t['decode_tps']['mean']):>6s} | e2e={t['model_e2e_ms']['mean']:7.1f}ms | "
            f"vram={agg['memory_peak']['torch_allocated_peak_mb']:6.1f}MiB | "
            f"qual={agg['quality']['score']:.0%}"
        )

    categories_seen = sorted({s["category"] for s in sample_summaries})
    by_category = {
        cat: aggregate_group([s for s in sample_summaries if s["category"] == cat])
        for cat in categories_seen
    }
    overall = aggregate_group(sample_summaries)

    payload = {
        "schema_version": "1.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "run_name": args.run_name,
            "model_path": str(args.model_path),
            "manifest": str(args.manifest),
            "device": args.device,
            "dtype": args.dtype,
            "quant": args.quant,
            "attn_impl": args.attn_impl,
            "sdpa_backend": args.sdpa_backend,
            "torch_compile": args.torch_compile,
            "min_pixels": args.min_pixels,
            "max_pixels": args.max_pixels,
            "video_num_frames": args.video_num_frames,
            "video_max_pixels": args.video_max_pixels,
            "max_new_tokens": args.max_new_tokens,
            "ignore_eos": args.ignore_eos,
            "warmup": args.warmup,
            "repeats": args.repeats,
        },
        "testset_source": manifest_raw.get("source", {}),
        "environment": env_info,
        "model_load": model_load_info,
        "overall": overall,
        "by_category": by_category,
        "samples": sample_summaries,
    }

    write_outputs(args.output_dir, payload)
    print(f"\n[{args.run_name}] Saved results to: {args.output_dir}")
    print(
        f"  OVERALL: avg_vis={overall['avg_vision_encoder_ms']}ms | "
        f"avg_ttft={overall['avg_ttft_ms']}ms | "
        f"weighted_decode_tps={overall['weighted_decode_tps']} tok/s | "
        f"weighted_tpot={overall['weighted_tpot_ms']}ms | "
        f"peak_alloc={overall['max_torch_allocated_peak_mb']} MiB | "
        f"quality={overall['quality_avg_score']:.1%}"
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
