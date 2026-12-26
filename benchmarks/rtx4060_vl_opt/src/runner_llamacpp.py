"""Unified real-request multimodal benchmark runner for llama.cpp CUDA server (mtmd).

Runs the EXACT SAME image/document samples, identical prompts, greedy decoding (temperature=0),
max_tokens=128, warmup=1, repeats=3 as `runner_hf.py`, and scores outputs using the exact same
`quality.py` evaluator for a strictly apples-to-apples cross-engine comparison.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import mimetypes
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _pick_free_port(preferred: int = 8089) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError("Could not bind any local TCP port for llama-server.")

BENCH_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BENCH_DIR.parent.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from src.dataset import BenchmarkSample, load_manifest  # noqa: E402
from src.profiler import MemoryTracker  # noqa: E402
from src.quality import evaluate_output_quality  # noqa: E402

DEFAULT_LLAMA_SERVER = (
    REPO_ROOT.parent.parent
    / "qwen3-inference-opt"
    / "artifacts"
    / "tools"
    / "llama-b13543-cuda-12.4-x64"
    / "llama-server.exe"
)


def _encode_image_data_uri(path: Path, max_pixels: int | None = None) -> tuple[str, tuple[int, int]]:
    with Image.open(path) as im:
        img = im.convert("RGB")
        w, h = img.size
        if max_pixels is not None and (w * h) > max_pixels:
            scale = (max_pixels / float(w * h)) ** 0.5
            nw = max(32, int(round(w * scale / 32.0)) * 32)
            nh = max(32, int(round(h * scale / 32.0)) * 32)
            img = img.resize((nw, nh), Image.Resampling.BICUBIC)
            w, h = img.size
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}", (w, h)


def _wait_server_ready(base_url: str, proc: subprocess.Popen | None = None, timeout_s: float = 90.0) -> None:
    deadline = time.perf_counter() + timeout_s
    health_url = f"{base_url}/health"
    while time.perf_counter() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited prematurely with return code {proc.returncode}")
        try:
            with _NO_PROXY_OPENER.open(health_url, timeout=2.0) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server failed to become healthy within {timeout_s}s at {health_url}")


def _post_chat_completion(base_url: str, payload: dict[str, Any], timeout_s: float = 180.0) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _NO_PROXY_OPENER.open(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_sample_once(
    base_url: str,
    sample: BenchmarkSample,
    max_new_tokens: int,
    max_pixels: int | None,
) -> tuple[dict[str, Any], str]:
    t_pre0 = time.perf_counter()
    data_uri, (sent_w, sent_h) = _encode_image_data_uri(sample.media_path, max_pixels=max_pixels)
    pre_ms = (time.perf_counter() - t_pre0) * 1000.0

    req_body = {
        "model": "qwen3-vl",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": sample.prompt},
                ],
            }
        ],
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "max_tokens": max_new_tokens,
        "cache_prompt": False,
        "stream": False,
    }

    with MemoryTracker() as mem:
        t0 = time.perf_counter()
        resp = _post_chat_completion(base_url, req_body)
        e2e_ms = (time.perf_counter() - t0) * 1000.0

    text = resp["choices"][0]["message"]["content"].strip()
    timings = resp.get("timings", {})
    prompt_ms = float(timings.get("prompt_ms", 0.0))
    prompt_n = int(timings.get("prompt_n", 0))
    pred_ms = float(timings.get("predicted_ms", 0.0))
    pred_n = int(timings.get("predicted_n", 0))
    decode_tps = float(timings.get("predicted_per_second", 0.0))
    tpot_ms = float(timings.get("predicted_per_token_ms", 0.0))
    if decode_tps == 0.0 and pred_ms > 0 and pred_n > 0:
        decode_tps = pred_n / (pred_ms / 1000.0)
    if tpot_ms == 0.0 and pred_n > 0:
        tpot_ms = pred_ms / pred_n

    qual = evaluate_output_quality(text, sample.expected_keyword_groups)
    return (
        {
            "preprocess_ms": round(pre_ms, 3),
            "prompt_eval_ms": round(prompt_ms, 3),
            "prompt_tokens": prompt_n,
            "decode_ms": round(pred_ms, 3),
            "generated_tokens": pred_n,
            "tpot_ms": round(tpot_ms, 3),
            "decode_tps": round(decode_tps, 3),
            "model_e2e_ms": round(e2e_ms, 3),
            "sent_resolution": [sent_w, sent_h],
            "memory": mem.snapshot.to_dict(),
            "quality": {
                "matched_groups": qual.matched_groups,
                "total_groups": qual.total_groups,
                "score": qual.score,
                "passed": qual.passed,
                "missing_groups": qual.missing_groups,
            },
        },
        text,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run unified real-request Qwen3-VL benchmark on llama.cpp CUDA.")
    parser.add_argument("--llama-server", type=Path, default=DEFAULT_LLAMA_SERVER)
    parser.add_argument("--model-gguf", type=Path, required=True)
    parser.add_argument("--mmproj-gguf", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=BENCH_DIR / "configs" / "testset_manifest.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--ngl", type=int, default=99)
    parser.add_argument("--flash-attn", choices=["on", "off", "auto"], default="on")
    parser.add_argument("--max-pixels", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _, samples = load_manifest(
        args.manifest,
        REPO_ROOT,
        verify_hashes=True,
        categories=["image_understanding", "document_ocr"],
    )

    port = _pick_free_port(args.port)
    cmd = [
        str(args.llama_server),
        "-m",
        str(args.model_gguf),
        "--mmproj",
        str(args.mmproj_gguf),
        "-ngl",
        str(args.ngl),
        "-c",
        str(args.ctx_size),
        "-fa",
        args.flash_attn,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-warmup",
    ]
    log_path = args.output_dir / "llama_server.log"
    base_url = f"http://127.0.0.1:{port}"

    print(f"[{args.run_name}] Launching llama-server on port {port} ...")
    with log_path.open("wb") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            _wait_server_ready(base_url, proc=proc, timeout_s=90.0)
            print(f"[{args.run_name}] Server ready. Running {args.warmup} warmup pass(es) ...")
            for _ in range(args.warmup):
                run_sample_once(base_url, samples[0], args.max_new_tokens, args.max_pixels)

            sample_summaries: list[dict[str, Any]] = []
            for idx, s in enumerate(samples, 1):
                runs = []
                last_txt = ""
                for _ in range(args.repeats):
                    rec, txt = run_sample_once(base_url, s, args.max_new_tokens, args.max_pixels)
                    runs.append(rec)
                    last_txt = txt

                def _m(k: str) -> float:
                    return round(statistics.mean(r[k] for r in runs), 3)

                nvml_peaks = [r["memory"]["nvml_used_peak_mb"] for r in runs if r["memory"]["nvml_used_peak_mb"] is not None]
                agg = {
                    "id": s.id,
                    "category": s.category,
                    "modality": s.modality,
                    "prompt_tokens": runs[-1]["prompt_tokens"],
                    "generated_tokens": runs[-1]["generated_tokens"],
                    "prompt_eval_ms_mean": _m("prompt_eval_ms"),
                    "decode_ms_mean": _m("decode_ms"),
                    "tpot_ms_mean": _m("tpot_ms"),
                    "decode_tps_mean": _m("decode_tps"),
                    "model_e2e_ms_mean": _m("model_e2e_ms"),
                    "nvml_peak_mb": round(max(nvml_peaks), 2) if nvml_peaks else None,
                    "quality": runs[-1]["quality"],
                    "output_text": last_txt,
                    "raw_runs": runs,
                }
                sample_summaries.append(agg)
                print(
                    f"  [{idx}/{len(samples)}] {s.id:18s} | promptTok={agg['prompt_tokens']:4d} | "
                    f"prompt_eval={agg['prompt_eval_ms_mean']:7.1f}ms | decode_tps={agg['decode_tps_mean']:6.2f} | "
                    f"tpot={agg['tpot_ms_mean']:5.2f}ms | e2e={agg['model_e2e_ms_mean']:7.1f}ms | "
                    f"nvml={agg['nvml_peak_mb']}MiB | qual={agg['quality']['score']:.0%}"
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    total_gen = sum(s["generated_tokens"] for s in sample_summaries)
    total_dec_ms = sum(s["decode_ms_mean"] for s in sample_summaries)
    overall = {
        "num_samples": len(sample_summaries),
        "avg_prompt_eval_ms": round(statistics.mean(s["prompt_eval_ms_mean"] for s in sample_summaries), 3),
        "weighted_decode_tps": round(total_gen / (total_dec_ms / 1000.0), 3) if total_dec_ms > 0 else 0.0,
        "weighted_tpot_ms": round(total_dec_ms / total_gen, 3) if total_gen > 0 else 0.0,
        "avg_model_e2e_ms": round(statistics.mean(s["model_e2e_ms_mean"] for s in sample_summaries), 3),
        "max_nvml_used_peak_mb": max(s["nvml_peak_mb"] for s in sample_summaries if s["nvml_peak_mb"] is not None),
        "quality_avg_score": round(statistics.mean(s["quality"]["score"] for s in sample_summaries), 4),
        "quality_pass_rate": round(
            sum(1 for s in sample_summaries if s["quality"]["passed"]) / len(sample_summaries), 4
        ),
    }

    payload = {
        "schema_version": "1.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "run_name": args.run_name,
            "engine": "llama.cpp-cuda",
            "llama_server": str(args.llama_server),
            "model_gguf": str(args.model_gguf),
            "mmproj_gguf": str(args.mmproj_gguf),
            "ngl": args.ngl,
            "ctx_size": args.ctx_size,
            "flash_attn": args.flash_attn,
            "max_pixels": args.max_pixels,
            "max_new_tokens": args.max_new_tokens,
            "warmup": args.warmup,
            "repeats": args.repeats,
        },
        "overall": overall,
        "samples": sample_summaries,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with (args.output_dir / "samples.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "category",
                "prompt_tokens",
                "generated_tokens",
                "prompt_eval_ms_mean",
                "decode_ms_mean",
                "tpot_ms_mean",
                "decode_tps_mean",
                "model_e2e_ms_mean",
                "nvml_peak_mb",
                "quality_score",
                "quality_passed",
            ],
        )
        w.writeheader()
        for s in sample_summaries:
            w.writerow(
                {
                    "id": s["id"],
                    "category": s["category"],
                    "prompt_tokens": s["prompt_tokens"],
                    "generated_tokens": s["generated_tokens"],
                    "prompt_eval_ms_mean": s["prompt_eval_ms_mean"],
                    "decode_ms_mean": s["decode_ms_mean"],
                    "tpot_ms_mean": s["tpot_ms_mean"],
                    "decode_tps_mean": s["decode_tps_mean"],
                    "model_e2e_ms_mean": s["model_e2e_ms_mean"],
                    "nvml_peak_mb": s["nvml_peak_mb"],
                    "quality_score": s["quality"]["score"],
                    "quality_passed": s["quality"]["passed"],
                }
            )

    md = [
        f"# llama.cpp CUDA Benchmark: `{args.run_name}`",
        "",
        f"- **Model**: `{args.model_gguf.name}` + `{args.mmproj_gguf.name}` (`ngl={args.ngl}`, `fa={args.flash_attn}`)",
        f"- **OVERALL (6 Image/Doc Samples)**: avg_prompt_eval=`{overall['avg_prompt_eval_ms']} ms`, "
        f"weighted_decode_tps=`{overall['weighted_decode_tps']} tok/s`, weighted_tpot=`{overall['weighted_tpot_ms']} ms`, "
        f"avg_e2e=`{overall['avg_model_e2e_ms']} ms`, max_nvml=`{overall['max_nvml_used_peak_mb']} MiB`, "
        f"quality=`{overall['quality_avg_score']:.1%}`",
        "",
        "| Sample ID | Category | PromptTok | GenTok | Prompt+Vis (ms) | Decode TPS | TPOT (ms) | E2E (ms) | NVML Peak (MiB) | Quality |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in sample_summaries:
        md.append(
            f"| {s['id']} | {s['category']} | {s['prompt_tokens']} | {s['generated_tokens']} | "
            f"{s['prompt_eval_ms_mean']} | {s['decode_tps_mean']} | {s['tpot_ms_mean']} | "
            f"{s['model_e2e_ms_mean']} | {s['nvml_peak_mb']} | {s['quality']['score']:.0%} |"
        )
    (args.output_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[{args.run_name}] OVERALL: {overall}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
