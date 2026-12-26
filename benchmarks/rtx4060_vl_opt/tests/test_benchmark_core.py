"""Unit tests for the RTX 4060 Qwen3-VL benchmark suite."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

BENCH_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BENCH_DIR.parent.parent
MANIFEST_PATH = BENCH_DIR / "configs" / "testset_manifest.json"

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from src.dataset import load_manifest, sample_video_frames_pyav  # noqa: E402
from src.profiler import (  # noqa: E402
    TTFTStreamer,
    VisionEncoderProfiler,
    compute_timing_metrics,
)
from src.quality import evaluate_output_quality  # noqa: E402
from src.runner_hf import parse_args, validate_args, write_outputs  # noqa: E402


def test_manifest_integrity_and_sha256():
    raw, samples = load_manifest(MANIFEST_PATH, REPO_ROOT, verify_hashes=True)
    assert raw["source"]["license"] == "Apache-2.0"
    assert len(samples) == 9
    cats = {s.category for s in samples}
    assert cats == {"image_understanding", "document_ocr", "short_video"}


def test_pyav_video_sampling_deterministic():
    _, samples = load_manifest(MANIFEST_PATH, REPO_ROOT, verify_hashes=False, categories=["short_video"])
    vid_path = samples[0].media_path
    frames_a, meta_a = sample_video_frames_pyav(vid_path, num_frames=8)
    frames_b, meta_b = sample_video_frames_pyav(vid_path, num_frames=8)
    assert len(frames_a) == 8
    assert frames_a[0].mode == "RGB"
    assert meta_a["frames_indices"] == meta_b["frames_indices"]
    with pytest.raises(ValueError):
        sample_video_frames_pyav(vid_path, num_frames=1)


def test_ttft_streamer_and_timing_metrics():
    streamer = TTFTStreamer(use_cuda=False)
    t_start = time.perf_counter()
    # 1st put is prompt
    streamer.put(torch.tensor([[1, 2, 3, 4]]))
    assert streamer.first_token_time is None
    assert streamer.generated_steps == 0

    time.sleep(0.01)
    # 1st generated token
    streamer.put(torch.tensor([10]))
    t_first = streamer.first_token_time
    assert t_first is not None
    assert streamer.generated_steps == 1

    # 3 more decode tokens
    for tok in (11, 12, 13):
        time.sleep(0.005)
        streamer.put(torch.tensor([tok]))
    streamer.end()

    metrics = compute_timing_metrics(
        preprocess_ms=12.0,
        vision_ms=4.0,
        vision_calls=1,
        t_gen_start=t_start,
        t_first_token=streamer.first_token_time,
        t_gen_end=streamer.end_time,
        input_tokens=100,
        visual_tokens=64,
        generated_tokens=4,
    )
    assert metrics.decode_tokens == 3
    assert metrics.text_tokens == 36
    assert metrics.ttft_ms >= 9.0
    assert metrics.decode_ms > 0
    assert metrics.tpot_ms is not None and metrics.tpot_ms > 0
    assert metrics.decode_tps is not None and metrics.decode_tps > 0


def test_timing_metrics_single_token_immediate_eos():
    metrics = compute_timing_metrics(
        preprocess_ms=5.0,
        vision_ms=2.0,
        vision_calls=1,
        t_gen_start=10.0,
        t_first_token=10.05,
        t_gen_end=10.05,
        input_tokens=50,
        visual_tokens=30,
        generated_tokens=1,
    )
    assert metrics.decode_tokens == 0
    assert metrics.decode_ms == 0.0
    assert metrics.tpot_ms is None
    assert metrics.decode_tps is None
    assert metrics.ttft_ms == pytest.approx(50.0, abs=0.1)


def test_vision_encoder_profiler_cpu_hook():
    class DummyVisual(torch.nn.Module):
        def forward(self, x):
            return x * 2

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.visual = DummyVisual()
            self.lin = torch.nn.Linear(4, 4)

    m = DummyModel()
    with VisionEncoderProfiler(m) as prof:
        _ = m.model.visual(torch.randn(2, 4))
        _ = m.model.visual(torch.randn(2, 4))
    ms, calls = prof.elapsed_ms()
    assert calls == 2
    assert ms >= 0.0


def test_quality_scoring_aliases_and_chinese():
    res = evaluate_output_quality(
        "这份文档是 2013年第4期，椭圆方程为 x^2/4 + y^2 = 1，由吴丽华提供。",
        [["2013年第4期"], ["x^2/4", "x²/4"], ["吴丽华"]],
    )
    assert res.passed is True
    assert res.score == 1.0

    res_partial = evaluate_output_quality("The total is 17000 IDR.", [["cinnamon sugar"], ["17,000", "17000"]])
    assert res_partial.passed is False
    assert res_partial.score == 0.5
    assert res_partial.missing_groups == [["cinnamon sugar"]]


def test_cli_validation_rejects_invalid_params():
    with pytest.raises(ValueError):
        validate_args(parse_args(["--repeats", "0"]))
    with pytest.raises(ValueError):
        validate_args(parse_args(["--min-pixels", "500000", "--max-pixels", "100000"]))
    with pytest.raises(ValueError):
        validate_args(parse_args(["--video-num-frames", "1"]))


def test_write_outputs_creates_nested_directory(tmp_path: Path):
    target = tmp_path / "nested" / "new_run"
    payload = {
        "schema_version": "1.0.0",
        "timestamp_utc": "2026-12-26T00:00:00Z",
        "config": {
            "run_name": "unit_test",
            "model_path": "dummy",
            "dtype": "bf16",
            "quant": "none",
            "attn_impl": "sdpa",
            "sdpa_backend": "auto",
            "min_pixels": None,
            "max_pixels": None,
            "video_num_frames": 8,
            "max_new_tokens": 16,
            "ignore_eos": False,
            "warmup": 0,
            "repeats": 1,
        },
        "model_load": {"all_on_cuda": True, "param_dtypes": ["torch.bfloat16"]},
        "overall": {
            "num_samples": 1,
            "avg_visual_tokens": 64,
            "avg_vision_encoder_ms": 10.0,
            "avg_llm_prefill_ms": 20.0,
            "avg_ttft_ms": 30.0,
            "weighted_decode_tps": 50.0,
            "weighted_tpot_ms": 20.0,
            "avg_model_e2e_ms": 200.0,
            "max_torch_allocated_peak_mb": 4500.0,
            "max_torch_reserved_peak_mb": 4800.0,
            "max_nvml_used_peak_mb": 6000.0,
            "quality_avg_score": 1.0,
            "quality_pass_rate": 1.0,
        },
        "by_category": {},
        "samples": [
            {
                "id": "s1",
                "category": "image_understanding",
                "modality": "image",
                "visual_tokens": 64,
                "input_tokens": 80,
                "generated_tokens": 10,
                "timing": {
                    "preprocess_ms": {"mean": 5.0, "std": 0.0},
                    "vision_encoder_ms": {"mean": 10.0, "std": 0.0},
                    "llm_prefill_ms": {"mean": 20.0, "std": 0.0},
                    "ttft_ms": {"mean": 30.0, "std": 0.0},
                    "decode_ms": {"mean": 170.0, "std": 0.0},
                    "model_e2e_ms": {"mean": 200.0, "std": 0.0},
                    "total_e2e_ms": {"mean": 205.0, "std": 0.0},
                    "tpot_ms": {"mean": 18.889, "std": 0.0},
                    "decode_tps": {"mean": 52.941, "std": 0.0},
                },
                "memory_peak": {
                    "torch_allocated_peak_mb": 4500.0,
                    "torch_reserved_peak_mb": 4800.0,
                    "nvml_used_peak_mb": 6000.0,
                },
                "quality": {"score": 1.0, "passed": True},
            }
        ],
    }
    write_outputs(target, payload)
    assert (target / "summary.json").is_file()
    assert (target / "samples.csv").is_file()
    assert (target / "report.md").is_file()


def test_experiments_yaml_and_matrix_dry_run():
    import yaml
    from scripts.run_matrix import DEFAULT_CONFIG, build_commands

    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cmds = build_commands(
        config=cfg,
        stages=["all"],
        python_exe=sys.executable,
        model_dir=Path("dummy_model"),
        gguf_dir=Path("dummy_gguf"),
        results_dir=Path("dummy_results"),
    )
    names = [n for n, _ in cmds]
    assert "baseline_bf16_sdpa" in names
    assert "opt_3_1_img_maxpix_512" in names
    assert "opt_3_2_bnb_nf4" in names
    assert "opt_3_3_sdpa_memeff_p512" in names
    assert "opt_3_4_llamacpp_q4_p512" in names
    assert len(cmds) == 19


def test_llamacpp_helpers_port_and_image_encoding():
    from src.runner_llamacpp import _encode_image_data_uri, _pick_free_port

    port = _pick_free_port(0)
    assert 1024 <= port <= 65535
    _, samples = load_manifest(MANIFEST_PATH, REPO_ROOT, verify_hashes=False, sample_ids=["doc_03_math_zh"])
    uri, (w, h) = _encode_image_data_uri(samples[0].media_path, max_pixels=524288)
    assert uri.startswith("data:image/jpeg;base64,")
    assert w * h <= 600000
    assert w % 32 == 0 and h % 32 == 0


def test_plot_results_reads_json_without_hardcoding(tmp_path: Path):
    from scripts.plot_results import DEFAULT_RESULTS_DIR, export_master_table, plot_fig1_vision_pareto

    if not (DEFAULT_RESULTS_DIR / "baseline_bf16_sdpa" / "summary.json").is_file():
        pytest.skip("Baseline results not present")
    fig_path = plot_fig1_vision_pareto(DEFAULT_RESULTS_DIR, tmp_path)
    assert fig_path.is_file() and fig_path.stat().st_size > 10_000
    csv_p, md_p = export_master_table(DEFAULT_RESULTS_DIR)
    assert csv_p.is_file() and md_p.is_file()
