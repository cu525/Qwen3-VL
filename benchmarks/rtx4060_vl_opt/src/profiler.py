"""Stage-level CUDA timing profiler (Vision Encoder, TTFT, TPOT, E2E) and VRAM tracker."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

import psutil
import torch
from transformers.generation.streamers import BaseStreamer

try:
    import pynvml

    PYNVML_AVAILABLE = True
except Exception:
    PYNVML_AVAILABLE = False


@dataclass
class MemorySnapshot:
    torch_allocated_before_mb: float
    torch_allocated_peak_mb: float
    torch_reserved_peak_mb: float
    nvml_used_before_mb: float | None
    nvml_used_peak_mb: float | None
    nvml_used_after_mb: float | None
    nvml_total_mb: float | None
    nvml_sampling_interval_ms: float | None
    process_rss_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunTimingMetrics:
    preprocess_ms: float
    vision_encoder_ms: float
    vision_encoder_calls: int
    llm_prefill_ms: float
    ttft_ms: float
    decode_ms: float
    model_e2e_ms: float
    total_e2e_ms: float
    input_tokens: int
    visual_tokens: int
    text_tokens: int
    generated_tokens: int
    decode_tokens: int
    tpot_ms: float | None
    decode_tps: float | None
    e2e_tps: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VisionEncoderProfiler:
    """Measures exact GPU kernel time spent inside Qwen3-VL's visual encoder via CUDA events."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self._handles: list[Any] = []
        self._events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._cpu_spans: list[tuple[float, float]] = []
        self._pending_start_event: torch.cuda.Event | None = None
        self._pending_cpu_start: float | None = None
        self._use_cuda = torch.cuda.is_available() and any(p.is_cuda for p in model.parameters())

    def _find_visual_module(self) -> torch.nn.Module:
        if hasattr(self.model, "model") and hasattr(self.model.model, "visual"):
            return self.model.model.visual
        if hasattr(self.model, "visual"):
            return self.model.visual
        raise AttributeError("Could not locate `visual` encoder module on model.")

    def _pre_hook(self, _module: torch.nn.Module, _inputs: Any) -> None:
        if self._use_cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self._pending_start_event = ev
        else:
            self._pending_cpu_start = time.perf_counter()

    def _post_hook(self, _module: torch.nn.Module, _inputs: Any, _outputs: Any) -> None:
        if self._use_cuda and self._pending_start_event is not None:
            end_ev = torch.cuda.Event(enable_timing=True)
            end_ev.record()
            self._events.append((self._pending_start_event, end_ev))
            self._pending_start_event = None
        elif self._pending_cpu_start is not None:
            self._cpu_spans.append((self._pending_cpu_start, time.perf_counter()))
            self._pending_cpu_start = None

    def reset(self) -> None:
        self._events.clear()
        self._cpu_spans.clear()
        self._pending_start_event = None
        self._pending_cpu_start = None

    def __enter__(self) -> "VisionEncoderProfiler":
        visual = self._find_visual_module()
        self.reset()
        self._handles.append(visual.register_forward_pre_hook(self._pre_hook))
        self._handles.append(visual.register_forward_hook(self._post_hook))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def elapsed_ms(self) -> tuple[float, int]:
        """Must be called after `torch.cuda.synchronize()`."""
        if self._use_cuda:
            total_ms = sum(s.elapsed_time(e) for s, e in self._events)
            return float(total_ms), len(self._events)
        total_ms = sum((e - s) * 1000.0 for s, e in self._cpu_spans)
        return float(total_ms), len(self._cpu_spans)


class TTFTStreamer(BaseStreamer):
    """Zero-per-step-sync streamer that synchronizes GPU ONLY on the first generated token.

    HuggingFace `model.generate(..., streamer=streamer)` invokes `put(input_ids)` once with
    the prompt before prefill, and then invokes `put(next_tokens)` once per generated token.
    Synchronizing only on the 1st generated token yields exact TTFT without introducing
    per-token host-device stalls during autoregressive decoding.
    """

    def __init__(self, use_cuda: bool = True) -> None:
        self.use_cuda = use_cuda
        self._saw_prompt = False
        self.first_token_time: float | None = None
        self.end_time: float | None = None
        self.generated_steps: int = 0

    def put(self, value: torch.Tensor) -> None:
        if not self._saw_prompt:
            self._saw_prompt = True
            return

        self.generated_steps += 1
        if self.first_token_time is None:
            if self.use_cuda and torch.cuda.is_available():
                torch.cuda.synchronize()
            self.first_token_time = time.perf_counter()

    def end(self) -> None:
        if self.use_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        self.end_time = time.perf_counter()


class MemoryTracker:
    """Tracks PyTorch CUDA allocator peaks + whole-GPU NVML polling + host process RSS."""

    def __init__(self, device_index: int = 0, sample_interval_ms: float = 20.0) -> None:
        self.device_index = device_index
        self.sample_interval_ms = sample_interval_ms
        self._proc = psutil.Process(os.getpid())
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml_handle: Any = None
        self._nvml_total_mb: float | None = None
        self._nvml_before_mb: float | None = None
        self._nvml_peak_mb: float | None = None
        self._torch_before_mb: float = 0.0

    def _query_nvml_mb(self) -> float | None:
        if self._nvml_handle is None:
            return None
        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
            return mem.used / (1024.0 * 1024.0)
        except Exception:
            return None

    def _poll_loop(self) -> None:
        interval_s = self.sample_interval_ms / 1000.0
        while not self._stop_evt.is_set():
            val = self._query_nvml_mb()
            if val is not None and (self._nvml_peak_mb is None or val > self._nvml_peak_mb):
                self._nvml_peak_mb = val
            self._stop_evt.wait(interval_s)

    def __enter__(self) -> "MemoryTracker":
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device_index)
            torch.cuda.reset_peak_memory_stats(self.device_index)
            self._torch_before_mb = torch.cuda.memory_allocated(self.device_index) / (1024.0 * 1024.0)

        if PYNVML_AVAILABLE and torch.cuda.is_available():
            try:
                pynvml.nvmlInit()
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                self._nvml_total_mb = mem.total / (1024.0 * 1024.0)
                self._nvml_before_mb = mem.used / (1024.0 * 1024.0)
                self._nvml_peak_mb = self._nvml_before_mb
                self._stop_evt.clear()
                self._thread = threading.Thread(target=self._poll_loop, daemon=True)
                self._thread.start()
            except Exception:
                self._nvml_handle = None
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.snapshot = self._finalize()

    def _finalize(self) -> MemorySnapshot:
        if self._thread is not None:
            self._stop_evt.set()
            self._thread.join(timeout=1.0)
            self._thread = None

        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device_index)
            alloc_peak = torch.cuda.max_memory_allocated(self.device_index) / (1024.0 * 1024.0)
            res_peak = torch.cuda.max_memory_reserved(self.device_index) / (1024.0 * 1024.0)
        else:
            alloc_peak = 0.0
            res_peak = 0.0

        nvml_after = self._query_nvml_mb()
        if nvml_after is not None and (self._nvml_peak_mb is None or nvml_after > self._nvml_peak_mb):
            self._nvml_peak_mb = nvml_after

        if self._nvml_handle is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_handle = None

        rss_mb = self._proc.memory_info().rss / (1024.0 * 1024.0)
        return MemorySnapshot(
            torch_allocated_before_mb=round(self._torch_before_mb, 2),
            torch_allocated_peak_mb=round(alloc_peak, 2),
            torch_reserved_peak_mb=round(res_peak, 2),
            nvml_used_before_mb=round(self._nvml_before_mb, 2) if self._nvml_before_mb is not None else None,
            nvml_used_peak_mb=round(self._nvml_peak_mb, 2) if self._nvml_peak_mb is not None else None,
            nvml_used_after_mb=round(nvml_after, 2) if nvml_after is not None else None,
            nvml_total_mb=round(self._nvml_total_mb, 2) if self._nvml_total_mb is not None else None,
            nvml_sampling_interval_ms=self.sample_interval_ms if self._nvml_total_mb is not None else None,
            process_rss_mb=round(rss_mb, 2),
        )


def compute_timing_metrics(
    *,
    preprocess_ms: float,
    vision_ms: float,
    vision_calls: int,
    t_gen_start: float,
    t_first_token: float | None,
    t_gen_end: float,
    input_tokens: int,
    visual_tokens: int,
    generated_tokens: int,
) -> RunTimingMetrics:
    """Compute consistent stage latency and throughput metrics.

    Convention:
    - `ttft_ms`: time from start of `model.generate()` to first generated token (includes
      Vision Encoder + LLM Prefill + 1st token sampling).
    - `decode_tokens`: `max(0, generated_tokens - 1)` (the 1st token is attributed to prefill/TTFT).
    - `decode_ms`: time from 1st generated token to completion of last token.
    - `tpot_ms` / `decode_tps`: defined only when `decode_tokens > 0` and `decode_ms > 0`.
    """
    model_e2e_ms = max(0.0, (t_gen_end - t_gen_start) * 1000.0)
    total_e2e_ms = preprocess_ms + model_e2e_ms

    if generated_tokens <= 0 or t_first_token is None:
        ttft_ms = model_e2e_ms
        decode_ms = 0.0
        decode_tokens = 0
    else:
        ttft_ms = max(0.0, (t_first_token - t_gen_start) * 1000.0)
        decode_tokens = max(0, generated_tokens - 1)
        decode_ms = max(0.0, (t_gen_end - t_first_token) * 1000.0) if decode_tokens > 0 else 0.0

    llm_prefill_ms = max(0.0, ttft_ms - vision_ms)
    tpot_ms = (decode_ms / decode_tokens) if (decode_tokens > 0 and decode_ms > 0.0) else None
    decode_tps = (decode_tokens / (decode_ms / 1000.0)) if (decode_tokens > 0 and decode_ms > 0.0) else None
    e2e_tps = (generated_tokens / (model_e2e_ms / 1000.0)) if (generated_tokens > 0 and model_e2e_ms > 0.0) else None

    return RunTimingMetrics(
        preprocess_ms=round(preprocess_ms, 3),
        vision_encoder_ms=round(vision_ms, 3),
        vision_encoder_calls=vision_calls,
        llm_prefill_ms=round(llm_prefill_ms, 3),
        ttft_ms=round(ttft_ms, 3),
        decode_ms=round(decode_ms, 3),
        model_e2e_ms=round(model_e2e_ms, 3),
        total_e2e_ms=round(total_e2e_ms, 3),
        input_tokens=int(input_tokens),
        visual_tokens=int(visual_tokens),
        text_tokens=int(max(0, input_tokens - visual_tokens)),
        generated_tokens=int(generated_tokens),
        decode_tokens=int(decode_tokens),
        tpot_ms=round(tpot_ms, 3) if tpot_ms is not None else None,
        decode_tps=round(decode_tps, 3) if decode_tps is not None else None,
        e2e_tps=round(e2e_tps, 3) if e2e_tps is not None else None,
    )
