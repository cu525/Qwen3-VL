"""One-click environment, hardware, CUDA, and testset readiness checker."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil
import torch

BENCH_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BENCH_DIR.parent.parent
DEFAULT_MANIFEST = BENCH_DIR / "configs" / "testset_manifest.json"
DEFAULT_MODEL_DIR = REPO_ROOT.parent / "artifacts" / "models" / "Qwen3-VL-2B-Instruct"


def _pkg_version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return None


def _git_rev(repo: Path) -> str | None:
    try:
        return (
            subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True)
            .strip()
        )
    except Exception:
        return None


def collect_env_info(model_path: Path | None = None, manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    gpu_info: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        gpu_info.update(
            {
                "device_name": props.name,
                "compute_capability": list(torch.cuda.get_device_capability(0)),
                "total_vram_mb": round(total_b / (1024**2), 2),
                "free_vram_mb": round(free_b / (1024**2), 2),
                "used_vram_mb": round((total_b - free_b) / (1024**2), 2),
                "torch_cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                "fp8_e4m3fn_dtype": hasattr(torch, "float8_e4m3fn"),
                "sdpa_flash_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
                "sdpa_mem_efficient_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
                "sdpa_math_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
            }
        )
        try:
            import pynvml

            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            gpu_info["driver_version"] = pynvml.nvmlSystemGetDriverVersion()
            gpu_info["power_limit_w"] = round(pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0, 1)
            gpu_info["temperature_c"] = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            pynvml.nvmlShutdown()
        except Exception as e:
            gpu_info["nvml_error"] = str(e)

    packages = {
        pkg: _pkg_version(pkg)
        for pkg in [
            "torch",
            "torchvision",
            "transformers",
            "accelerate",
            "huggingface_hub",
            "safetensors",
            "qwen_vl_utils",
            "PIL",
            "av",
            "pynvml",
            "bitsandbytes",
            "torchao",
            "flash_attn",
            "triton",
            "pandas",
            "matplotlib",
            "pytest",
            "yaml",
        ]
    }

    model_status: dict[str, Any] = {"path": str(model_path) if model_path else None, "ready": False}
    if model_path and model_path.is_dir():
        has_cfg = (model_path / "config.json").is_file()
        shards = list(model_path.glob("*.safetensors"))
        model_status["ready"] = bool(has_cfg and shards)
        model_status["safetensors_files"] = [s.name for s in shards]
        model_status["total_weights_mb"] = round(sum(s.stat().st_size for s in shards) / (1024**2), 2)
        prov = model_path / "_download_provenance.json"
        if prov.is_file():
            model_status["provenance"] = json.loads(prov.read_text(encoding="utf-8"))

    testset_status: dict[str, Any] = {"manifest": str(manifest_path), "ready": False}
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        missing = [
            s["id"] for s in data.get("samples", []) if not (REPO_ROOT / s["relative_path"]).is_file()
        ]
        testset_status["num_samples"] = len(data.get("samples", []))
        testset_status["missing_samples"] = missing
        testset_status["ready"] = len(missing) == 0

    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "cpu_model": platform.processor(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "repo_root": str(REPO_ROOT),
        "repo_commit": _git_rev(REPO_ROOT),
        "gpu": gpu_info,
        "packages": packages,
        "model": model_status,
        "testset": testset_status,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Check RTX 4060 Qwen3-VL benchmark environment.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON snapshot.")
    args = parser.parse_args()

    info = collect_env_info(model_path=args.model_path, manifest_path=args.manifest)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== RTX 4060 Qwen3-VL Benchmark Environment Check ===")
    print(f"OS / Python : {info['os']} | Python {info['python_version']}")
    print(f"CPU / RAM   : {info['cpu_cores_physical']}C/{info['cpu_cores_logical']}T | "
          f"{info['ram_available_gb']:.1f}/{info['ram_total_gb']:.1f} GB RAM free")
    gpu = info["gpu"]
    if gpu.get("cuda_available"):
        print(
            f"GPU         : {gpu['device_name']} (sm_{gpu['compute_capability'][0]}{gpu['compute_capability'][1]}, "
            f"Driver {gpu.get('driver_version', 'N/A')}, CUDA {gpu['torch_cuda_version']})"
        )
        print(
            f"VRAM        : {gpu['free_vram_mb']:.0f} MiB free / {gpu['total_vram_mb']:.0f} MiB total "
            f"(used {gpu['used_vram_mb']:.0f} MiB)"
        )
        print(
            f"Capabilities: BF16={gpu['bf16_supported']}, FP8={gpu['fp8_e4m3fn_dtype']}, "
            f"SDPA(Flash={gpu['sdpa_flash_enabled']}, MemEff={gpu['sdpa_mem_efficient_enabled']})"
        )
    else:
        print("GPU         : CUDA NOT AVAILABLE")

    req_pkgs = ["torch", "torchvision", "transformers", "accelerate", "qwen_vl_utils", "av", "pynvml", "pytest"]
    missing_req = [p for p in req_pkgs if info["packages"].get(p) is None]
    opt_pkgs = ["bitsandbytes", "torchao", "flash_attn", "triton"]
    print("Core Pkgs   : " + ", ".join(f"{p}={info['packages'].get(p)}" for p in req_pkgs))
    print("Opt Pkgs    : " + ", ".join(f"{p}={info['packages'].get(p) or 'N/A'}" for p in opt_pkgs))
    print(f"Testset     : ready={info['testset']['ready']} ({info['testset'].get('num_samples', 0)} samples)")
    print(
        f"Model       : ready={info['model']['ready']} "
        f"({info['model'].get('total_weights_mb', 0)} MiB @ {info['model']['path']})"
    )

    if gpu.get("cuda_available") and gpu.get("free_vram_mb", 0) < 5200:
        print("[WARN] Free VRAM < 5200 MiB; close GPU-heavy desktop apps before formal BF16 runs.")

    if missing_req:
        print(f"[FAIL] Missing required packages: {missing_req}")
        return 1
    if not info["testset"]["ready"]:
        print(f"[FAIL] Missing testset media: {info['testset'].get('missing_samples')}")
        return 1
    print("[OK] Core environment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
