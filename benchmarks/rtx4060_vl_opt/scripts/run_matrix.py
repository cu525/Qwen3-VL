"""One-click matrix orchestrator for reproducing Stage 2 & Stage 3 Qwen3-VL experiments."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

BENCH_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BENCH_DIR.parent.parent
DEFAULT_CONFIG = BENCH_DIR / "configs" / "experiments.yaml"
DEFAULT_MODEL_DIR = REPO_ROOT.parent / "artifacts" / "models" / "Qwen3-VL-2B-Instruct"
DEFAULT_GGUF_DIR = REPO_ROOT.parent / "artifacts" / "models" / "Qwen3-VL-2B-Instruct-GGUF"
DEFAULT_RESULTS_DIR = BENCH_DIR / "results"


def build_commands(
    config: dict[str, Any],
    stages: list[str],
    python_exe: str,
    model_dir: Path,
    gguf_dir: Path,
    results_dir: Path,
    llama_server: Path | None = None,
) -> list[tuple[str, list[str]]]:
    defaults = config.get("defaults", {})
    all_stages = config.get("stages", {})
    selected = list(all_stages.keys()) if "all" in stages else stages

    commands: list[tuple[str, list[str]]] = []
    for st in selected:
        if st not in all_stages:
            raise ValueError(f"Unknown stage '{st}'. Available: {list(all_stages.keys())}")
        for entry in all_stages[st]:
            name = entry["name"]
            runner = entry["runner"]
            out_dir = results_dir / name
            extra = [str(x) for x in entry.get("args", [])]

            if runner == "hf":
                cmd = [
                    python_exe,
                    str(BENCH_DIR / "src" / "runner_hf.py"),
                    "--model-path",
                    str(model_dir),
                    "--run-name",
                    name,
                    "--output-dir",
                    str(out_dir),
                    "--max-new-tokens",
                    str(defaults.get("max_new_tokens", 128)),
                    "--warmup",
                    str(defaults.get("warmup", 1)),
                    "--repeats",
                    str(defaults.get("repeats", 3)),
                    *extra,
                ]
            elif runner == "batch_hf":
                cmd = [
                    python_exe,
                    str(BENCH_DIR / "src" / "runner_batch_hf.py"),
                    "--model-path",
                    str(model_dir),
                    "--run-name",
                    name,
                    "--output-dir",
                    str(out_dir),
                    "--warmup",
                    str(defaults.get("warmup", 1)),
                    "--repeats",
                    str(defaults.get("repeats", 3)),
                    *extra,
                ]
            elif runner == "llamacpp":
                cmd = [
                    python_exe,
                    str(BENCH_DIR / "src" / "runner_llamacpp.py"),
                    "--model-gguf",
                    str(gguf_dir / entry["gguf_file"]),
                    "--mmproj-gguf",
                    str(gguf_dir / entry["mmproj_file"]),
                    "--run-name",
                    name,
                    "--output-dir",
                    str(out_dir),
                    "--max-new-tokens",
                    str(defaults.get("max_new_tokens", 128)),
                    "--warmup",
                    str(defaults.get("warmup", 1)),
                    "--repeats",
                    str(defaults.get("repeats", 3)),
                    *extra,
                ]
                if llama_server is not None:
                    cmd.extend(["--llama-server", str(llama_server)])
            else:
                raise ValueError(f"Unsupported runner '{runner}' for entry '{name}'")
            commands.append((name, cmd))
    return commands


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce Qwen3-VL RTX 4060 benchmark matrix.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--stage",
        nargs="+",
        default=["all"],
        help="Stages to run: all, baseline, 3.1, 3.2, 3.3, 3.4",
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--gguf-dir", type=Path, default=DEFAULT_GGUF_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--llama-server", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs with existing summary.json.")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    commands = build_commands(
        config=cfg,
        stages=args.stage,
        python_exe=sys.executable,
        model_dir=args.model_dir,
        gguf_dir=args.gguf_dir,
        results_dir=args.results_dir,
        llama_server=args.llama_server,
    )

    print(f"Planned {len(commands)} benchmark run(s) for stages={args.stage}:")
    for idx, (name, cmd) in enumerate(commands, 1):
        summary_file = args.results_dir / name / "summary.json"
        if args.skip_existing and summary_file.is_file():
            print(f"  [{idx}/{len(commands)}] SKIP {name} (already exists)")
            continue
        print(f"  [{idx}/{len(commands)}] {name}: {' '.join(cmd)}")
        if not args.dry_run:
            rc = subprocess.call(cmd)
            if rc != 0:
                print(f"[ERROR] Run '{name}' failed with exit code {rc}")
                return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
