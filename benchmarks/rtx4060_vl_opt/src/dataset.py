"""Standard testset loader, SHA256 verifier, and PyAV deterministic video frame sampler."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
from PIL import Image


@dataclass
class BenchmarkSample:
    id: str
    category: str
    modality: str
    media_path: Path
    relative_path: str
    sha256: str
    prompt: str
    expected_keyword_groups: list[list[str]]
    notes: str = ""


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(
    manifest_path: Path,
    repo_root: Path,
    verify_hashes: bool = True,
    categories: list[str] | None = None,
    sample_ids: list[str] | None = None,
) -> tuple[dict[str, Any], list[BenchmarkSample]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples: list[BenchmarkSample] = []

    for entry in raw["samples"]:
        if categories and entry["category"] not in categories:
            continue
        if sample_ids and entry["id"] not in sample_ids:
            continue

        media_path = (repo_root / entry["relative_path"]).resolve()
        if not media_path.is_file():
            raise FileNotFoundError(f"Testset media not found: {media_path}")

        if verify_hashes:
            actual = compute_sha256(media_path)
            if actual != entry["sha256"]:
                raise ValueError(
                    f"SHA256 mismatch for {entry['id']} ({media_path}): "
                    f"expected {entry['sha256']}, got {actual}"
                )

        samples.append(
            BenchmarkSample(
                id=entry["id"],
                category=entry["category"],
                modality=entry["modality"],
                media_path=media_path,
                relative_path=entry["relative_path"],
                sha256=entry["sha256"],
                prompt=entry["prompt"],
                expected_keyword_groups=entry.get("expected_keyword_groups", []),
                notes=entry.get("notes", ""),
            )
        )

    if not samples:
        raise ValueError("No benchmark samples selected after applying filters.")

    return raw, samples


def sample_video_frames_pyav(
    video_path: Path,
    num_frames: int = 8,
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Deterministically sample `num_frames` RGB PIL frames uniformly via PyAV.

    Using PyAV directly avoids reliance on `torchvision.io.read_video`, which was
    removed in torchvision 0.29+, and guarantees identical sampled frames across
    all optimization runs.
    """
    if num_frames < 2:
        raise ValueError(f"num_frames must be >= 2 for Qwen3-VL temporal_patch_size=2, got {num_frames}")

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        native_fps = float(stream.average_rate) if stream.average_rate else 3.0

        all_frames = [frame.to_image().convert("RGB") for frame in container.decode(video=0)]

    total = len(all_frames)
    if total == 0:
        raise RuntimeError(f"Decoded 0 video frames from {video_path}")

    if total <= num_frames:
        indices = list(range(total))
        if len(indices) % 2 == 1:
            indices.append(indices[-1])
    else:
        step = (total - 1) / (num_frames - 1)
        indices = [round(i * step) for i in range(num_frames)]

    sampled = [all_frames[idx] for idx in indices]
    duration_sec = total / native_fps if native_fps > 0 else float(total)
    effective_fps = len(sampled) / duration_sec if duration_sec > 0 else native_fps

    video_meta = {
        "total_num_frames": total,
        "fps": native_fps,
        "frames_indices": indices,
        "duration_sec": round(duration_sec, 3),
        "effective_sample_fps": round(effective_fps, 4),
    }
    return sampled, video_meta


def build_hf_messages(
    sample: BenchmarkSample,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    video_num_frames: int = 8,
    video_max_pixels: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Qwen3-VL chat messages and return media metadata for logging."""
    if sample.modality == "image":
        with Image.open(sample.media_path) as im:
            img = im.convert("RGB")
            orig_w, orig_h = img.size

        img_item: dict[str, Any] = {"type": "image", "image": img}
        if min_pixels is not None:
            img_item["min_pixels"] = min_pixels
        if max_pixels is not None:
            img_item["max_pixels"] = max_pixels

        messages = [
            {
                "role": "user",
                "content": [
                    img_item,
                    {"type": "text", "text": sample.prompt},
                ],
            }
        ]
        meta = {
            "modality": "image",
            "orig_width": orig_w,
            "orig_height": orig_h,
            "orig_pixels": orig_w * orig_h,
        }
        return messages, meta

    if sample.modality == "video":
        frames, vid_meta = sample_video_frames_pyav(sample.media_path, num_frames=video_num_frames)
        orig_w, orig_h = frames[0].size
        vid_item: dict[str, Any] = {
            "type": "video",
            "video": frames,
            "sample_fps": vid_meta["effective_sample_fps"],
        }
        if min_pixels is not None:
            vid_item["min_pixels"] = min_pixels
        if video_max_pixels is not None:
            vid_item["max_pixels"] = video_max_pixels
        elif max_pixels is not None:
            vid_item["max_pixels"] = max_pixels

        messages = [
            {
                "role": "user",
                "content": [
                    vid_item,
                    {"type": "text", "text": sample.prompt},
                ],
            }
        ]
        meta = {
            "modality": "video",
            "orig_width": orig_w,
            "orig_height": orig_h,
            "sampled_frames": len(frames),
            **vid_meta,
        }
        return messages, meta

    raise ValueError(f"Unsupported modality: {sample.modality}")
