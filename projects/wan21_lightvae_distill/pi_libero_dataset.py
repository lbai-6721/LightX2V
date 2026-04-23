from __future__ import annotations

import io
import json
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


DEFAULT_PI_LIBERO_ROOT = "/home/kyji/storage_net/tmp/lbai/cosmos-predict2.5/physical-intelligence/libero"
DEFAULT_CAMERA_KEYS = ("image", "wrist_image")
MAX_RETRIES = 16
TEMPORAL_COMPRESSION = 4
SEQUENCE_LENGTH = 1 + TEMPORAL_COMPRESSION
FIXED_DELAY = 8

PI_LIBERO_BENCHMARK_TASKS = {
    "libero_10": tuple(range(0, 10)),
    "libero_goal": tuple(range(10, 20)),
    "libero_object": tuple(range(20, 30)),
    "libero_spatial": tuple(range(30, 40)),
}


def _decode_image(cell) -> np.ndarray:
    if isinstance(cell, dict):
        raw = cell.get("bytes") or cell.get("path")
        if isinstance(raw, (bytes, bytearray)):
            return np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
        raise ValueError(f"Unexpected image cell format: {list(cell.keys())}")
    raise TypeError(f"Expected dict image cell, got {type(cell)}")


def _resolve_task_filter(
    benchmark: str | None,
    task_indices: Sequence[int] | None,
) -> set[int] | None:
    benchmark_tasks = None
    if benchmark is not None:
        if benchmark not in PI_LIBERO_BENCHMARK_TASKS:
            valid = ", ".join(sorted(PI_LIBERO_BENCHMARK_TASKS))
            raise ValueError(f"Unknown benchmark {benchmark!r}; valid benchmarks: {valid}")
        benchmark_tasks = set(PI_LIBERO_BENCHMARK_TASKS[benchmark])

    explicit_tasks = set(task_indices) if task_indices is not None else None
    if benchmark_tasks is None:
        return explicit_tasks
    if explicit_tasks is None:
        return benchmark_tasks
    return benchmark_tasks & explicit_tasks


class PILiberoFutureObsDataset(Dataset):
    """PI Libero parquet dataset aligned with the world-model delay sampling pattern.

    Each sample is one camera view from one episode window:
    - source frame: t
    - target frame: t + 8
    - delay: fixed at 8

    The returned video is a 5-frame pseudo-video:
      [obs_t, obs_t+8, obs_t+8, obs_t+8, obs_t+8]

    This matches the temporal layout used by the referenced world-model dataset.
    """

    def __init__(
        self,
        data_root: str = DEFAULT_PI_LIBERO_ROOT,
        delay_min: int = FIXED_DELAY,
        delay_max: int = FIXED_DELAY,
        height: int = 256,
        width: int = 256,
        camera_keys: Sequence[str] = DEFAULT_CAMERA_KEYS,
        task_indices: Sequence[int] | None = None,
        benchmark: str | None = None,
    ) -> None:
        super().__init__()

        # Kept in the signature for existing configs; PI Libero always uses delay=8.
        _ = (delay_min, delay_max)
        self.data_root = Path(data_root)
        self.delay = FIXED_DELAY
        self.delay_min = FIXED_DELAY
        self.delay_max = FIXED_DELAY
        self.height = int(height)
        self.width = int(width)
        self.sequence_length = SEQUENCE_LENGTH
        self.camera_keys = tuple(camera_keys)
        self.task_indices = _resolve_task_filter(benchmark=benchmark, task_indices=task_indices)
        self.benchmark = benchmark

        data_dir = self.data_root / "data"
        if not data_dir.exists():
            raise FileNotFoundError(f"PI Libero data directory not found: {data_dir}")

        episode_files = sorted(data_dir.glob("chunk-*/episode_*.parquet"))
        if not episode_files:
            raise FileNotFoundError(f"No episode parquet files found under {data_dir}")

        self._windows: List[tuple[Path, int, str]] = []
        for file_path in episode_files:
            df_meta = pd.read_parquet(file_path, columns=["task_index"])
            if self.task_indices is not None:
                task_index = int(df_meta["task_index"].iloc[0])
                if task_index not in self.task_indices:
                    continue

            total_frames = len(df_meta)
            max_valid_start = total_frames - self.delay
            for start_t in range(max_valid_start):
                for camera_key in self.camera_keys:
                    self._windows.append((file_path, start_t, camera_key))

        if not self._windows:
            raise RuntimeError(
                f"No valid PI Libero windows found with delay range [{self.delay_min}, {self.delay_max}] "
                f"under {data_dir}"
            )

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str | int]:
        for attempt in range(MAX_RETRIES):
            try:
                return self._load_sample(index)
            except Exception:
                warnings.warn(f"[PILiberoFutureObsDataset] error at index={index} (attempt {attempt})")
                warnings.warn(traceback.format_exc())
                index = int(np.random.randint(len(self)))
        return self._load_sample(index)

    def _load_sample(self, index: int) -> Dict[str, torch.Tensor | str | int]:
        file_path, start_t, camera_key = self._windows[index]
        delay = self.delay
        pred_t = start_t + delay

        df = pd.read_parquet(file_path)
        obs_t = _decode_image(df[camera_key].iloc[start_t])
        obs_pred = _decode_image(df[camera_key].iloc[pred_t])

        frames = np.stack([obs_t, obs_pred, obs_pred, obs_pred, obs_pred], axis=0)
        video = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        video = F.interpolate(video, size=(self.height, self.width), mode="bilinear", align_corners=False)

        episode_index = int(df["episode_index"].iloc[0]) if "episode_index" in df.columns else -1
        task_index = int(df["task_index"].iloc[0]) if "task_index" in df.columns else -1

        return {
            "video": video,
            "path": str(file_path),
            "camera_key": camera_key,
            "delay": delay,
            "start_t": start_t,
            "pred_t": pred_t,
            "episode_index": episode_index,
            "task_index": task_index,
        }


def collate_pi_libero_batch(batch: List[Dict[str, torch.Tensor | str | int]]) -> Dict[str, torch.Tensor | List[str] | List[int]]:
    videos = torch.stack([item["video"] for item in batch], dim=0)
    return {
        "video": videos,
        "path": [item["path"] for item in batch],
        "camera_key": [item["camera_key"] for item in batch],
        "delay": torch.tensor([item["delay"] for item in batch], dtype=torch.long),
        "start_t": torch.tensor([item["start_t"] for item in batch], dtype=torch.long),
        "pred_t": torch.tensor([item["pred_t"] for item in batch], dtype=torch.long),
        "episode_index": torch.tensor([item["episode_index"] for item in batch], dtype=torch.long),
        "task_index": torch.tensor([item["task_index"] for item in batch], dtype=torch.long),
    }
