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
from PIL import Image
from torch.utils.data import Dataset


DEFAULT_METAWORLD_ROOT = "/mnt/cpfs/yangboxue/vla/wm4vla/data/dataset/lerobot/metaworld_mt50"
IMAGE_KEY = "observation.image"
MAX_RETRIES = 16
TEMPORAL_COMPRESSION = 4
SEQUENCE_LENGTH = 1 + TEMPORAL_COMPRESSION

_BILINEAR = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR


def _decode_image(cell, height: int, width: int, data_root: Path) -> np.ndarray:
    if not isinstance(cell, dict):
        raise TypeError(f"Expected dict image cell, got {type(cell)}")

    raw = cell.get("bytes")
    if isinstance(raw, (bytes, bytearray)):
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    else:
        image_path = cell.get("path")
        if not isinstance(image_path, str):
            raise ValueError(f"Unexpected image cell format: {list(cell.keys())}")
        path = Path(image_path)
        if not path.is_absolute():
            path = data_root / path
        image = Image.open(path).convert("RGB")

    if image.size != (width, height):
        image = image.resize((width, height), _BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def _read_fps(data_root: Path) -> float:
    info_file = data_root / "meta" / "info.json"
    if not info_file.exists():
        return 80.0
    info = json.loads(info_file.read_text())
    return float(info.get("fps", 80.0))


class MetaWorldFutureObsDataset(Dataset):
    """MetaWorld LeRobot parquet dataset for LightVAE future-observation distillation.

    Each sample reads one single-camera episode window and builds a 5-frame
    pseudo-video:

      [obs_t, obs_{t+delay}, obs_{t+delay}, obs_{t+delay}, obs_{t+delay}]

    This mirrors the temporal layout used by the action-conditioned world-model
    MetaWorld dataset, while returning the plain float video tensor expected by
    this LightVAE trainer.
    """

    def __init__(
        self,
        data_root: str = DEFAULT_METAWORLD_ROOT,
        delay_min: int = 5,
        delay_max: int = 8,
        height: int = 256,
        width: int = 256,
        task_indices: Sequence[int] | None = None,
        mode: str = "train",
        val_ratio: float = 0.1,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if mode not in ("train", "val"):
            raise ValueError(f"mode must be 'train' or 'val', got {mode!r}")
        if delay_min < 1:
            raise ValueError(f"delay_min must be positive, got {delay_min}")
        if delay_max < delay_min:
            raise ValueError(f"delay_max must be >= delay_min, got {delay_max} < {delay_min}")

        self.data_root = Path(data_root)
        self.delay_min = int(delay_min)
        self.delay_max = int(delay_max)
        self.height = int(height)
        self.width = int(width)
        self.sequence_length = SEQUENCE_LENGTH
        self.task_indices = set(task_indices) if task_indices is not None else None
        self.mode = mode
        self.fps = _read_fps(self.data_root)

        self._windows = self._build_windows(val_ratio=val_ratio, seed=seed)
        if not self._windows:
            task_filter = f", task_indices={sorted(self.task_indices)}" if self.task_indices else ""
            raise RuntimeError(
                f"No valid MetaWorld windows found under {self.data_root} "
                f"(mode={mode}, delay=[{self.delay_min},{self.delay_max}]{task_filter})."
            )

        task_filter = f", task_indices={sorted(self.task_indices)}" if self.task_indices else ""
        print(
            f"[MetaWorldFutureObsDataset] mode={mode}: {len(self._windows):,} windows "
            f"(delay=[{self.delay_min},{self.delay_max}]{task_filter}, "
            f"size={self.height}x{self.width}, data_root={self.data_root})"
        )

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str | int | float]:
        for attempt in range(MAX_RETRIES):
            try:
                return self._load_sample(index)
            except Exception:
                warnings.warn(f"[MetaWorldFutureObsDataset] error at index={index} (attempt {attempt})")
                warnings.warn(traceback.format_exc())
                index = int(np.random.randint(len(self)))
        return self._load_sample(index)

    def _build_windows(self, val_ratio: float, seed: int) -> List[tuple[Path, int, int]]:
        data_dir = self.data_root / "data"
        if not data_dir.exists():
            raise FileNotFoundError(f"MetaWorld data directory not found: {data_dir}")

        parquet_files = sorted(data_dir.glob("chunk-*/*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No MetaWorld parquet files found under {data_dir}/chunk-*")

        episode_infos: List[tuple[Path, int, int, int]] = []
        for file_path in parquet_files:
            df_meta = pd.read_parquet(file_path, columns=["episode_index", "frame_index", "task_index"])
            for episode_index, ep_df in df_meta.groupby("episode_index", sort=False):
                task_index = int(ep_df["task_index"].iloc[0])
                episode_infos.append((file_path, int(episode_index), task_index, len(ep_df)))

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(episode_infos))
        n_val = max(1, int(len(episode_infos) * val_ratio)) if val_ratio > 0 else 0
        val_set = set(perm[:n_val].tolist())

        windows: List[tuple[Path, int, int]] = []
        for i, (file_path, episode_index, task_index, total_frames) in enumerate(episode_infos):
            is_val = i in val_set
            if is_val != (self.mode == "val"):
                continue
            if self.task_indices is not None and task_index not in self.task_indices:
                continue

            max_valid_start = total_frames - self.delay_max
            for start_t in range(max_valid_start):
                windows.append((file_path, episode_index, start_t))

        return windows

    def _load_sample(self, index: int) -> Dict[str, torch.Tensor | str | int | float]:
        file_path, episode_index, start_t = self._windows[index]
        delay = int(np.random.randint(self.delay_min, self.delay_max + 1))
        pred_t = start_t + delay

        df = pd.read_parquet(file_path, columns=["episode_index", "frame_index", "task_index", IMAGE_KEY])
        ep_df = (
            df[df["episode_index"] == episode_index]
            .sort_values("frame_index")
            .reset_index(drop=True)
        )
        if pred_t >= len(ep_df):
            raise IndexError(f"pred_t={pred_t} out of episode length {len(ep_df)}")

        obs_t = _decode_image(ep_df[IMAGE_KEY].iloc[start_t], self.height, self.width, self.data_root)
        obs_pred = _decode_image(ep_df[IMAGE_KEY].iloc[pred_t], self.height, self.width, self.data_root)

        frames = np.stack([obs_t, obs_pred, obs_pred, obs_pred, obs_pred], axis=0)
        video = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0

        task_index = int(ep_df["task_index"].iloc[0]) if "task_index" in ep_df.columns else -1

        return {
            "video": video,
            "path": str(file_path),
            "delay": delay,
            "start_t": start_t,
            "pred_t": pred_t,
            "episode_index": episode_index,
            "task_index": task_index,
            "fps": self.fps,
        }


def collate_metaworld_batch(batch: List[Dict[str, torch.Tensor | str | int | float]]) -> Dict[str, torch.Tensor | List[str]]:
    videos = torch.stack([item["video"] for item in batch], dim=0)
    return {
        "video": videos,
        "path": [item["path"] for item in batch],
        "delay": torch.tensor([item["delay"] for item in batch], dtype=torch.long),
        "start_t": torch.tensor([item["start_t"] for item in batch], dtype=torch.long),
        "pred_t": torch.tensor([item["pred_t"] for item in batch], dtype=torch.long),
        "episode_index": torch.tensor([item["episode_index"] for item in batch], dtype=torch.long),
        "task_index": torch.tensor([item["task_index"] for item in batch], dtype=torch.long),
        "fps": torch.tensor([item["fps"] for item in batch], dtype=torch.float32),
    }
