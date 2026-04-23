from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

try:
    import decord

    decord.bridge.set_bridge("torch")
except ImportError:
    decord = None

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import imageio.v3 as iio
except ImportError:
    iio = None


DEFAULT_VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".webm")


def _resolve_video_path(raw_path: str, data_root: Path) -> str:
    path = Path(raw_path)
    if path.is_absolute():
        return str(path)
    return str(data_root / path)


def discover_videos(data_root: str, video_extensions: Sequence[str]) -> List[Dict[str, str]]:
    root = Path(data_root)
    exts = {ext.lower() for ext in video_extensions} or set(DEFAULT_VIDEO_EXTENSIONS)
    samples: List[Dict[str, str]] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in exts:
            samples.append({"video_path": str(path)})
    return samples


def load_manifest(manifest_path: str, data_root: str) -> List[Dict[str, str]]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict):
        payload = payload.get("samples", [])
    if not isinstance(payload, list):
        raise ValueError("Manifest must be a list or a dict with a 'samples' field.")

    root = Path(data_root)
    samples: List[Dict[str, str]] = []
    for item in payload:
        if isinstance(item, str):
            samples.append({"video_path": _resolve_video_path(item, root)})
            continue
        if not isinstance(item, dict) or "video_path" not in item:
            raise ValueError("Each manifest item must be a string path or an object with 'video_path'.")
        sample = dict(item)
        sample["video_path"] = _resolve_video_path(sample["video_path"], root)
        samples.append(sample)
    return samples


def sample_frame_indices(total_frames: int, num_frames: int, frame_stride: int, random_clip: bool) -> List[int]:
    if total_frames <= 0:
        raise ValueError("Video contains no frames.")

    clip_span = 1 + (num_frames - 1) * frame_stride
    if total_frames >= clip_span:
        max_start = total_frames - clip_span
        start = random.randint(0, max_start) if random_clip else max_start // 2
        return [start + i * frame_stride for i in range(num_frames)]

    return [min(i * frame_stride, total_frames - 1) for i in range(num_frames)]


def _read_frames_with_decord(video_path: str, frame_indices: List[int]) -> torch.Tensor:
    if decord is None:
        raise RuntimeError("decord is not available")
    reader = decord.VideoReader(video_path)
    frames = reader.get_batch(frame_indices).permute(0, 3, 1, 2).float() / 255.0
    return frames


def _read_frames_with_cv2(video_path: str, frame_indices: List[int]) -> torch.Tensor:
    if cv2 is None:
        raise RuntimeError("cv2 is not available")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frames = []
    try:
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Failed to read frame {idx} from {video_path}")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
            frames.append(tensor)
    finally:
        cap.release()

    return torch.stack(frames, dim=0)


def _read_frames_with_imageio(video_path: str, frame_indices: List[int]) -> torch.Tensor:
    if iio is None:
        raise RuntimeError("imageio.v3 is not available")

    all_frames = list(iio.imiter(video_path))
    if not all_frames:
        raise RuntimeError(f"Video contains no frames: {video_path}")

    frames = []
    for idx in frame_indices:
        frame = all_frames[idx]
        tensor = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
        frames.append(tensor)
    return torch.stack(frames, dim=0)


def load_video_frames(video_path: str, num_frames: int, frame_stride: int, random_clip: bool) -> torch.Tensor:
    if decord is not None:
        reader = decord.VideoReader(video_path)
        total_frames = len(reader)
        frame_indices = sample_frame_indices(total_frames, num_frames, frame_stride, random_clip)
        return reader.get_batch(frame_indices).permute(0, 3, 1, 2).float() / 255.0

    if cv2 is not None:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        frame_indices = sample_frame_indices(total_frames, num_frames, frame_stride, random_clip)
        return _read_frames_with_cv2(video_path, frame_indices)

    if iio is not None:
        all_frames = list(iio.imiter(video_path))
        total_frames = len(all_frames)
        frame_indices = sample_frame_indices(total_frames, num_frames, frame_stride, random_clip)
        frames = []
        for idx in frame_indices:
            frame = all_frames[idx]
            frames.append(torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0)
        return torch.stack(frames, dim=0)

    raise RuntimeError("No video backend available. Install decord, opencv-python, or imageio.")


class LightVAEVideoDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        manifest: str | None,
        num_frames: int,
        frame_stride: int,
        height: int,
        width: int,
        random_clip: bool = True,
        video_extensions: Sequence[str] = DEFAULT_VIDEO_EXTENSIONS,
    ) -> None:
        super().__init__()
        self.data_root = data_root
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.height = height
        self.width = width
        self.random_clip = random_clip
        self.video_extensions = tuple(video_extensions) or DEFAULT_VIDEO_EXTENSIONS

        if manifest:
            self.samples = load_manifest(manifest, data_root)
        else:
            self.samples = discover_videos(data_root, self.video_extensions)

        if not self.samples:
            raise ValueError("No videos found for training.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        sample = self.samples[index]
        video_path = sample["video_path"]
        frames = load_video_frames(
            video_path=video_path,
            num_frames=self.num_frames,
            frame_stride=self.frame_stride,
            random_clip=self.random_clip,
        )
        frames = F.interpolate(frames, size=(self.height, self.width), mode="bilinear", align_corners=False)
        return {
            "video": frames,
            "path": video_path,
        }


def collate_batch(batch: List[Dict[str, torch.Tensor | str]]) -> Dict[str, torch.Tensor | List[str]]:
    videos = torch.stack([item["video"] for item in batch], dim=0)
    paths = [item["path"] for item in batch]
    return {
        "video": videos,
        "path": paths,
    }
