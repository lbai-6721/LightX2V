from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from loguru import logger

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import imageio.v3 as iio
except ImportError:
    iio = None

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import decord

    decord.bridge.set_bridge("torch")
except ImportError:
    decord = None


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Wan2.1 LightVAE reconstruction quality and encode/decode latency.")
    parser.add_argument("inputs", nargs="+", help="Input image/video files, or directories containing them.")
    parser.add_argument("--checkpoint", "-c", required=True, help="Path to exported LightVAE weights, e.g. exports/lightvae_latest.safetensors.")
    parser.add_argument("--output_dir", default=None, help="Directory for reconstructed outputs. Defaults to each input file's directory.")
    parser.add_argument("--device", default="cuda", help='Device, e.g. "cuda", "cuda:0", "cpu".')
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--warmup_iters", type=int, default=1, help="Unmeasured encode+decode iterations before timing.")
    parser.add_argument("--recursive", action="store_true", help="Recursively scan input directories.")
    parser.add_argument("--max_frames", type=int, default=0, help="For videos, read at most this many sampled frames. 0 means all frames.")
    parser.add_argument("--frame_stride", type=int, default=1, help="For videos, keep every Nth frame.")
    parser.add_argument("--no_auto_crop", action="store_true", help="Disable cropping to VAE-compatible temporal/spatial sizes.")
    return parser.parse_args()


def parse_dtype(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[key]


def synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def timed_call(label: str, device: torch.device, fn):
    # CUDA/MPS kernels are asynchronous. Synchronize before and after timing.
    synchronize_device(device)
    start = time.perf_counter()
    output = fn()
    synchronize_device(device)
    elapsed = time.perf_counter() - start
    logger.info(f"{label}: {elapsed:.4f}s")
    return output, elapsed


def collect_inputs(inputs: Iterable[str], recursive: bool) -> list[Path]:
    files: list[Path] = []
    for raw_input in inputs:
        path = Path(raw_input).expanduser()
        if path.is_dir():
            children = path.rglob("*") if recursive else path.iterdir()
            files.extend(sorted(child for child in children if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS))
        elif path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)
        else:
            logger.warning(f"Skip unsupported or missing input: {path}")
    if not files:
        raise SystemExit("No supported image/video inputs found.")
    return files


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def read_image(path: Path) -> tuple[torch.Tensor, float | None]:
    if Image is not None:
        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
            data = image.tobytes()
        tensor = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        video = tensor.view(height, width, 3).permute(2, 0, 1).contiguous()[None, None]
        return video, None
    elif cv2 is not None:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not load image: {path}")
        array = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        video = torch.from_numpy(array).permute(2, 0, 1).contiguous()[None, None]
        return video, None
    else:
        raise RuntimeError("No image backend available. Install pillow or opencv-python.")


def read_video(path: Path, max_frames: int, frame_stride: int) -> tuple[torch.Tensor, float | None]:
    if decord is not None:
        return read_video_with_decord(path, max_frames=max_frames, frame_stride=frame_stride)
    if iio is not None:
        return read_video_with_imageio(path, max_frames=max_frames, frame_stride=frame_stride)
    if cv2 is not None:
        return read_video_with_cv2(path, max_frames=max_frames, frame_stride=frame_stride)
    raise RuntimeError("No video backend available. Install decord, imageio[ffmpeg], or opencv-python.")


def read_video_with_decord(path: Path, max_frames: int, frame_stride: int) -> tuple[torch.Tensor, float | None]:
    reader = decord.VideoReader(str(path))
    indices = list(range(0, len(reader), frame_stride))
    if max_frames > 0:
        indices = indices[:max_frames]
    if not indices:
        raise RuntimeError(f"No frames decoded from video: {path}")
    frames = reader.get_batch(indices)
    if frames.ndim == 4 and frames.shape[-1] == 3:
        frames = frames.permute(0, 3, 1, 2).contiguous()
    else:
        raise RuntimeError(f"Unsupported decord frame shape: {tuple(frames.shape)}")
    fps = None
    try:
        fps = reader.get_avg_fps()
    except Exception:
        pass
    return frames[None], fps


def normalize_frame_array(frame):
    if frame.ndim == 2:
        frame = frame[:, :, None].repeat(3, axis=2)
    if frame.shape[-1] == 4:
        frame = frame[..., :3]
    if frame.shape[-1] != 3:
        raise RuntimeError(f"Unsupported frame shape: {frame.shape}")
    return frame


def read_video_with_imageio(path: Path, max_frames: int, frame_stride: int) -> tuple[torch.Tensor, float | None]:
    frames = []
    for frame_idx, frame in enumerate(iio.imiter(str(path))):
        if frame_idx % frame_stride != 0:
            continue
        frame = normalize_frame_array(frame)
        frames.append(torch.from_numpy(frame).permute(2, 0, 1).contiguous())
        if max_frames > 0 and len(frames) >= max_frames:
            break

    if not frames:
        raise RuntimeError(f"No frames decoded from video: {path}")

    fps = None
    try:
        metadata = iio.immeta(str(path))
        fps = metadata.get("fps")
    except Exception:
        pass
    return torch.stack(frames, dim=0)[None], fps


def read_video_with_cv2(path: Path, max_frames: int, frame_stride: int) -> tuple[torch.Tensor, float | None]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not load video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % frame_stride == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(torch.from_numpy(frame).permute(2, 0, 1).contiguous())
            if max_frames > 0 and len(frames) >= max_frames:
                break
        frame_idx += 1
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from video: {path}")
    return torch.stack(frames, dim=0)[None], fps


def crop_to_vae_shape(video: torch.Tensor, auto_crop: bool) -> torch.Tensor:
    _, t, _, h, w = video.shape
    valid_t = ((t - 1) // 4) * 4 + 1
    valid_h = (h // 8) * 8
    valid_w = (w // 8) * 8

    if valid_t < 1 or valid_h < 8 or valid_w < 8:
        raise ValueError(f"Input is too small for Wan VAE: T={t}, H={h}, W={w}")

    is_valid = valid_t == t and valid_h == h and valid_w == w
    if is_valid:
        return video

    if not auto_crop:
        raise ValueError(
            f"Input shape T={t}, H={h}, W={w} is not VAE-compatible. "
            "Need (T-1)%4==0 and H/W divisible by 8, or remove --no_auto_crop."
        )

    top = (h - valid_h) // 2
    left = (w - valid_w) // 2
    logger.info(f"Auto-crop input from T={t}, H={h}, W={w} to T={valid_t}, H={valid_h}, W={valid_w}")
    return video[:, :valid_t, :, top : top + valid_h, left : left + valid_w].contiguous()


def encode_mu(vae: WanVAE, video_ntchw: torch.Tensor, scale) -> torch.Tensor:
    video_ncthw = video_ntchw.transpose(1, 2).contiguous()
    video_ncthw = video_ncthw.mul(2.0).sub(1.0)
    return vae.model.encode(video_ncthw, scale)


def decode_latents(vae: WanVAE, latents: torch.Tensor, scale) -> torch.Tensor:
    recon_ncthw = vae.model.decode(latents, scale).clamp_(-1.0, 1.0)
    return recon_ncthw.mul(0.5).add(0.5).clamp_(0.0, 1.0).transpose(1, 2).contiguous()


def compute_metrics(recon: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    recon = recon.float()
    target = target.float()
    l1 = F.l1_loss(recon, target).item()
    mse = F.mse_loss(recon, target).item()
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
    return {"l1": l1, "mse": mse, "psnr": psnr}


def output_path_for(input_path: Path, output_dir: Path | None, index: int, image_input: bool) -> Path:
    suffix = ".png" if image_input else ".mp4"
    name = f"{input_path.name}.reconstructed_{index}{suffix}"
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir / name
    return input_path.with_name(name)


def tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    return bytes(tensor.contiguous().view(-1).tolist())


def save_image(path: Path, frame_chw: torch.Tensor) -> None:
    frame_hwc = frame_chw.permute(1, 2, 0).contiguous()
    if Image is not None:
        height, width = int(frame_hwc.shape[0]), int(frame_hwc.shape[1])
        Image.frombytes("RGB", (width, height), tensor_to_bytes(frame_hwc)).save(path)
        return
    if cv2 is not None:
        frame_hwc = frame_hwc.numpy()
        ok = cv2.imwrite(str(path), cv2.cvtColor(frame_hwc, cv2.COLOR_RGB2BGR))
        if ok:
            return
    raise RuntimeError("No image writer available. Install pillow or opencv-python.")


def save_video(path: Path, frames_tchw: torch.Tensor, fps: float | None) -> None:
    fps = float(fps) if fps and fps > 0 else 30.0
    frames_thwc = frames_tchw.permute(0, 2, 3, 1).contiguous()
    if iio is not None:
        try:
            iio.imwrite(str(path), frames_thwc.numpy(), fps=fps)
            return
        except Exception as exc:
            if cv2 is None:
                raise RuntimeError(f"imageio failed to write video {path}. Install imageio[ffmpeg] or opencv-python.") from exc
            logger.warning(f"imageio failed to write video; falling back to cv2: {exc}")

    if cv2 is None:
        raise RuntimeError("No video writer available. Install imageio[ffmpeg] or opencv-python.")

    height, width = int(frames_tchw.shape[-2]), int(frames_tchw.shape[-1])
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video writer: {path}")
    for frame_hwc in frames_thwc:
        writer.write(cv2.cvtColor(frame_hwc.numpy(), cv2.COLOR_RGB2BGR))
    writer.release()


def main() -> None:
    args = parse_args()
    from lightx2v.models.video_encoders.hf.wan.vae import WanVAE
    from modeling import get_wan21_scale

    checkpoint = Path(args.checkpoint).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    if args.frame_stride < 1:
        raise ValueError("--frame_stride must be >= 1")
    if args.warmup_iters < 0:
        raise ValueError("--warmup_iters must be >= 0")

    device = torch.device(args.device)
    dtype = parse_dtype(args.dtype)
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else None
    input_paths = collect_inputs(args.inputs, recursive=args.recursive)

    logger.info(f"Loading Wan2.1 LightVAE from {checkpoint}")
    vae = WanVAE(vae_path=str(checkpoint), dtype=dtype, device=device, use_lightvae=True)
    vae.model.eval()
    scale = get_wan21_scale(device, dtype)

    records = []
    for idx, input_path in enumerate(input_paths):
        image_input = is_image(input_path)
        logger.info(f"Evaluating {'image' if image_input else 'video'}: {input_path}")

        if image_input:
            video_cpu, fps = read_image(input_path)
        else:
            video_cpu, fps = read_video(input_path, max_frames=args.max_frames, frame_stride=args.frame_stride)

        video_cpu = crop_to_vae_shape(video_cpu, auto_crop=not args.no_auto_crop)
        num_frames = int(video_cpu.shape[1])
        video = video_cpu.to(device=device, dtype=dtype).div(255.0)
        logger.info(f"Input tensor: N={video.shape[0]}, T={video.shape[1]}, C={video.shape[2]}, H={video.shape[3]}, W={video.shape[4]}")

        with torch.inference_mode():
            for warmup_idx in range(args.warmup_iters):
                warmup_latents = encode_mu(vae, video, scale)
                _ = decode_latents(vae, warmup_latents, scale)
                synchronize_device(device)
                logger.info(f"Warmup iteration {warmup_idx + 1}/{args.warmup_iters} finished")

            latents, encode_time = timed_call("Encode time", device, lambda: encode_mu(vae, video, scale))
            recon, decode_time = timed_call("Decode time", device, lambda: decode_latents(vae, latents, scale))

        metrics = compute_metrics(recon, video)
        total_time = encode_time + decode_time
        logger.info(
            "Result: "
            f"l1={metrics['l1']:.6f}, mse={metrics['mse']:.6f}, psnr={metrics['psnr']:.2f}dB, "
            f"encode={encode_time:.4f}s ({encode_time / num_frames * 1000.0:.2f}ms/frame), "
            f"decode={decode_time:.4f}s ({decode_time / num_frames * 1000.0:.2f}ms/frame), "
            f"total={total_time:.4f}s ({total_time / num_frames * 1000.0:.2f}ms/frame)"
        )

        recon_u8 = recon.clamp(0.0, 1.0).mul(255.0).round().byte().cpu()
        out_path = output_path_for(input_path, output_dir, idx, image_input=image_input)
        if image_input:
            save_image(out_path, recon_u8[0, 0])
        else:
            save_video(out_path, recon_u8[0], fps=fps)
        logger.info(f"Saved reconstruction: {out_path}")

        records.append(
            {
                **metrics,
                "frames": num_frames,
                "encode_time": encode_time,
                "decode_time": decode_time,
                "total_time": total_time,
            }
        )

    total_frames = sum(record["frames"] for record in records)
    avg_l1 = sum(record["l1"] for record in records) / len(records)
    avg_mse = sum(record["mse"] for record in records) / len(records)
    avg_psnr = sum(record["psnr"] for record in records) / len(records)
    total_encode = sum(record["encode_time"] for record in records)
    total_decode = sum(record["decode_time"] for record in records)
    logger.info(
        "Summary: "
        f"files={len(records)}, frames={total_frames}, "
        f"avg_l1={avg_l1:.6f}, avg_mse={avg_mse:.6f}, avg_psnr={avg_psnr:.2f}dB, "
        f"encode={total_encode:.4f}s ({total_encode / total_frames * 1000.0:.2f}ms/frame), "
        f"decode={total_decode:.4f}s ({total_decode / total_frames * 1000.0:.2f}ms/frame)"
    )


if __name__ == "__main__":
    main()
