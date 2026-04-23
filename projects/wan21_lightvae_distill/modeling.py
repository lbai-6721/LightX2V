from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import torch
from safetensors.torch import load_file

from lightx2v.models.video_encoders.hf.wan.vae import WanVAE_, _video_vae, convert_to_channels_last_3d


LOGGER = logging.getLogger(__name__)

WAN21_VAE_CFG = {
    "dim": 96,
    "z_dim": 16,
    "dim_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "attn_scales": [],
    "temperal_downsample": [False, True, True],
    "dropout": 0.0,
}

WAN21_MEAN = [
    -0.7571,
    -0.7089,
    -0.9113,
    0.1075,
    -0.1745,
    0.9653,
    -0.1517,
    1.5508,
    0.4134,
    -0.0715,
    0.5517,
    -0.3632,
    -0.1922,
    -0.9497,
    0.2503,
    -0.2921,
]

WAN21_STD = [
    2.8184,
    1.4541,
    2.3275,
    2.6558,
    1.2196,
    1.7708,
    2.6052,
    2.0743,
    3.2687,
    2.1526,
    2.8652,
    1.5579,
    1.6382,
    1.1253,
    2.8251,
    1.9160,
]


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


def get_wan21_scale(device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(WAN21_MEAN, device=device, dtype=dtype)
    inv_std = 1.0 / torch.tensor(WAN21_STD, device=device, dtype=dtype)
    return mean, inv_std


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def maybe_channels_last_3d(model: torch.nn.Module, enabled: bool) -> None:
    if enabled:
        convert_to_channels_last_3d(model)


def load_model_state_dict(path: str) -> Dict[str, torch.Tensor]:
    suffix = Path(path).suffix.lower()
    if suffix == ".safetensors":
        return load_file(path, device="cpu")

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint payload in {path}")

    if "model_state_dict" in payload and isinstance(payload["model_state_dict"], dict):
        payload = payload["model_state_dict"]

    tensor_dict = {k: v for k, v in payload.items() if torch.is_tensor(v)}
    if not tensor_dict:
        raise ValueError(f"No tensor state dict found in {path}")
    return tensor_dict


def slice_tensor_to_shape(source: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    if source.ndim != len(target_shape):
        raise ValueError(f"Cannot slice tensor of ndim={source.ndim} to shape {tuple(target_shape)}")
    for src_dim, tgt_dim in zip(source.shape, target_shape):
        if src_dim < tgt_dim:
            raise ValueError(f"Source shape {tuple(source.shape)} is smaller than target shape {tuple(target_shape)}")
    slices = tuple(slice(0, tgt_dim) for tgt_dim in target_shape)
    return source[slices].clone()


def slice_teacher_state_dict(teacher_state: Dict[str, torch.Tensor], student_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    sliced_state: Dict[str, torch.Tensor] = {}
    exact_keys = 0
    sliced_keys = 0
    skipped_keys = []

    for key, target_tensor in student_state.items():
        source_tensor = teacher_state.get(key)
        if source_tensor is None:
            skipped_keys.append(key)
            continue

        if source_tensor.shape == target_tensor.shape:
            sliced_state[key] = source_tensor.to(dtype=target_tensor.dtype).clone()
            exact_keys += 1
            continue

        try:
            sliced_state[key] = slice_tensor_to_shape(source_tensor, target_tensor.shape).to(dtype=target_tensor.dtype)
            sliced_keys += 1
        except ValueError:
            skipped_keys.append(key)

    LOGGER.info(
        "Student init from teacher prepared: exact=%d sliced=%d skipped=%d",
        exact_keys,
        sliced_keys,
        len(skipped_keys),
    )
    if skipped_keys:
        LOGGER.info("Skipped keys during teacher slicing: %s", ", ".join(skipped_keys[:20]))
    return sliced_state


def build_teacher_model(
    checkpoint_path: str,
    device: torch.device,
    dtype: torch.dtype,
    channels_last_3d: bool,
    z_dim: int = 16,
) -> torch.nn.Module:
    teacher = _video_vae(
        pretrained_path=checkpoint_path,
        z_dim=z_dim,
        cpu_offload=False,
        dtype=dtype,
        pruning_rate=0.0,
    )
    maybe_channels_last_3d(teacher, channels_last_3d)
    teacher = teacher.to(device=device, dtype=dtype)
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher


def build_student_model(
    teacher_checkpoint: str,
    device: torch.device,
    student_dtype: torch.dtype,
    channels_last_3d: bool,
    pruning_rate: float = 0.75,
    z_dim: int = 16,
    student_init_checkpoint: str | None = None,
    init_strategy: str = "slice_teacher",
) -> torch.nn.Module:
    student_cfg = dict(WAN21_VAE_CFG)
    student_cfg["z_dim"] = z_dim
    student_cfg["pruning_rate"] = pruning_rate

    student = WanVAE_(**student_cfg)
    maybe_channels_last_3d(student, channels_last_3d)

    if student_init_checkpoint:
        student_state = load_model_state_dict(student_init_checkpoint)
        missing, unexpected = student.load_state_dict(student_state, strict=False)
        if missing or unexpected:
            raise ValueError(
                f"Exact student init failed for {student_init_checkpoint}. "
                f"Missing={missing}, unexpected={unexpected}"
            )
        LOGGER.info("Loaded exact student init from %s", student_init_checkpoint)
    elif init_strategy == "slice_teacher":
        teacher_state = load_model_state_dict(teacher_checkpoint)
        sliced_state = slice_teacher_state_dict(teacher_state, student.state_dict())
        missing, unexpected = student.load_state_dict(sliced_state, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys during sliced init: {unexpected}")
        LOGGER.info("Initialized student from sliced teacher weights; remaining random keys=%d", len(missing))
    elif init_strategy == "random":
        LOGGER.info("Using random student initialization")
    else:
        raise ValueError(f"Unsupported init_strategy: {init_strategy}")

    student = student.to(device=device, dtype=student_dtype)
    return student


def vae_forward(model: torch.nn.Module, video_ntchw: torch.Tensor) -> Dict[str, torch.Tensor]:
    model = unwrap_model(model)
    param = next(model.parameters())
    scale = get_wan21_scale(param.device, param.dtype)

    video_ncthw = video_ntchw.transpose(1, 2).contiguous()
    video_ncthw = video_ncthw.mul(2.0).sub(1.0)

    mu, log_var = model.encode(video_ncthw, scale, return_mu=True)
    recon = model.decode(mu, scale).clamp_(-1.0, 1.0)
    recon = recon.mul(0.5).add(0.5).clamp_(0.0, 1.0)

    return {
        "mu": mu,
        "log_var": log_var,
        "recon": recon.transpose(1, 2).contiguous(),
    }


def kl_loss(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    mu = mu.float()
    log_var = log_var.float()
    return (-0.5 * (1.0 + log_var - mu.pow(2) - log_var.exp())).mean()
