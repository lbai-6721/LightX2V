from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset import DEFAULT_VIDEO_EXTENSIONS, LightVAEVideoDataset, collate_batch
from metaworld_dataset import DEFAULT_METAWORLD_ROOT, MetaWorldFutureObsDataset, collate_metaworld_batch
from modeling import build_student_model, build_teacher_model, kl_loss, parse_dtype, unwrap_model, vae_forward
from pi_libero_dataset import DEFAULT_PI_LIBERO_ROOT, DEFAULT_CAMERA_KEYS, PILiberoFutureObsDataset, collate_pi_libero_batch


LOGGER = logging.getLogger("wan21_lightvae_distill")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a pruned Wan2.1 LightVAE student from a Wan2.1 teacher.")
    parser.add_argument("--config", type=str, required=True, help="Path to a JSON config file.")
    parser.add_argument("--resume", type=str, default=None, help="Optional training checkpoint override.")
    return parser.parse_args()


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def setup_logging(rank: int) -> None:
    level = logging.INFO if rank == 0 else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def barrier() -> None:
    if is_distributed():
        dist.barrier()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_distributed(runtime_cfg: Dict[str, Any]) -> torch.device:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    requested_device = runtime_cfg.get("device", "cuda")

    if world_size <= 1:
        if requested_device == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    backend = runtime_cfg.get("ddp_backend")
    if not backend:
        backend = "nccl" if torch.cuda.is_available() else "gloo"

    if not dist.is_initialized():
        dist.init_process_group(backend=backend)

    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def autocast_context(device: torch.device, enabled: bool, amp_dtype: torch.dtype):
    if not enabled or device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def create_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def export_student_weights(model: torch.nn.Module, output_path: Path, export_dtype: torch.dtype) -> None:
    state_dict = unwrap_model(model).state_dict()
    export_state = {}
    for key, value in state_dict.items():
        export_state[key] = value.detach().to(dtype=export_dtype, device="cpu").contiguous()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(export_state, str(output_path))


def save_training_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.cuda.amp.GradScaler | None,
    config: Dict[str, Any],
    global_step: int,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": unwrap_model(model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "global_step": global_step,
        "config": config,
    }
    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()
    torch.save(checkpoint, output_path)


def load_training_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.cuda.amp.GradScaler | None,
    checkpoint_path: str,
    device: torch.device,
) -> int:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    unwrap_model(model).load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return int(checkpoint.get("global_step", 0))


def compute_losses(
    student_out: Dict[str, torch.Tensor],
    teacher_out: Dict[str, torch.Tensor],
    target_video: torch.Tensor,
    loss_cfg: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    student_mu = student_out["mu"].float()
    teacher_mu = teacher_out["mu"].float()
    student_log_var = student_out["log_var"].float()
    teacher_log_var = teacher_out["log_var"].float()
    student_recon = student_out["recon"].float()
    teacher_recon = teacher_out["recon"].float()
    target_video = target_video.float()

    latent_mu = F.mse_loss(student_mu, teacher_mu)
    latent_logvar = F.mse_loss(student_log_var, teacher_log_var)
    recon_l1 = F.l1_loss(student_recon, target_video)
    recon_mse = F.mse_loss(student_recon, target_video)
    teacher_recon_l1 = F.l1_loss(student_recon, teacher_recon)
    kl = kl_loss(student_mu, student_log_var)

    total = (
        loss_cfg.get("latent_mu_weight", 1.0) * latent_mu
        + loss_cfg.get("latent_logvar_weight", 0.0) * latent_logvar
        + loss_cfg.get("recon_l1_weight", 1.0) * recon_l1
        + loss_cfg.get("recon_mse_weight", 0.0) * recon_mse
        + loss_cfg.get("teacher_recon_weight", 0.0) * teacher_recon_l1
        + loss_cfg.get("kl_weight", 0.0) * kl
    )

    return {
        "total": total,
        "latent_mu": latent_mu,
        "latent_logvar": latent_logvar,
        "recon_l1": recon_l1,
        "recon_mse": recon_mse,
        "teacher_recon_l1": teacher_recon_l1,
        "kl": kl,
    }


def to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    output = dict(batch)
    output["video"] = batch["video"].to(device, non_blocking=True)
    for key in ("delay", "start_t", "pred_t", "episode_index", "task_index"):
        if key in batch and torch.is_tensor(batch[key]):
            output[key] = batch[key].to(device, non_blocking=True)
    return output


def build_dataset_and_collate(data_cfg: Dict[str, Any]):
    dataset_type = data_cfg.get("dataset_type", "video_dir")
    if dataset_type == "video_dir":
        dataset = LightVAEVideoDataset(
            data_root=data_cfg["data_root"],
            manifest=data_cfg.get("manifest"),
            num_frames=int(data_cfg["num_frames"]),
            frame_stride=int(data_cfg.get("frame_stride", 1)),
            height=int(data_cfg["height"]),
            width=int(data_cfg["width"]),
            random_clip=bool(data_cfg.get("random_clip", True)),
            video_extensions=tuple(data_cfg.get("video_extensions") or DEFAULT_VIDEO_EXTENSIONS),
        )
        return dataset, collate_batch

    if dataset_type == "pi_libero_delay":
        dataset = PILiberoFutureObsDataset(
            data_root=data_cfg.get("data_root", DEFAULT_PI_LIBERO_ROOT),
            delay_min=int(data_cfg.get("delay_min", 5)),
            delay_max=int(data_cfg.get("delay_max", 8)),
            height=int(data_cfg.get("height", 256)),
            width=int(data_cfg.get("width", 256)),
            camera_keys=tuple(data_cfg.get("camera_keys") or DEFAULT_CAMERA_KEYS),
            task_indices=data_cfg.get("task_indices"),
            benchmark=data_cfg.get("benchmark"),
        )
        return dataset, collate_pi_libero_batch

    if dataset_type == "metaworld_delay":
        dataset = MetaWorldFutureObsDataset(
            data_root=data_cfg.get("data_root", DEFAULT_METAWORLD_ROOT),
            delay_min=int(data_cfg.get("delay_min", 5)),
            delay_max=int(data_cfg.get("delay_max", 8)),
            height=int(data_cfg.get("height", 256)),
            width=int(data_cfg.get("width", 256)),
            task_indices=data_cfg.get("task_indices"),
            mode=data_cfg.get("mode", "train"),
            val_ratio=float(data_cfg.get("val_ratio", 0.1)),
            seed=int(data_cfg.get("split_seed", data_cfg.get("seed", 0))),
        )
        return dataset, collate_metaworld_batch

    raise ValueError(f"Unsupported dataset_type: {dataset_type}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    runtime_cfg = config["runtime"]
    device = setup_distributed(runtime_cfg)
    rank = get_rank()
    setup_logging(rank)

    seed_everything(int(config.get("seed", 42)) + rank)

    model_cfg = config["model"]
    train_cfg = config["train"]
    data_cfg = config["data"]
    loss_cfg = config["loss"]

    amp_dtype = parse_dtype(runtime_cfg.get("amp_dtype", "bfloat16"))
    teacher_dtype = parse_dtype(model_cfg.get("teacher_dtype", "bfloat16"))
    student_dtype = parse_dtype(model_cfg.get("student_dtype", "float32"))
    export_dtype = parse_dtype(model_cfg.get("export_dtype", "bfloat16"))
    use_amp = bool(runtime_cfg.get("use_amp", True)) and device.type == "cuda"
    use_grad_scaler = use_amp and amp_dtype == torch.float16
    channels_last_3d = bool(model_cfg.get("channels_last_3d", True))

    dataset, collate_fn = build_dataset_and_collate(data_cfg)

    sampler = DistributedSampler(dataset, shuffle=True) if is_distributed() else None
    dataloader = DataLoader(
        dataset,
        batch_size=int(train_cfg.get("batch_size", 1)),
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=int(train_cfg.get("num_workers", 4)),
        pin_memory=device.type == "cuda",
        persistent_workers=int(train_cfg.get("num_workers", 4)) > 0,
        collate_fn=collate_fn,
        drop_last=True,
    )

    teacher = build_teacher_model(
        checkpoint_path=model_cfg["teacher_checkpoint"],
        device=device,
        dtype=teacher_dtype,
        channels_last_3d=channels_last_3d,
        z_dim=int(model_cfg.get("z_dim", 16)),
    )
    student = build_student_model(
        teacher_checkpoint=model_cfg["teacher_checkpoint"],
        device=device,
        student_dtype=student_dtype,
        channels_last_3d=channels_last_3d,
        pruning_rate=float(model_cfg.get("pruning_rate", 0.75)),
        z_dim=int(model_cfg.get("z_dim", 16)),
        student_init_checkpoint=model_cfg.get("student_init_checkpoint"),
        init_strategy=model_cfg.get("init_strategy", "slice_teacher"),
    )
    student.train()

    if is_distributed():
        ddp_kwargs = {"device_ids": [device.index], "output_device": device.index} if device.type == "cuda" else {}
        student = DDP(student, **ddp_kwargs)

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        betas=tuple(train_cfg.get("betas", [0.9, 0.999])),
    )
    scheduler = create_scheduler(
        optimizer=optimizer,
        total_steps=int(train_cfg["total_steps"]),
        warmup_steps=int(train_cfg.get("warmup_steps", 0)),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)

    output_dir = Path(config["output_dir"])
    ckpt_dir = output_dir / "checkpoints"
    export_dir = output_dir / "exports"

    resume_path = args.resume or train_cfg.get("resume_from")
    global_step = 0
    if resume_path:
        global_step = load_training_checkpoint(
            model=student,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler if use_grad_scaler else None,
            checkpoint_path=resume_path,
            device=device,
        )
        LOGGER.info("Resumed from %s at global_step=%d", resume_path, global_step)

    grad_accum_steps = int(train_cfg.get("grad_accum_steps", 1))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    log_every = int(train_cfg.get("log_every", 10))
    save_every = int(train_cfg.get("save_every", 1000))
    total_steps = int(train_cfg["total_steps"])

    LOGGER.info("Starting training with %d samples on world_size=%d", len(dataset), get_world_size())
    optimizer.zero_grad(set_to_none=True)

    micro_step = 0
    epoch = 0
    start_time = time.time()
    while global_step < total_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)

        for batch in dataloader:
            if global_step >= total_steps:
                break

            micro_step += 1
            batch = to_device(batch, device)
            videos = batch["video"]

            with torch.no_grad():
                with autocast_context(device, use_amp, amp_dtype):
                    teacher_out = vae_forward(teacher, videos)

            with autocast_context(device, use_amp, amp_dtype):
                student_out = vae_forward(student, videos)
                loss_dict = compute_losses(student_out, teacher_out, videos, loss_cfg)
                scaled_loss = loss_dict["total"] / grad_accum_steps

            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if micro_step % grad_accum_steps != 0:
                continue

            if use_grad_scaler:
                scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)

            if use_grad_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1

            if is_main_process() and global_step % log_every == 0:
                elapsed = time.time() - start_time
                steps_per_sec = global_step / max(elapsed, 1e-6)
                delay_info = ""
                if "delay" in batch:
                    delay_min = int(batch["delay"].min().item())
                    delay_max = int(batch["delay"].max().item())
                    delay_info = f" delay=[{delay_min},{delay_max}]"
                LOGGER.info(
                    "step=%d total=%.6f latent_mu=%.6f latent_logvar=%.6f recon_l1=%.6f recon_mse=%.6f teacher_recon=%.6f kl=%.6f steps_per_sec=%.3f%s",
                    global_step,
                    loss_dict["total"].item(),
                    loss_dict["latent_mu"].item(),
                    loss_dict["latent_logvar"].item(),
                    loss_dict["recon_l1"].item(),
                    loss_dict["recon_mse"].item(),
                    loss_dict["teacher_recon_l1"].item(),
                    loss_dict["kl"].item(),
                    steps_per_sec,
                    delay_info,
                )

            if is_main_process() and global_step % save_every == 0:
                step_ckpt = ckpt_dir / f"step_{global_step:07d}.pt"
                latest_ckpt = ckpt_dir / "latest.pt"
                step_export = export_dir / f"lightvae_step_{global_step:07d}.safetensors"
                latest_export = export_dir / "lightvae_latest.safetensors"

                save_training_checkpoint(
                    model=student,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler if use_grad_scaler else None,
                    config=config,
                    global_step=global_step,
                    output_path=step_ckpt,
                )
                save_training_checkpoint(
                    model=student,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler if use_grad_scaler else None,
                    config=config,
                    global_step=global_step,
                    output_path=latest_ckpt,
                )
                export_student_weights(student, step_export, export_dtype)
                export_student_weights(student, latest_export, export_dtype)
                LOGGER.info("Saved checkpoint and export at step=%d", global_step)

        epoch += 1

    barrier()

    if is_main_process():
        final_ckpt = ckpt_dir / f"step_{global_step:07d}.pt"
        final_export = export_dir / f"lightvae_step_{global_step:07d}.safetensors"
        save_training_checkpoint(
            model=student,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler if use_grad_scaler else None,
            config=config,
            global_step=global_step,
            output_path=final_ckpt,
        )
        export_student_weights(student, final_export, export_dtype)
        LOGGER.info("Training finished at step=%d", global_step)

    if is_distributed():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
