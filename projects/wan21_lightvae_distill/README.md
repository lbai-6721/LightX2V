# Wan2.1 LightVAE Distillation

This is an isolated training subproject for distilling a `LightVAE` student from the official `Wan2.1` VAE teacher with your own video dataset.

The implementation is intentionally minimal-intrusion:

- It lives entirely under `projects/wan21_lightvae_distill/`.
- It imports the existing Wan VAE implementation from `lightx2v`.
- It does not modify the existing inference pipeline, runners, or configs.

## env 

```
uv venv .venv
uv pip install -v .
uv pip install -r requirements.
uv pip install -e .
```

## What It Trains

- Teacher: official `Wan2.1` VAE checkpoint, frozen.
- Student: `WanVAE_` with `pruning_rate=0.75`, matching the current repository's `use_lightvae=True` path.
- Data: your own video dataset.

## Files

- `train.py`: standalone training entrypoint.
- `dataset.py`: video dataset loader for local manifests or directory scan.
- `pi_libero_dataset.py`: PI Libero parquet loader with random delay sampling.
- `metaworld_dataset.py`: MetaWorld LeRobot parquet loader with future-observation pseudo-videos.
- `modeling.py`: teacher/student builders, Wan2.1 scale constants, and initialization helpers.
- `config.example.json`: example training config.
- `config.pi_libero.example.json`: example config for PI Libero future-observation training.
- `config.metaworld.example.json`: example config for MetaWorld future-observation training.

## Dataset Format

You can either:

1. Point `data_root` at a directory and let the loader recursively scan for videos.
2. Provide a manifest JSON.

Supported manifest formats:

```json
[
  {"video_path": "videos/sample_0001.mp4"},
  {"video_path": "/absolute/path/to/sample_0002.mp4"}
]
```

or:

```json
{
  "samples": [
    {"video_path": "videos/sample_0001.mp4"},
    {"video_path": "videos/sample_0002.mp4"}
  ]
}
```

`video_path` may be relative to `data_root` or absolute.

## Usage

From the repository root:

```bash
python projects/wan21_lightvae_distill/train.py \
  --config projects/wan21_lightvae_distill/config.example.json
```

For multi-GPU:

```bash
export CUDA_VISIBLE_DEVICES=0,1,6,7
torchrun --nproc_per_node=4 projects/wan21_lightvae_distill/train.py \
    --config projects/wan21_lightvae_distill/config.pi_libero.example.json
```

For your PI Libero parquet dataset:

```bash
python projects/wan21_lightvae_distill/train.py \
  --config projects/wan21_lightvae_distill/config.pi_libero.example.json
```

For MetaWorld LeRobot parquet data:

```bash
  cd /mnt/cpfs/yangboxue/vla/wm4vla/LightX2V
  export CUDA_VISIBLE_DEVICES=4,5,6,7

  .venv/bin/torchrun --nproc_per_node=4 projects/wan21_lightvae_distill/train.py \
    --config projects/wan21_lightvae_distill/config.metaworld.example.json
```

## PI Libero Delay Mode

Set:

- `data.dataset_type = "pi_libero_delay"`
- `data.data_root = "/home/kyji/storage_net/tmp/lbai/cosmos-predict2.5/physical-intelligence/libero"`
- `data.delay_min = 5`
- `data.delay_max = 8`

In this mode, each training sample does the following:

1. Sample a start timestep `t`.
2. Sample `delay ~ Uniform{5, 6, 7, 8}`.
3. Read `obs_t` and `obs_{t+delay}` from the parquet episode.
4. Build a 5-frame pseudo-video:

```text
[obs_t, obs_{t+delay}, obs_{t+delay}, obs_{t+delay}, obs_{t+delay}]
```

This matches the temporal layout used in your referenced world-model dataset adapter.

If you mean something stricter than that, namely:

- the VAE encoder should consume only `obs_t`
- and the decoder should directly predict `obs_{t+delay}`

that is a different predictive model setup, not a standard LightVAE distillation path.
The current implementation keeps the checkpoint compatible with the repository's existing LightVAE inference path.

## MetaWorld Delay Mode

Set:

- `data.dataset_type = "metaworld_delay"`
- `data.data_root = "/mnt/cpfs/yangboxue/vla/wm4vla/data/dataset/lerobot/metaworld_mt50"`
- `data.delay_min = 5`
- `data.delay_max = 8`

This loader follows the MetaWorld world-model adapter's single-camera layout:

1. Read `observation.image` from LeRobot parquet files under `data/chunk-*/*.parquet`.
2. Sample a start timestep `t`.
3. Sample `delay ~ Uniform{delay_min, ..., delay_max}`.
4. Build the 5-frame pseudo-video:

```text
[obs_t, obs_{t+delay}, obs_{t+delay}, obs_{t+delay}, obs_{t+delay}]
```

Use `task_indices` to train on a task subset, for example `[0, 1, 2]`. The default keeps all tasks.

## Initialization Strategy

There are three practical ways to initialize the student:

1. `student_init_checkpoint`: exact load from an existing LightVAE checkpoint.
2. `init_strategy = "slice_teacher"`: initialize the pruned student by slicing the teacher weights along channel dimensions.
3. `init_strategy = "random"`: random student initialization.

For the fastest path to a usable result, use:

- Teacher: official `Wan2.1` VAE checkpoint.
- Student init: published `lightvaew2_1.safetensors`, if you already have it.

If you want the student to originate only from the teacher weights, use `slice_teacher`.

## Outputs

The trainer writes:

- `output_dir/checkpoints/step_XXXXXX.pt`: full training checkpoint for resume.
- `output_dir/exports/lightvae_step_XXXXXX.safetensors`: pure student weights usable by the existing inference path.
- `output_dir/checkpoints/latest.pt`
- `output_dir/exports/lightvae_latest.safetensors`

The exported `.safetensors` file is a plain state dict and can be used as `vae_path` with the repository's existing `enable_lightvae(...)` flow.


## 评估
```
python lightx2v/models/video_encoders/hf/vid_recon.py /path/to/video.mp4 \
    --checkpoint /home/kyji/storage_net/tmp/lbai/tmp/wm4lva-output/wm-output/wm-output/vae/wan21_lightvae_distill_pi_libero/exports/lightvae_latest.safetensors \
    --model_type vaew2_1 \
    --use_lightvae \
    --dtype bfloat16 \
    --device cuda \
  /path/to/video.mp4.reconstructed_0.mp4


  图片评估示例：

   torchrun --nproc_per_node=1 --master_port=29517 projects/wan21_lightvae_distill/eval_recon.py /home/kyji/storage_net/tmp/lbai/cosmos-predict2.5/outputs/eval_wm_test/benchmark/pi_libero_10/result_images/episode_000018_t0012_d0_cam1_pred_vs_gt.png \
    --checkpoint /home/kyji/storage_net/tmp/lbai/tmp/wm4lva-output/wm-output/wm-output/vae/wan21_lightvae_distill_pi_libero/exports/lightvae_latest.safetensors  \
    --output_dir /home/kyji/storage_net/tmp/lbai/LightX2V/outputs \
    --device cuda \
    --dtype bfloat16 \
    --warmup_iters 1

  视频评估示例：

  python projects/wan21_lightvae_distill/eval_recon.py /path/to/video.mp4 \
    --checkpoint /path/to/output_dir/exports/lightvae_latest.safetensors \
    --output_dir /path/to/recon_out \
    --device cuda \
    --dtype bfloat16 \
    --warmup_iters 1 \
    --max_frames 17
```
