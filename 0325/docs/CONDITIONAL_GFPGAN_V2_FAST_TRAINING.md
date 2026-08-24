# Conditional GFPGAN V2 Fast Training

## What changed

The optimized V2 workflow keeps the pretrained GFPGAN prior at 512x512, but
runs the trainable detail decoder and boundary-alpha head on a normalized
192x192 mouth ROI. The residual and alpha are pasted back into the full face
with differentiable sampling. This avoids spending high-resolution trainable
convolutions on pixels outside the mouth.

Training uses a new random subset of the full pilot manifest each epoch:

- 2,500 training samples per epoch
- 250 deterministic validation samples
- batch size 3 with three-step gradient accumulation
- channels-last convolution tensors and fused AdamW on CUDA

## Two-stage schedule

Stage A trains visual restoration and condition adapters for three epochs.
Stable SyncNet is disabled, while condition ranking runs every eight steps.

Stage B initializes from the best Stage-A checkpoint and fine-tunes for two
epochs with 16-frame Stable SyncNet supervision:

- SyncNet every 64 training steps
- audio-input counterfactual every 16 SyncNet executions
- geometry/audio ranking every eight steps

The SyncNet objective is retained, but it is concentrated in the fine-tuning
stage instead of paying its cost throughout visual-prior adaptation.

## Run

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

.\0325\scripts\train_conditional_gfpgan_v2_fast_two_stage.ps1 -Phase all
```

Run only one phase when needed:

```powershell
.\0325\scripts\train_conditional_gfpgan_v2_fast_two_stage.ps1 -Phase visual
.\0325\scripts\train_conditional_gfpgan_v2_fast_two_stage.ps1 -Phase sync
```

Stage B requires:

```text
0325/runs/conditional_gfpgan_v2_fast_stage_a_visual/checkpoint_best.pth
```

The final checkpoint is written to:

```text
0325/runs/conditional_gfpgan_v2_fast_stage_b_sync/checkpoint_best.pth
```
