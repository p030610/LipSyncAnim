# Direct Perioral Completion

This package replaces the residual Face AI Blender with a direct RGB
completion model. The old blender remains available as an ablation baseline.

```text
original face with union-mouth hole
+ frozen renderer raw draft
+ optional GFPGAN high-frequency detail
+ original/generated lip masks
+ geometry81 + pose6
    -> direct completed perioral RGB
    -> opaque union core
    -> constrained learned outer feather
```

The model never sees intact original-mouth pixels inside the union core. The
final alpha is always one in that core and zero outside the fixed feather
support. The network can only adjust the transition inside the narrow ring.

## Manifest

Each JSONL row contains:

```json
{
  "split": "train",
  "video_id": "P8_57",
  "frame_idx": 0,
  "original": "path/to/original.png",
  "raw_draft": "path/to/predicted_roi_draft.png",
  "restored": "path/to/gfpgan_draft.png",
  "original_mask": "path/to/original_lip.png",
  "generated_mask": "path/to/generated_lip.png",
  "geometry81": [0.0],
  "pose6": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
}
```

`geometry81` must contain 81 values. `restored` is optional; its absence is
recorded through the detail-availability channel.

## Commands

Set the package path first:

```powershell
$env:PYTHONPATH = "$PWD\0325\src"
```

Build a full train/validation dataset directly from frame-intact clips:

```powershell
python 0325\scripts\build_perioral_training_dataset.py `
  --face-root data\processed\masked_landmark_out `
  --geometry-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\frontalized_facial81_with_only_trainsets `
  --pose-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\pose `
  --roi-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image `
  --renderer-checkpoint 0325\runs\pose_aware_roi_generator_v22_gan_texture\checkpoint_best.pth `
  --checkpoint-root C:\VideoRetalking\checkpoints `
  --output-root 0325\runs\perioral_completion_dataset `
  --manifest 0325\runs\perioral_completion_dataset\manifest.jsonl `
  --train-videos P1_1 P1_44 P1_47 P1_43 P7_3 P8_70 P5_3 P4_70 P1_8 P1_72 P1_64 P1_16 `
  --val-videos P8_143 P8_132
```

This loads the frozen renderer, ParseNet, and GFPGAN once and creates predicted
ROI training samples for every selected video. Use `--resume` after an
interruption.

Prepare a single already-rendered video instead:

```powershell
python 0325\scripts\prepare_perioral_completion_dataset.py `
  --face-root data\processed\masked_landmark_out `
  --video-id P8_57 `
  --roi-npy path\to\pred_roi_rgb.npy `
  --geometry path\to\geometry81.npy `
  --pose path\to\pose6.npy `
  --output-root 0325\runs\perioral_completion_dataset `
  --manifest 0325\runs\perioral_completion_dataset\manifest.jsonl `
  --split train `
  --checkpoint-root C:\VideoRetalking\checkpoints
```

In both modes, face, ROI, geometry, and pose frame indices must match exactly.
The preparation step intentionally does not use linspace resampling.

Train and infer:

```powershell
python 0325\scripts\train_perioral_completion.py `
  --manifest 0325\runs\perioral_completion_dataset\manifest.jsonl `
  --out-dir 0325\runs\perioral_completion_v1

python 0325\scripts\infer_perioral_completion.py `
  --checkpoint 0325\runs\perioral_completion_v1\best.pt `
  --manifest 0325\runs\perioral_completion_dataset\manifest.jsonl `
  --split val `
  --output 0325\runs\perioral_completion_v1\val.mp4
```

The initial implementation is frame-wise. A temporal feature module and
flow-aware boundary loss should be evaluated as a separate follow-up ablation.

## Region-Preserving V2

The direct model above removes ROI seams well but reconstructs the complete
mouth and can average teeth and lip detail. The region-preserving architecture
splits the task into explicit supports:

```text
M_keep = adaptively eroded generated-mouth mask
M_hole = original-mouth mask - M_keep
M_ring = generated inner transition + outer union feather

GFPGAN restored RGB -> exact bypass inside M_keep
completed RGB        -> union core outside M_keep
bounded RGB residual -> M_ring only
original RGB         -> everywhere else
```

`M_keep` cannot disappear on a small closed mouth. Its hard interior is copied
from GFPGAN exactly and a short inner feather connects it to learned completion.
For 384 px face crops, the current validated setting is `keep_erode=8` and
`keep_feather=6`. Geometric source jitter is disabled for this architecture so
that training does not teach the network to ignore one-to-three-pixel teeth
detail.

Warm-start from the direct checkpoint:

```powershell
python 0325\scripts\train_perioral_completion.py `
  --manifest 0325\runs\perioral_completion_dataset\manifest.jsonl `
  --out-dir 0325\runs\perioral_completion_region_v3_clean `
  --architecture region_preserve_v2 `
  --init-checkpoint 0325\runs\perioral_completion_v1\best.pt `
  --image-size 384 `
  --base-channels 48 `
  --batch-size 2 `
  --num-workers 0 `
  --epochs 10 `
  --lr 0.00002 `
  --keep-erode 8 `
  --keep-feather 6 `
  --ring-residual-scale 0.08 `
  --lambda-ring-residual 0.02 `
  --use-perceptual --amp --amp-dtype fp16 --channels-last
```

Infer without an additional GFPGAN mouth mode because the checkpoint already
contains the GFPGAN keep path:

```powershell
python 0325\scripts\infer_perioral_completion.py `
  --checkpoint 0325\runs\perioral_completion_region_v3_clean\best.pt `
  --manifest <manifest.jsonl> `
  --split val `
  --output <output.mp4>
```
