# LowerFaceLNetV1 Training and Inference

Run every command below in a foreground PowerShell from the repository root.
The launchers do not create background training or server processes.

All external image tensors are finite floating-point RGB normalized to `[0,1]`:
source, masked source, and training target use `[B,3,256,320]`; the five full
and mouth-safe references use `[B,5,3,256,320]`. Values outside this range are
contract errors before rendering and are not clamped.

## Build the v2 index

```powershell
python -u 0325/scripts/build_lower_face_lnet_v1_index.py `
  --manifest 0325/runs/lower_face_lnet_v1_qa/manifest_real_subset.jsonl `
  --output 0325/runs/lower_face_lnet_v1_qa/index_lnet_v1.json `
  --feature-stride-seconds 0.02 `
  --reference-temporal-radius 8 `
  --seed 523 `
  --syncnet-mel-cache-dir 0325/runs/lower_face_lnet_v1_qa/syncnet_mel
```

The builder fails closed on stale V5 versions, missing masks, malformed or
non-finite `[N,768]` Wav2Vec arrays, identity leakage, duplicate/nearby
references, missing real counterfactual files, unsupported audio domains, and
stale mel hashes.

## T6 smoke and capacity gate

```powershell
powershell -ExecutionPolicy Bypass -File 0325/scripts/smoke_lower_face_lnet_v1.ps1 `
  -OutputDir 0325/runs/lower_face_lnet_v1_qa/final_review_smoke `
  -EvidenceDir .omo/evidence/t6_lower_face_lnet_v1/final_review_smoke_evidence `
  -CheckpointSha256 e41a3926d54db2c4d2acdf2317c0b45ea2716d7067d8cf8ebe7d0b319ca6c602 `
  -SyncNetCheckpointSha256 77678d13861a02d6e83d0b169962175b6266be773f1f6f85fda2b0182e225118 `
  -WithTests
```

Capacity only:

```powershell
powershell -ExecutionPolicy Bypass -File 0325/scripts/smoke_lower_face_lnet_v1.ps1 `
  -OutputDir 0325/runs/lower_face_lnet_v1_qa/t6_integration `
  -EvidenceDir .omo/evidence/t6_lower_face_lnet_v1 `
  -CheckpointSha256 e41a3926d54db2c4d2acdf2317c0b45ea2716d7067d8cf8ebe7d0b319ca6c602 `
  -SyncNetCheckpointSha256 77678d13861a02d6e83d0b169962175b6266be773f1f6f85fda2b0182e225118 `
  -CapacityOnly
```

The gate requires CUDA, AMP, default `base_channels=36`, batch 1, 256 x 320,
five full references, `[1,17,768]` audio, finite forward/backward/AdamW step,
and both peak allocated and peak reserved memory below 11 GiB.

## Stage contracts

| Stage | Enabled terms | Required components | Intended use |
|---|---|---|---|
| M0 | Regional RGB | none | reconstruction bootstrap |
| M1 | M0 + oral detail | none | lips, teeth, and cavity detail |
| M2 | M1 + geometry cycle/ranking + reference invariance | compatible frozen geometry probe | spatial authority and identity-reference control |
| M3 | M2 + audio ranking | geometry probe + output-conditioned audio-authority checkpoint | matched/shifted/shuffled audio authority |
| M4 | M3 + 16-frame temporal + Stable SyncNet | prior components + shipped compatible Stable SyncNet + real sequence16 mel | temporal and AV synchronization |
| M5 | M4 terms | all M4 components | final joint refinement and candidate gating |

Stages are explicit checkpoint identities, not suggestions. Resume requires the
same architecture ID, stage ID, model-config hash, loss-config hash, source
manifest hash, exact index-file hash, and frozen-component hashes. A mismatch is rejected before
optimizer state is loaded. M2-M5 reject missing/incompatible frozen components;
M4/M5 reject non-sequence16 data and missing real mel.

LNet checkpoints use `lower_face_lnet_v1_checkpoint_v2_safe`. They contain only
tensors and safe primitive containers, are loaded with `weights_only=True`, and
have an atomic `.pth.json` sidecar recording bytes, SHA-256, architecture,
stage, schema, model-config hash, source-manifest hash, and exact index-file
hash. Resume, inference, geometry/audio authority, and SyncNet boundaries
require a caller-supplied trusted SHA-256 before deserialization. Unsafe v1
smoke checkpoints must be rebuilt; unrestricted legacy loading is not allowed.

## Training commands

The following are long/full training procedures. They are documented but were
not executed in T6.

M0 bootstrap:

```powershell
powershell -ExecutionPolicy Bypass -File 0325/scripts/train_lower_face_lnet_v1.ps1 `
  -Manifest 0325/runs/lower_face_lnet_v1_qa/manifest_real_subset.jsonl `
  -Index 0325/runs/lower_face_lnet_v1_qa/index_lnet_v1.json `
  -OutputDir 0325/runs/lower_face_lnet_v1/m0 `
  -Stage M0 -Epochs 20 -Samples 100000 -BatchSize 1 -Workers 4 -BaseChannels 36
```

Resume the same stage:

```powershell
powershell -ExecutionPolicy Bypass -File 0325/scripts/train_lower_face_lnet_v1.ps1 `
  -Manifest 0325/runs/lower_face_lnet_v1_qa/manifest_real_subset.jsonl `
  -Index 0325/runs/lower_face_lnet_v1_qa/index_lnet_v1.json `
  -OutputDir 0325/runs/lower_face_lnet_v1/m0 `
  -Stage M0 -Epochs 20 -Samples 100000 -BatchSize 1 -Workers 4 -BaseChannels 36 `
  -Resume 0325/runs/lower_face_lnet_v1/m0/checkpoint_last.pth `
  -ResumeSha256 <trusted-lowercase-sha256>
```

M3 scratch example. Set the two variables to compatible trained frozen
components; controlled QA component files are not suitable for full training:

```powershell
$GeometryProbeCheckpoint = 'C:\path\to\trained_lower_face_geometry_probe_v2.pth'
$GeometryProbeCheckpointSha256 = '<trusted-lowercase-sha256>'
$AudioAuthorityCheckpoint = 'C:\path\to\trained_lower_face_audio_authority_v1.pth'
$AudioAuthorityCheckpointSha256 = '<trusted-lowercase-sha256>'
powershell -ExecutionPolicy Bypass -File 0325/scripts/train_lower_face_lnet_v1.ps1 `
  -Manifest 0325/runs/lower_face_lnet_v1_qa/manifest_real_subset.jsonl `
  -Index 0325/runs/lower_face_lnet_v1_qa/index_lnet_v1.json `
  -OutputDir 0325/runs/lower_face_lnet_v1/m3 `
  -Stage M3 -Epochs 20 -Samples 100000 -BatchSize 1 -Workers 4 -BaseChannels 36 `
  -GeometryProbeCheckpoint $GeometryProbeCheckpoint `
  -GeometryProbeCheckpointSha256 $GeometryProbeCheckpointSha256 `
  -AudioAuthorityCheckpoint $AudioAuthorityCheckpoint `
  -AudioAuthorityCheckpointSha256 $AudioAuthorityCheckpointSha256
```

M4/M5 add:

```powershell
  -SyncNetCheckpoint 0325/checkpoints/latentsync/stable_syncnet.pt `
  -SyncNetCheckpointSha256 77678d13861a02d6e83d0b169962175b6266be773f1f6f85fda2b0182e225118
```

The current launcher has no cross-stage weight-import option. A stage command
without `-Resume` initializes the renderer from scratch. `-Resume` accepts only
a checkpoint from the same explicit stage and with identical model, loss,
manifest, index, and component hashes; it cannot be used to convert M0 into M1
or M3 into M4.

Do not relabel a two-step QA checkpoint as pretrained or trained. The shipped T6
checkpoint has `global_step=2` and must be labeled
`controlled_smoke_untrained`. A checkpoint with fewer than 100 steps or a
reduced model width is classified as controlled smoke by inference.

## Inference

```powershell
powershell -ExecutionPolicy Bypass -File 0325/scripts/infer_lower_face_lnet_v1.ps1 -- `
  --checkpoint 0325/runs/lower_face_lnet_v1_qa/final_review_safe_checkpoint/checkpoint_last.pth `
  --checkpoint-sha256 e41a3926d54db2c4d2acdf2317c0b45ea2716d7067d8cf8ebe7d0b319ca6c602 `
  --checkpoint-manifest 0325/runs/lower_face_lnet_v1_qa/manifest_real_subset.jsonl `
  --checkpoint-index 0325/runs/lower_face_lnet_v1_qa/index_lnet_v1.json `
  --manifest 0325/runs/lower_face_lnet_v1_qa/manifest_real_subset.jsonl `
  --index 0325/runs/lower_face_lnet_v1_qa/index_lnet_v1.json `
  --split train --source-clip AdamKinzinger0_0 --driver-clip AdamKinzinger1_0 `
  --mode cross_drive --driver-start 0 --driver-end 16 --batch-size 1 `
  --device cuda --amp --expected-stage M0 `
  --protocol 0325/runs/lower_face_lnet_v1_qa/final_review_protocol.json `
  --driver-audio C:/LipSyncAnim_HDTF_Cache/raw/audio/AdamKinzinger1_16khz/AdamKinzinger1_0.wav `
  --output-dir 0325/runs/lower_face_lnet_v1/cross_drive_controlled_smoke_untrained
```

Inference writes compressed branch arrays, lower-face-only and composite media,
diagnostics, synchronized audio, and a manifest. Output paths must be new; path
collisions are rejected to prevent stale-artifact claims. No restoration step is
part of L-Net v1 inference.

## Protocol and evaluation

```powershell
python -u 0325/scripts/build_lower_face_lnet_v1_protocol.py `
  --pairs-json 0325/runs/lower_face_lnet_v1_qa/final_review_protocol_pairs.json `
  --output 0325/runs/lower_face_lnet_v1_qa/final_review_protocol.json `
  --source-manifest 0325/runs/lower_face_lnet_v1_qa/manifest_real_subset.jsonl `
  --index 0325/runs/lower_face_lnet_v1_qa/index_lnet_v1.json `
  --a-current path/to/a_current `
  --a-matched path/to/a_matched `
  --b-l96 path/to/b_l96 `
  --c-gt path/to/c_gt `
  --c-pred path/to/c_pred
```

```powershell
powershell -ExecutionPolicy Bypass -File 0325/scripts/evaluate_lower_face_lnet_v1.ps1 -- `
  --protocol 0325/runs/lower_face_lnet_v1/protocol.json `
  --run-manifest 0325/runs/lower_face_lnet_v1/cross_drive_controlled_smoke_untrained/manifest.json `
  --output-dir 0325/runs/lower_face_lnet_v1/evaluation
```

Reconstruction PSNR/SSIM is computed only on fixed editable and mouth supports
and reported both frame-micro and identity-macro. Cross-drive pairs have no
aligned RGB ground truth: requesting PSNR, SSIM, MSE, L1, or LPIPS for
cross-drive is rejected. Cross-drive evaluation uses ownership, exact source
preservation, temporal, geometry, reference, audio-authority, and sync facts
when their required components are present.

Candidate eligibility is PSNR-independent and requires all configured geometry,
audio, reference, ownership, nose, and exterior gates. Missing or non-finite
gate fields make a candidate ineligible.

## Baseline continuity

The legacy V5 and DINet scripts/checkpoints remain separate and runnable. L-Net
v1 adds files and launch surfaces; it does not rewrite their checkpoint loader,
manifest schema, or inference behavior. See
[`LOWER_FACE_LNET_V1_ARCHITECTURE.md`](LOWER_FACE_LNET_V1_ARCHITECTURE.md) for
the ownership and lineage boundary.
