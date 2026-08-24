# LowerFaceLNetV1 T6 Evidence

## Result

T6 passed as a controlled integration smoke on 2026-08-21. This proves pipeline
mechanics, contracts, bounded media, and native-default capacity. It does not
claim trained visual quality.

Primary report:
[`../runs/lower_face_lnet_v1_qa/final_review_smoke/report.json`](../runs/lower_face_lnet_v1_qa/final_review_smoke/report.json)

Independent evidence package:
[`../../.omo/evidence/t6_lower_face_lnet_v1/final_review_smoke_evidence/report.json`](../../.omo/evidence/t6_lower_face_lnet_v1/final_review_smoke_evidence/report.json)

## Domain coverage

HDTF is the only discovered domain that currently satisfies the complete v2
audio/geometry/V5-mask contract. Two real clips passed index load, dataset load,
native renderer forward, controlled staged loss, branch export, exclusive
ownership checks, and bounded synchronized inference:

- `AdamKinzinger0_0`: M0 regional path, plus the real-mel M4 path.
- `AdamKinzinger1_0`: M3 controlled geometry/reference/audio ranking path.

Both clips record matched and shifted audio scores/output deltas. The M4 pass
renders all 16 real sequence frames and invokes the shipped Stable SyncNet with
real mel `[1,1,80,52]`; mel is not passed into the renderer.

VoxCeleb2 is not reported as a pipeline pass. Two real legacy rows were found
and their crop, geometry81, lower-face point, and Wav2Vec files were independently
hashed. They lack `version_v5`, `mask_cache_format_v5`, `source_pairing_v5`, and
`mask_cache_v5`, so the L-Net v2 index correctly cannot accept them. The report
labels this `legacy_v2_contract_probe`, `not_a_pipeline_success=true`, and lists
both clip IDs and exact artifact paths/hashes.

## Native-default CUDA capacity

Scenario: real HDTF reconstruction batch through production
`LNetV1Trainer.train_step`, including forward, M0 loss, AMP scaling, backward,
gradient unscale/finite check, clipping, AdamW optimizer step, and scaler update.

| Fact | Observed |
|---|---:|
| Architecture | `lower_face_lnet_v1_wav2vec_exclusive` |
| Default width | 36 |
| Total/trainable parameters | 25,416,651 / 25,416,651 |
| Source | `[1,3,256,320]` |
| References | `[1,5,3,256,320]` |
| Audio | `[1,17,768]` |
| GPU | NVIDIA GeForce RTX 4070, 11.994 GiB |
| PyTorch / CUDA | 2.11.0+cu128 / 12.8 |
| Peak allocated | 0.645 GiB |
| Peak reserved | 0.814 GiB |
| Elapsed optimizer step | about 2.2 seconds |
| Forward/backward/optimizer finite | yes / yes / yes |
| Allocated and reserved below 11 GiB | pass / pass |

The exact byte counts and elapsed value for the final run are in
[`../../.omo/evidence/t6_lower_face_lnet_v1/final_review_smoke_evidence/capacity.json`](../../.omo/evidence/t6_lower_face_lnet_v1/final_review_smoke_evidence/capacity.json).
Peak statistics were reset immediately before `train_step`; optimizer-state
allocation is therefore included. No reduced-width model or synthetic tensor
substitution was used.

## Ownership and media

Across the two HDTF clip smokes:

- ownership overlap pixels: 0;
- editable but unassigned pixels: 0;
- nose maximum absolute error: 0;
- exterior maximum absolute error: 0;
- exterior source pixels: bit-exact.

All media and branch arrays are nonempty, labeled
`controlled_smoke_untrained`, SHA-256 hashed, and media-probed in the primary
report. Media outputs are under
[`../runs/lower_face_lnet_v1_qa/final_review_smoke/hdtf`](../runs/lower_face_lnet_v1_qa/final_review_smoke/hdtf).
They are four-frame mechanics samples produced from a two-step QA checkpoint.

## Reproduction

```powershell
powershell -ExecutionPolicy Bypass -File 0325/scripts/smoke_lower_face_lnet_v1.ps1 `
  -OutputDir 0325/runs/lower_face_lnet_v1_qa/final_review_smoke `
  -EvidenceDir .omo/evidence/t6_lower_face_lnet_v1/final_review_smoke_evidence `
  -CheckpointSha256 e41a3926d54db2c4d2acdf2317c0b45ea2716d7067d8cf8ebe7d0b319ca6c602 `
  -SyncNetCheckpointSha256 77678d13861a02d6e83d0b169962175b6266be773f1f6f85fda2b0182e225118 `
  -WithTests
```

The runner refreshes only its own bounded per-clip media directories, executes
all children in the foreground, hashes outputs after creation, ffprobes every
MP4, validates the report against disk, and copies the validated report into the
evidence package. The final independent verification re-hashes every referenced
artifact and records a process cleanup receipt.

## Limitations and next procedure

The checkpoint is `controlled_smoke_untrained`, global step 2. Visual quality,
generalization, candidate status, or superiority over V5/DINet/VideoReTalking is
not claimed. VoxCeleb2 needs a current V5 mask cache and v2 manifest extension
before it can enter this pipeline.

The next step is full staged training, not more smoke optimization:

1. Build identity-disjoint HDTF and VoxCeleb2 manifests with current V5 masks,
   real counterfactual references, Wav2Vec caches, and sequence16 audio/mel.
2. Train M0 then M1; admit checkpoints only through the documented gates.
3. Add frozen geometry and audio-authority components for M2/M3.
4. Add the shipped Stable SyncNet and real sequence16 data for M4/M5.
5. Freeze the A-current/A-matched/B-L96/C-GT/C-PRED protocol before evaluation.
6. Report identity-macro reconstruction metrics and reject cross-drive PSNR.

Exact long-training and evaluation commands are in
[`LOWER_FACE_LNET_V1_TRAINING_AND_INFERENCE.md`](LOWER_FACE_LNET_V1_TRAINING_AND_INFERENCE.md).
