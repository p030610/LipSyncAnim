# Stage1 Ablation Suite

This suite keeps the existing experiments intact and adds paper-facing variants under `configs/ablations`.

| ID | Config | Purpose |
| --- | --- | --- |
| A0 | `configs/ablations/A0_baseline_ctx5.yaml` | Fixed ctx5 baseline with original geometry supervision. |
| A1 | `configs/ablations/A1_tailrounded4_ctx5.yaml` | Rounded-vowel tail weighting for classes `18, 9, 17, 23`. |
| A2 | `configs/ablations/A2_multiwindow_ctx5.yaml` | Fixed short/mid/long audio windows concatenated per timestep. |
| A3 | `configs/ablations/A3_speedaware_ctx5.yaml` | Feature-delta based speed-aware multi-window input. |
| A4 | `configs/ablations/A4_tailrounded4_speedaware_ctx5.yaml` | A1 rounded-tail losses plus A3 speed-aware input. |
| A5 | `configs/ablations/A5_explicit_teeth_ctx5.yaml` | Explicit teeth-score prediction/control branch. |
| A6 | `configs/ablations/A6_tailrounded4_disentangle_ctx5.yaml` | A1 rounded-tail losses plus rounded/non-rounded latent triplet separation. |

Smoke test one variant:

```powershell
cd C:\LipSyncAnim_chuyan\LipSyncAnim\0325
.\scripts\ablations\run_stage1_ablation.ps1 -Variant A4 -Smoke
```

Full train one variant:

```powershell
cd C:\LipSyncAnim_chuyan\LipSyncAnim\0325
.\scripts\ablations\run_stage1_ablation.ps1 -Variant A4
```

Evaluate a trained checkpoint:

```powershell
cd C:\LipSyncAnim_chuyan\LipSyncAnim\0325
$env:PYTHONPATH = src
C:\LipSyncAnim_chuyan\venv\Scripts\python.exe .\scripts\ablations\evaluate_stage1_ablation_metrics.py `
  --config .\configs\ablations\A4_tailrounded4_speedaware_ctx5.yaml
```
