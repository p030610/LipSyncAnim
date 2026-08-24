# 0506 Image Editing

This directory is a clean restart of the latest useful `0408_image_editing` local generation method.

Latest recovery note:

- [0513_LOCKEDRANGE_COHERENCE_TRANSPORT_VIDEO_METHOD.md](0513_LOCKEDRANGE_COHERENCE_TRANSPORT_VIDEO_METHOD.md)
  records the final 2026-05-13 full-video method:
  coherence transport skin fill + locked-range ROI paste + edge-band Poisson + audio mux.

Kept on purpose:

- base canvas = `masked`
- placement = ROI bbox center to hole bbox center
- extra trim = `top=3`, `bottom=3`
- ring rule = `hole outward 10`, `ROI inward 5`
- Poisson source = `original`
- Poisson target = hard paste on masked canvas
- panel output = `gt | masked | paste | masked range | poisson`

Removed on purpose:

- old branch scripts for lasso / union experiments
- geometry input dependency for this local rendering step
- unused placement, prefill, and debug branch switches

Main script:

- `render_latest_method.py`

Default upstream ROI source used here:

- `/home/ser/Wav2vec2.0/0409_roionly_quality_plus/compare_ref144_vs_ref192/P8_101_from_P1_33/ref144_out144/P8_101_roionly/pred_roi.npy`

Example output location:

- `outputs/preview_latest_method/`
