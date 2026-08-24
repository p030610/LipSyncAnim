# 0506 Image Editing Method Flow Comparison

This note summarizes the two local compositing methods currently kept in `0506_image_editing`.

Scope:

- Base identity: `P8_101`
- Upstream ROI source: `0409_roionly_quality_plus/ref144_out144`
- Local visualization target: single-frame compare panels
- Shared placement rule: ROI bbox center -> hole bbox center
- Shared trim rule: `top=3`, `bottom=3`
- Shared ring rule: `hole outward 10`, `ROI inward 5`
- Shared Poisson source: `original`

---

## 1. Method A: Direct Hole Application

This is the simpler local method.

### Flow

1. Load one predicted ROI frame from `pred_roi.npy`.
2. Build an ROI visibility mask from the predicted ROI pixels.
3. Load the target frame:
   - `original`
   - `masked`
4. Extract the precise mouth hole mask from the `masked` frame.
5. Trim the ROI:
   - remove `3 px` from top
   - remove `3 px` from bottom
6. Compute a conservative fit scale so the trimmed ROI fits into the hole bbox.
7. Resize the ROI and ROI mask with that fit scale.
8. Use the `masked` image as the base canvas.
9. Place the resized ROI by center-aligning:
   - ROI bbox center
   - hole bbox center
10. Produce the hard-paste result by copying ROI pixels onto the `masked` canvas.
11. Build the editable ring:
   - `hole_outer = Dilate(hole_mask, 10)`
   - `roi_inner = Erode(placed_roi_mask, 5)`
   - `blend_mask = hole_outer AND NOT roi_inner`
12. Run Poisson blending:
   - `source = original`
   - `target = hard paste on masked`
   - `mask = blend_mask`
13. Save a compare sheet:
   - `gt`
   - `masked`
   - `paste`
   - `masked range`
   - `poisson`

### Intuition

- The black hole is left as-is until ROI paste covers it.
- This keeps the method simple and faithful to the masked input.
- Risk: if ROI coverage is incomplete, some dark hole region can still influence the transition zone.

---

## 2. Method B: Skin Prefill Then ROI Cover

This is the old `0408` branch that used `gt_outer_edge` prefill before paste.

### Flow

1. Load one predicted ROI frame from `pred_roi.npy`.
2. Build an ROI visibility mask from the predicted ROI pixels.
3. Load the target frame:
   - `original`
   - `masked`
4. Extract the precise mouth hole mask from the `masked` frame.
5. Compute a hole-surrounding outer band:
   - `outer_band = Dilate(hole_mask, 3) AND NOT hole_mask`
6. Sample RGB values from `original[outer_band]`.
7. Compute one representative skin-like fill color:
   - median RGB of the outer band
8. Create a prefilled base image:
   - start from `original`
   - replace `hole_mask` pixels with that median fill color
9. Trim the ROI:
   - remove `3 px` from top
   - remove `3 px` from bottom
10. Compute a conservative fit scale so the trimmed ROI fits into the hole bbox.
11. Resize the ROI and ROI mask with that fit scale.
12. Place the resized ROI by center-aligning:
   - ROI bbox center
   - hole bbox center
13. Produce the hard-paste result by copying ROI pixels onto the prefilled base.
14. Build the editable ring:
   - `hole_outer = Dilate(hole_mask, 10)`
   - `roi_inner = Erode(placed_roi_mask, 5)`
   - `blend_mask = hole_outer AND NOT roi_inner`
15. Run Poisson blending:
   - `source = original`
   - `target = prefilled hard paste`
   - `mask = blend_mask`
16. Save a compare sheet:
   - `gt`
   - `gt_filled_hole`
   - `paste`
   - `masked range`
   - `poisson`

### Intuition

- The black hole is removed before paste.
- Even if ROI does not fully cover the hole, the remaining exposed area is already replaced by a skin-like color.
- This can reduce obvious dark leakage around the boundary.
- Risk: the fill color is a single median RGB, so it is a coarse approximation, not a true skin texture reconstruction.

---

## 3. Shared Design Choices

Both methods currently share these assumptions:

- ROI is placed by bbox-center alignment, not random offset.
- ROI is shrink-fit to the detected hole region.
- The editable region is local, not full-frame.
- Poisson only edits a boundary ring, not the whole pasted ROI.
- The center of the ROI is preserved more than the boundary zone.

This means both methods are trying to solve:

- coverage mismatch between generated ROI and target hole
- edge color mismatch at the boundary

They are not trying to:

- regenerate the full lower face
- globally harmonize the whole frame
- learn blending with a neural compositor in this step

---

## 4. Main Difference

The main difference is the base canvas before ROI paste.

### Method A

- base canvas = `masked`
- black hole remains until ROI covers it

### Method B

- base canvas = `original` with hole prefilled by outer-band median skin color
- black hole is removed before ROI paste

So the core question is:

- Is it better to preserve the true masked input until paste?
- Or is it better to neutralize the black hole first so uncovered regions are less harmful?

---

## 5. Why This Is Being Compared

This comparison exists because local failure cases often come from:

- ROI slightly underfilling the hole
- boundary pixels mixing with black hole pixels
- visible dark seams after paste or Poisson

The skin-prefill method is intended as a practical mitigation for those cases.

---

## 6. File References

Current clean implementation:

- [render_latest_method.py](/home/ser/Wav2vec2.0/0506_image_editing/render_latest_method.py:1)

Old 0408 reference showing the skin-prefill branch:

- [local_method_lock_0415_compare.py](/home/ser/Wav2vec2.0/0408_image_editing/local_method_lock_0415_compare.py:1)
- [test/ok/CONFIG.txt](/home/ser/Wav2vec2.0/0408_image_editing/test/ok/CONFIG.txt:1)

Generated examples:

- [preview_latest_method](/home/ser/Wav2vec2.0/0506_image_editing/outputs/preview_latest_method:1)
- [preview_prefill_gt_outer_edge](/home/ser/Wav2vec2.0/0506_image_editing/outputs/preview_prefill_gt_outer_edge:1)
