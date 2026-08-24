# Poisson Edge Ring Parameter Notes

Date: 2026-04-08

## Current Conclusion

For the `P8_101_from_P1_33` test case, the best first-pass Poisson edge-ring blend setting so far is:

- `inward_px = 6`
- `outward_px = 10`

This version gave the strongest and cleanest edge softening without obviously over-washing the mouth region.

Reference:

- [6_10 contact sheet](/home/ser/Wav2vec2.0/0408_image_editing/poisson_edge_ring_P8_101_from_P1_33_aggressive_6_10/contact_sheet.png)

## Compared Settings

### 1. `6_10`

Output:

- [contact_sheet.png](/home/ser/Wav2vec2.0/0408_image_editing/poisson_edge_ring_P8_101_from_P1_33_aggressive_6_10/contact_sheet.png)

Judgment:

- Best among the three tested aggressive settings
- Strong edge suppression
- Still keeps the overall mouth structure acceptable
- Most usable current default

### 2. `8_14`

Output:

- [contact_sheet.png](/home/ser/Wav2vec2.0/0408_image_editing/poisson_edge_ring_P8_101_from_P1_33_aggressive_8_14/contact_sheet.png)

Judgment:

- Worse than `6_10`
- Blend region is too wide
- Starts to over-smear local facial structure
- Visual quality drops instead of improving

### 3. `10_18`

Output:

- [contact_sheet.png](/home/ser/Wav2vec2.0/0408_image_editing/poisson_edge_ring_P8_101_from_P1_33_aggressive_10_18/contact_sheet.png)

Judgment:

- Worst among the three
- Clearly too aggressive
- Over-expands the editable region
- Produces poor-looking facial transition

## Interpretation

The current Poisson edge-ring method benefits from a moderately aggressive first pass, but not from an overly wide ring.

Working intuition:

- `6_10` is large enough to soften the seam
- `8_14` and `10_18` start editing too much non-seam area
- Once the editable ring becomes too wide, the solver begins to damage appearance instead of just hiding the boundary

## Recommended Next Step

Use `6_10` as the current baseline and test on more samples:

- `P6_16`
- `P9_92`

If needed, explore only small variations around this region, for example:

- `5_9`
- `6_10`
- `7_11`

Do not continue scaling up blindly to wider rings like `8_14` or `10_18`.
