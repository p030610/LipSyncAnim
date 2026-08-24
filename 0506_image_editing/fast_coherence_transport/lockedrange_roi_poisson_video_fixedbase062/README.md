Fixed-base video render with base frame 62

This branch renders the full audio-driven sequence while keeping the face base fixed:
- fixed base frame = 62 from P8_101
- hole mask, original background, and edited_base come from frame 62 only
- ROI and geometry still advance over the full driving sequence
- method:
  - v3 coherence-transport skinfill
  - locked-range scale = 1.10
  - locked-range ROI paste
  - one Poisson pass with outer=10, inner=2

Purpose:
- easier visual inspection than frame-by-frame changing background
- observe only the mouth/ROI behavior over time on a stable face
