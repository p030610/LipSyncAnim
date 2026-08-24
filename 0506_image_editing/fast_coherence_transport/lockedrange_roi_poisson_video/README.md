v3 locked-range ROI poisson video render

This branch renders the full video using the current accepted method:
- coherence-transport skinfill v3
- locked-range scale = 1.10
- locked-range ROI paste
- one Poisson pass with outer=10, inner=2

Outputs:
- frames/*.png
- silent mp4
- with-audio mp4 if the wav file exists
