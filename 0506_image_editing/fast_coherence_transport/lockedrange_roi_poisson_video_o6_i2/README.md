Video render with outer=6, inner=2

This branch matches:
- fast_image_inpainting_based_on_coherence_transport_lockedrange_roi_poisson_video

Except:
- Poisson edge band is changed to outer=6, inner=2

Everything else stays the same:
- changing background per frame
- coherence-transport skinfill
- locked-range scale = 1.10
- ROI fit-scale enabled
