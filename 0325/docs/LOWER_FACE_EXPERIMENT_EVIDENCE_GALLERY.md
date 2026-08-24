# Lower-Face Generator Experiment Evidence Gallery

Date: 2026-08-14

This report connects each experiment to its actual implementation change,
measured improvement, representative media, and remaining limitation. A better
metric is not treated as acceptance when the visual evidence contradicts it.

## One-page evolution

![Lower-face reconstruction evolution](assets/lower_face_reconstruction_evolution.jpg)

## Recommended video viewing order

1. [M3: first five-reference lower-face completion](../runs/lower_face_generator_v2_milestone3_final/heldout_hdtf_source_gt_generated_h264.mp4)
2. [M6: upper-overlap boundary comparison](../runs/lower_face_generator_v2_m6_upper_overlap_v2_comparison/heldout_hdtf_source_gt_generated_h264.mp4)
3. [M7: audible cross-driving example](../runs/lower_face_generator_v2_m7_cross_drive/AnnMarieBuerkle_source_DanKildee_audio_crossdriven_3view_h264.mp4)
4. [M7F: low-frequency boundary correction](../runs/lower_face_generator_v2_m7f_comparison/hdtf_m7e_vs_m7f_h264.mp4)
5. [M9B: frame model versus temporal refinement](../runs/lower_face_generator_v2_m9b_acceptance/hdtf_m8_vs_m9_025x_h264.mp4)
6. [R5: corrected source-pose placement](../runs/lower_face_v4_r5_alignment/AnnMarieBuerkle_0_r5_alignment_review_h264.mp4)
7. [R6A: identity/detail residual with synchronized driver audio](../runs/lower_face_identity_detail_v4e_crossdrive/AnnMarieBuerkle_0_r5_alignment_review_with_driver_audio_h264.mp4)
8. [R6C: regional PatchGAN comparison](../runs/lower_face_adversarial_v4g_crossdrive/AnnMarieBuerkle_0_r6a_vs_r6c.mp4)
9. [R7A: causal geometry-control sweeps](../runs/lower_face_r7a_causal_audit/hdtf_r7a_causal_sweeps_h264.mp4)

M7 is the only video in which audio is an actual model-driving input. The R6A
review has the matching same-identity driver-time AAC segment muxed afterward
for easier articulation review; R6A itself remains a geometry-only model. The
other diagnostics are silent. R7E has no accepted output video because it
failed the single-mouth visual gate.

## Inputs and panel meanings of the videos

| Video | Path | Model inputs | Driver type | Panels |
|---|---|---|---|---|
| M3 | [Open M3 video](../runs/lower_face_generator_v2_milestone3_final/heldout_hdtf_source_gt_generated_h264.mp4) | Temporally separated `AnnMarieBuerkle_0` source RGB/mask, five same-identity references, target geometry/points and compositor masks. | Same-identity held-out target articulation; no audio. Target RGB is evaluation GT, not an input. | `temporally separated source | target GT | generated` |
| M6 | [Open M6 video](../runs/lower_face_generator_v2_m6_upper_overlap_v2_comparison/heldout_hdtf_source_gt_generated_h264.mp4) | The same held-out reconstruction contract as M3, with the trained curved upper-overlap masks and alpha targets. | Same-identity target geometry; no audio. | `temporally separated source | target GT | generated` |
| M7 | [Open M7 video](../runs/lower_face_generator_v2_m7_cross_drive/AnnMarieBuerkle_source_DanKildee_audio_crossdriven_3view_h264.mp4) | Source identity/video `AnnMarieBuerkle_0`; source-frame `projection19`; source-identity references; `DanKildee1_0` Wav2Vec-L6 plus explicit prosody passed through the identity-factored audio-motion120 predictor. | True cross-speaker audio driving. Dan's GT geometry is explicitly not used. | `source | audio driver video | cross-driven result` |
| M7F | [Open M7F video](../runs/lower_face_generator_v2_m7f_comparison/hdtf_m7e_vs_m7f_h264.mp4) | Identical held-out HDTF source, references, target geometry, and masks are replayed through M7E and M7F. | Same-identity reconstruction/boundary ablation; no audio. | `M7E generated | M7F clean generated` |
| M9B | [Open M9B video](../runs/lower_face_generator_v2_m9b_acceptance/hdtf_m8_vs_m9_025x_h264.mp4) | A held-out 16-frame validation sequence: temporally separated source RGB, target geometry/GT, five references, and deterministic lower-face masks. | Same-identity sequence reconstruction; no audio. | `source | GT | M8 frame | M9B temporal` |
| R5 | [Open R5 video](../runs/lower_face_v4_r5_alignment/AnnMarieBuerkle_0_r5_alignment_review_h264.mp4) | `AnnMarieBuerkle_0` source begins at frame 120; driving geometry comes from the same clip with offset `+60`; five references; target geometry is reprojected through each source frame's `projection19` and crop affine. | Controlled same-identity time-shifted geometry driving; no audio. | Top: source/native geometry, canonical driver, reprojected driver, source-space union. Bottom: source erased in union, raw V4B completion, deterministic composite, union feather alpha. |
| R6A | [Open R6A video with synchronized driver audio](../runs/lower_face_identity_detail_v4e_crossdrive/AnnMarieBuerkle_0_r5_alignment_review_with_driver_audio_h264.mp4) | Exactly the same source, driver offset, references, and masks as R5; only the identity/detail checkpoint changes. | Controlled same-identity time-shifted geometry driving. The `+60`-frame driver audio is muxed for review only and was not a model input. | Top four placement diagnostics; bottom `R4 completion | R6A completion | R4 composite | R6A composite`. |
| R6C | [Open R6C video](../runs/lower_face_adversarial_v4g_crossdrive/AnnMarieBuerkle_0_r6a_vs_r6c.mp4) | Exactly the same R5/R6A geometry-driving context, rendered with the accepted R6A detail model and regional-PatchGAN R6C model. | Controlled same-identity geometry ablation; no audio. | `R6A composite | R6C composite` |
| R7A | [Open R7A video](../runs/lower_face_r7a_causal_audit/hdtf_r7a_causal_sweeps_h264.mp4) | One fixed HDTF source frame (`BillCassidy0_0`, frame 312), fixed references, and one geometry variable swept through five values `[-1, -0.5, 0, 0.5, 1]`. | Synthetic causal geometry intervention; no target video and no audio. | Sequential sweeps for mouth opening, width, upper-lip height, jaw opening, smile, and teeth. |

Shared RGB-generator inputs that are not necessarily visible as panels are the
masked source crop, five identity references, canonical geometry, projected
source-space landmarks, structure/mask fields, and source pose/projection. The
displayed driver or GT panel should therefore not be interpreted as a complete
list of tensors supplied to the network.

## Experiment summary

| Stage | Actual change | Demonstrated improvement | Decision |
|---|---|---|---|
| Lip-only baseline | Generated a small mouth ROI and blended it into the original expression. | Preserved most source pixels and retained sharp mouth detail. | Replaced: source jaw, wrinkles, and lip remnants contradicted the driven phoneme. |
| Dataset V2 | Masked the complete nose-safe lower face and combined accepted HDTF and VoxCeleb2 clips. | Made lips, jaw, chin, and perioral flesh a single completion problem. | Retained. |
| M3 | Added five same-identity references to full lower-face RGB completion. | Edit PSNR `21.55 -> 22.03 dB`; geometry error `7.25 -> 7.00 px`; lip error `5.51 -> 5.19 px`; teeth MAE `0.222 -> 0.189`. | Passed as first useful renderer; visually soft. |
| M4-M6 | Added ring color/gradient losses, pose-aware upper boundary, and supervised overlap alpha. | M4 boundary color error improved `27.9%`, gradient error `44.1%`, ring-alpha error `83.3%`. M6 upper color improved `36.0%`, upper-alpha error `92.5%`. | Boundary logic retained. |
| M7F | Added boundary-conditioned low-frequency correction. | Upper-boundary color error improved another `33.6%`. | Retained as compositing evidence, not sync evidence. |
| M8 | Full accepted mixed-domain frame training. | Versus M7F: PSNR `20.181 -> 20.811 dB`, SSIM `0.6049 -> 0.6357`, LPIPS `0.1222 -> 0.1189`, geometry error `9.223 -> 8.215 px`, teeth MAE `0.1908 -> 0.1546`. | Strongest M-series frame checkpoint. |
| M9/M9B | Froze M8 and added causal temporal residuals; M9B added perceptual/high-frequency distillation. | Temporal RGB `0.03473 -> 0.03400`; alpha temporal excess `0.04320 -> 0.00355`; PSNR `20.307 -> 20.870 dB`. | Qualified near-pass: LPIPS remained worse than M8. |
| V3 | Increased capacity from `3.76M` to `11.93M` using refinement towers. | Could sharpen a selected articulation. | Rejected as causal solution: more capacity did not make geometry control the result. |
| V4A | Geometry-only structure U-Net; no RGB, source, reference, or audio input. | Mixed-domain lip IoU `0.9728/0.9462`, motion IoU `0.9550/0.9052`, edit IoU `0.9611/0.9209`; target retrieval `1.0`. | Passed; proves geometry can own spatial structure. |
| V4B | Geometry-indexed five-reference texture sampling plus direct RGB decoding. | PSNR `23.71/22.19 dB`; correct geometry beats shuffled geometry; reference-swap drift `1.04/1.95 px`. | Control gates passed, but soft reference/direct mouth mixing later caused ghosting. |
| R0-R3 | Formalized coordinates, reprojected target geometry through source `projection19`, and regenerated masks in source space. | Removed a placement error that had been incorrectly attributed to rendering. | Retained as mandatory coordinate contract. |
| R4/R5 | First accepted RGB under corrected coordinates; then time-shifted same-identity cross-articulation placement. | Demonstrated that target articulation can be placed in the source pose and crop. | Passed placement gate; still soft. |
| R6A | Frozen-base identity/detail residual. | Added source-context detail without changing the coordinate contract. | Limited: only `29-32%` of target high-frequency energy recovered. |
| R6C | Geometry-conditioned regional PatchGAN critics. | Controlled pilot improved local lip/teeth texture. | Full-data continuation rejected: edge-dominant residuals accumulated. |
| R7A | Fixed source/reference context and swept mouth-open, width, jaw, smile, and teeth independently. | Exposed failures hidden by reconstruction averages. | Audit retained; base model failed jaw/teeth authority. |
| R7B | Added bounded geometry authority adapter and dedicated teeth branch. | All six controls passed both domains; epoch-1 PSNR cost only `0.187/0.181 dB`. | Passed causal geometry gate. |
| R7C | Added 17-step Wav2Vec-L6 window and matched-versus-shuffled ranking with withheld fine geometry. | Audio advantage `+0.000470` HDTF and `+0.000147` VoxCeleb2; nonzero localized audio response. | Passed pilot, but one of eight visual samples still had negative advantage. |
| R7D | Added 16-frame Stable SyncNet supervision to a frame-wise adapter. | Could improve critic score. | Rejected: no coherent sequence trajectory. |
| R7E | Added explicit dilated Conv3D processing over 16 frames. | Passed timing, cross-speaker, quality, and geometry-regression numerical gates. | Visually rejected: V4B had already introduced two lip contours. |
| V5 contract | Replaces reference/direct soft mixing with exclusive mouth, safe-skin, transition, source, and nose ownership. | Prevents two RGB branches from owning the same mouth neighborhood by construction. | Contract and visualization complete; renderer retraining not yet performed. |

## Visual evidence

### V4A: geometry-only structure

![V4A overfit structure](../runs/lower_face_structure_v4a_overfit_final/preview_step_000200.jpg)

This experiment isolates geometry from appearance. Its success demonstrates
that source/reference RGB is not required to predict target lip, motion, and
edit support.

![V4A mixed-domain validation](../runs/lower_face_structure_v4a_mixed50/preview_epoch_001.jpg)

The mixed-domain sheet verifies that structure generalizes beyond the one-face
overfit and responds to shuffled geometry.

### V4B: geometry-indexed texture

![V4B texture result](../runs/lower_face_texture_v4b_final/preview_epoch_005.jpg)

V4B improves identity texture by gathering five reference features at
landmarks and splatting them at target locations. The same learned
`reference_skip` that helps texture is the origin of the later duplicate-mouth
failure when reference and direct mouths are misregistered.

### R7B: explicit geometry and teeth authority

![R7B HDTF causal controls](../runs/lower_face_r7b_selected_causal_audit/hdtf_r7a_causal_sheet.jpg)

![R7B VoxCeleb2 causal controls](../runs/lower_face_r7b_selected_causal_audit/voxceleb2_r7a_causal_sheet.jpg)

These are causal interventions, not reconstruction samples: source and
references stay fixed while one requested control changes. They show whether
the rendered image follows mouth opening, width, jaw, smile, or teeth.

### R7C: matched versus shuffled audio

![R7C matched versus shuffled audio](../runs/lower_face_r7c_audio_audit/r7c_matched_vs_shuffled_sheet.jpg)

R7C deliberately withholds detailed opening/teeth geometry in the audio-causal
branch. This prevents exact target geometry from making audio redundant and
forces matched Wav2Vec features to reconstruct part of the missing viseme.

### R7E: numerical pass, visual rejection

![Focused duplicated-lip artifact](assets/lower_face_double_lip_artifact_focus.jpg)

The focused view shows the first two-contour result in `V4B TEXTURE`. The
aligned-reference mouth and direct-RGB mouth occupy different vertical
positions; R7C and R7E inherit the invalid texture completion.

![R7E output comparison](../runs/lower_face_r7e_visual_audit/r7e_target_vs_r7c_vs_temporal_sheet.jpg)

![R7E branch-level ghosting diagnosis](../runs/lower_face_r7e_ghosting_audit/ghosting_path_sheet.jpg)

The branch sheet locates the first duplicated contour at V4B's soft
reference/direct RGB mixture. V4F, V4H, V4I, and the temporal adapter refine
that already-invalid completion rather than creating the second mouth.

### V5: corrected mask and pixel-ownership contract

![V5 strict same-frame GT QA](assets/lower_face_mask_contract_v5.jpg)

The same-frame sheet uses one timestamp for every RGB image, landmark, and mask
within each domain row. It is the valid pixel-alignment QA.

![V5 cross-articulation placement](assets/lower_face_mask_contract_v5_cross_articulation.jpg)

The cross-articulation sheet intentionally reprojects driving `t=3` into source
`t=13`. It validates coordinate placement and mutually exclusive ownership; the
driving RGB is not pixel GT for the source frame.

## What improved, and what did not

The experiments established four real improvements:

1. Full lower-face completion models jaw and flesh motion that lip-only pasting
   cannot represent.
2. Source-space reprojection fixes genuine placement errors before RGB
   generation begins.
3. Geometry and audio authority can be tested causally instead of inferred from
   reconstruction PSNR.
4. Boundary and temporal losses materially reduce seams and jitter.

They also established three negative results:

1. More capacity or more epochs alone does not create causal geometry control.
2. A frame-wise model can satisfy a sync critic without learning coherent
   temporal articulation.
3. Good aggregate metrics cannot rescue a renderer that produces two lip
   contours.

V5 addresses the third failure structurally. Its next meaningful evidence must
come from a newly trained exclusive-ownership RGB renderer; applying the new
mask only at inference would not remove the reference-mouth features already
learned inside V4B.
