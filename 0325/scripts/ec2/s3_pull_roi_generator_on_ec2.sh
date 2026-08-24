#!/usr/bin/env bash
set -euo pipefail

S3_ROOT="${LIPSYNC_S3_ROOT:?Set LIPSYNC_S3_ROOT, for example s3://my-bucket/lipsync-stage1}"
WORK_ROOT="${LIPSYNC_WORK_ROOT:-$HOME}"
REPO_DIR="${LIPSYNC_REPO_DIR:-$WORK_ROOT/LipSyncAnim}"
DATA_ROOT="${LIPSYNC_DATA_ROOT:-$WORK_ROOT/data/lipsync/processed}"
ROI_CHECKPOINT_NAME="${LIPSYNC_ROI_CHECKPOINT_NAME:-landmark_ref_to_rgb_roi_v2_temporal_frontalized_v19_params_holdoutP556_rand100_v1}"
ROI_CHECKPOINT_ROOT="${LIPSYNC_ROI_CHECKPOINT_ROOT:-$REPO_DIR/checkpoints}"

mkdir -p "$REPO_DIR" "$DATA_ROOT/Image" "$ROI_CHECKPOINT_ROOT/$ROI_CHECKPOINT_NAME"

echo "Syncing source, including multimodal_embedding..."
aws s3 sync "$S3_ROOT/source/" "$REPO_DIR/"

echo "Syncing reference ROI images..."
aws s3 sync "$S3_ROOT/data/Image/" "$DATA_ROOT/Image/"

echo "Syncing ROI checkpoint..."
aws s3 sync "$S3_ROOT/checkpoints/$ROI_CHECKPOINT_NAME/" "$ROI_CHECKPOINT_ROOT/$ROI_CHECKPOINT_NAME/"

echo "Checking ROI generator files..."
test -f "$REPO_DIR/multimodal_embedding/infer_audio_landmark_ref_to_rgb_roi.py"
test -f "$REPO_DIR/multimodal_embedding/infer_audio_to_rgb_roi.py"
test -f "$REPO_DIR/src/models/Mapping_network.py"
test -f "$ROI_CHECKPOINT_ROOT/$ROI_CHECKPOINT_NAME/checkpoint_best.pth"
test -f "$ROI_CHECKPOINT_ROOT/$ROI_CHECKPOINT_NAME/config.json"
test -d "$DATA_ROOT/Image"

echo "ROI generator pull complete."
echo "Next:"
echo "  cd $REPO_DIR/0325"
echo "  export LIPSYNC_DATA_ROOT=$DATA_ROOT"
echo "  export LIPSYNC_ROI_ROOT=$DATA_ROOT/Image"
echo "  export LIPSYNC_ROI_CHECKPOINT=$ROI_CHECKPOINT_ROOT/$ROI_CHECKPOINT_NAME/checkpoint_best.pth"
echo "  PYTHONPATH=$REPO_DIR python3 scripts/ec2/preflight_roi_generator.py"
