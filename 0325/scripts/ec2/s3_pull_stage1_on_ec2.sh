#!/usr/bin/env bash
set -euo pipefail

S3_ROOT="${LIPSYNC_S3_ROOT:?Set LIPSYNC_S3_ROOT, for example s3://my-bucket/lipsync-stage1}"
WORK_ROOT="${LIPSYNC_WORK_ROOT:-$HOME}"
REPO_DIR="${LIPSYNC_REPO_DIR:-$WORK_ROOT/LipSyncAnim}"
DATA_ROOT="${LIPSYNC_DATA_ROOT:-$WORK_ROOT/data/lipsync/processed}"
RAW_AUDIO_ROOT="${LIPSYNC_RAW_AUDIO_ROOT:-$WORK_ROOT/data/lipsync/raw/audio}"

mkdir -p "$REPO_DIR" "$DATA_ROOT" "$RAW_AUDIO_ROOT"

echo "Syncing source from $S3_ROOT/source/ to $REPO_DIR/"
aws s3 sync "$S3_ROOT/source/" "$REPO_DIR/"

echo "Syncing data from $S3_ROOT/data/ to $DATA_ROOT/"
aws s3 sync "$S3_ROOT/data/" "$DATA_ROOT/"

echo "Syncing raw audio from $S3_ROOT/raw/audio/ to $RAW_AUDIO_ROOT/"
aws s3 sync "$S3_ROOT/raw/audio/" "$RAW_AUDIO_ROOT/"

echo "Checking pulled files..."
test -f "$REPO_DIR/0325/scripts/ec2/preflight_stage1.py"
test -d "$DATA_ROOT/features_layer6"
test -d "$DATA_ROOT/frontalized_facial81_with_only_trainsets"
test -f "$DATA_ROOT/moco_landmark_out_teeth_overfit_k_64_with_only_trainsets/final_all_labels.npy"
test -d "$RAW_AUDIO_ROOT"

echo "Pull complete."
echo "Next:"
echo "  cd $REPO_DIR/0325"
echo "  export LIPSYNC_DATA_ROOT=$DATA_ROOT"
echo "  export LIPSYNC_RAW_AUDIO_ROOT=$RAW_AUDIO_ROOT"
echo "  PYTHONPATH=src python3 scripts/ec2/preflight_stage1.py"
