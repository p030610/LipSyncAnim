#!/usr/bin/env bash
set -euo pipefail

TS="${BACKUP_TS:-$(date -u +%Y%m%d_%H%M%S)}"
HOST="${BACKUP_HOST:-$(hostname)}"
BUCKET="${BACKUP_BUCKET:-lipsync-stage1-sungjaepark-854563724162-ap-southeast-2-an}"
S3_DEST="${S3_DEST:-s3://${BUCKET}/migration_backups/${HOST}_${TS}_direct_archive}"
ARCHIVE_DIR="${ARCHIVE_DIR:-/home/ubuntu/migration_archives_${HOST}_${TS}_direct}"
MANIFEST_DIR="${MANIFEST_DIR:-/home/ubuntu/migration_manifest_${HOST}_${TS}_direct}"
SPLIT_SIZE="${SPLIT_SIZE:-8G}"
LATEST="${LATEST:-/home/ubuntu/migration_backup_latest_s3.txt}"

log() {
  printf '[s3-direct-backup] %s\n' "$*"
}

trap 'rc=$?; log "ERROR line=$LINENO rc=$rc"; exit "$rc"' ERR

mkdir -p "$ARCHIVE_DIR" "$MANIFEST_DIR"

log "timestamp: $TS"
log "host: $HOST"
log "archive dir: $ARCHIVE_DIR"
log "manifest dir: $MANIFEST_DIR"
log "s3 dest: $S3_DEST"

log "write manifest"
{
  echo "timestamp_utc=$TS"
  echo "host=$HOST"
  echo "user=$(whoami)"
  echo "s3_dest=$S3_DEST"
  echo
  uname -a || true
  echo
  df -h || true
  echo
} > "$MANIFEST_DIR/system_and_sizes.txt"

log "append size manifest"
for path in \
  /home/ubuntu/LipSyncAnim \
  /home/ubuntu/data \
  /home/ubuntu/.codex \
  /home/ubuntu/.claude \
  /home/ubuntu/.claude.json \
  /home/ubuntu/.ssh \
  /home/ubuntu/.aws \
  /home/ubuntu/.gitconfig \
  /home/ubuntu/.bashrc \
  /home/ubuntu/.profile \
  /home/ubuntu/.config \
  /home/ubuntu/.local
do
  if [ -e "$path" ]; then
    du -sh "$path" >> "$MANIFEST_DIR/system_and_sizes.txt" 2>/dev/null || true
  else
    printf 'MISSING\t%s\n' "$path" >> "$MANIFEST_DIR/system_and_sizes.txt"
  fi
done

log "write environment manifest"
env | sort | grep -viE '(TOKEN|SECRET|PASSWORD|PASS|AUTH|CREDENTIAL|ACCESS_KEY|PRIVATE_KEY|SESSION)' \
  > "$MANIFEST_DIR/env_safe_no_secrets.txt" || true

log "write AWS identity manifest"
aws sts get-caller-identity > "$MANIFEST_DIR/aws_identity.json" || true

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi > "$MANIFEST_DIR/nvidia_smi.txt" || true
fi

if [ -d /home/ubuntu/LipSyncAnim/.git ]; then
  (
    cd /home/ubuntu/LipSyncAnim
    git status --short --branch
    echo
    git rev-parse HEAD
    echo
    git remote -v
  ) > "$MANIFEST_DIR/LipSyncAnim_git_state.txt" || true
fi

if [ -x /home/ubuntu/LipSyncAnim/0325/.venv/bin/python ]; then
  /home/ubuntu/LipSyncAnim/0325/.venv/bin/python -m pip freeze \
    > "$MANIFEST_DIR/0325_venv_pip_freeze.txt" || true
fi

cat > "$MANIFEST_DIR/RESTORE_FROM_S3.md" <<EOF
# Restore from S3 split archive

Download all objects in this S3 prefix, then run:

\`\`\`bash
cat migration_${HOST}_${TS}.tar.zst.part-* > migration_${HOST}_${TS}.tar.zst
sha256sum -c migration_${HOST}_${TS}.tar.zst.sha256
sudo tar --xattrs --acls --zstd -xf migration_${HOST}_${TS}.tar.zst -C /
\`\`\`

If your tar does not support \`--zstd\`:

\`\`\`bash
zstd -dc migration_${HOST}_${TS}.tar.zst | sudo tar --xattrs --acls -xf - -C /
\`\`\`

This archive contains private context and credentials paths such as
\`~/.codex\`, \`~/.claude\`, \`~/.ssh\`, and \`~/.aws\`. Keep it private.
EOF

archive="$ARCHIVE_DIR/migration_${HOST}_${TS}.tar.zst"
archive_base="$(basename "$archive")"

log "create archive: $archive"
tar --xattrs --acls --ignore-failed-read --warning=no-file-changed -C / -cf - \
  home/ubuntu/LipSyncAnim \
  home/ubuntu/data \
  home/ubuntu/.codex \
  home/ubuntu/.claude \
  home/ubuntu/.claude.json \
  home/ubuntu/.ssh \
  home/ubuntu/.aws \
  home/ubuntu/.gitconfig \
  home/ubuntu/.bashrc \
  home/ubuntu/.profile \
  home/ubuntu/.config \
  home/ubuntu/.local \
  "${MANIFEST_DIR#/}" \
  | zstd -T0 -3 -o "$archive"

log "sha256 archive"
sha256sum "$archive" | tee "$archive.sha256"

log "split archive: $SPLIT_SIZE chunks"
split -b "$SPLIT_SIZE" -d -a 3 "$archive" "$archive.part-"
sha256sum "$archive".part-* > "$archive.parts.sha256"

{
  echo "timestamp_utc=$TS"
  echo "host=$HOST"
  echo "archive_dir=$ARCHIVE_DIR"
  echo "archive=$archive"
  echo "s3_dest=$S3_DEST"
} > "$LATEST"

log "upload checksums and manifest"
aws s3 cp "$archive.sha256" "$S3_DEST/" --sse AES256
aws s3 cp "$archive.parts.sha256" "$S3_DEST/" --sse AES256
aws s3 cp "$MANIFEST_DIR/" "$S3_DEST/manifest/" --recursive --sse AES256

log "upload split archive parts"
aws s3 cp "$ARCHIVE_DIR/" "$S3_DEST/" \
  --recursive \
  --exclude "*" \
  --include "${archive_base}.part-*" \
  --sse AES256

printf 'completed_utc=%s\n' "$(date -u +%Y%m%d_%H%M%S)" >> "$LATEST"
aws s3 cp "$LATEST" "$S3_DEST/migration_backup_latest_s3.txt" --sse AES256

log "done: $S3_DEST"
