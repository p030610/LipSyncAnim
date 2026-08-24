#!/usr/bin/env bash
set -euo pipefail

TS="${BACKUP_TS:-$(date -u +%Y%m%d_%H%M%S)}"
HOST="${BACKUP_HOST:-$(hostname)}"
BACKUP_ROOT="${BACKUP_ROOT:-/home/ubuntu/migration_backup_${HOST}_${TS}}"
S3_DEST="${S3_DEST:-}"
RSYNC_DEST="${RSYNC_DEST:-}"
RSYNC_SSH="${RSYNC_SSH:-}"
CREATE_ARCHIVE="${CREATE_ARCHIVE:-0}"
ARCHIVE_DIR="${ARCHIVE_DIR:-/home/ubuntu/migration_archives}"
SPLIT_SIZE="${SPLIT_SIZE:-8G}"
INCLUDE_VSCODE="${INCLUDE_VSCODE:-0}"
INCLUDE_PIP_CACHE="${INCLUDE_PIP_CACHE:-0}"

log() {
  printf '[backup-migration] %s\n' "$*"
}

copy_if_exists() {
  local src="$1"
  local dest_parent="$2"
  if [ -e "$src" ]; then
    mkdir -p "$dest_parent"
    log "copy $src -> $dest_parent/"
    rsync -aH --numeric-ids --info=progress2 "$src" "$dest_parent/"
  else
    log "skip missing $src"
  fi
}

safe_env_dump() {
  env | sort | sed -E '/(TOKEN|SECRET|PASSWORD|PASS|AUTH|CREDENTIAL|ACCESS_KEY|PRIVATE_KEY|SESSION)/Id'
}

mkdir -p "$BACKUP_ROOT/files/home/ubuntu" "$BACKUP_ROOT/manifest"

log "backup root: $BACKUP_ROOT"

{
  echo "timestamp_utc=$TS"
  echo "host=$HOST"
  echo "user=$(whoami)"
  echo "pwd=$(pwd)"
  echo
  uname -a || true
  echo
  df -h || true
  echo
  for p in \
    /home/ubuntu/LipSyncAnim \
    /home/ubuntu/data \
    /home/ubuntu/.codex \
    /home/ubuntu/.claude \
    /home/ubuntu/.claude.json \
    /home/ubuntu/.ssh \
    /home/ubuntu/.aws \
    /home/ubuntu/.vscode-server
  do
    if [ -e "$p" ]; then
      du -sh "$p" 2>/dev/null || ls -ld "$p"
    else
      echo "MISSING $p"
    fi
  done
} > "$BACKUP_ROOT/manifest/system_and_sizes.txt"

safe_env_dump > "$BACKUP_ROOT/manifest/env_safe_no_secrets.txt" || true

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi > "$BACKUP_ROOT/manifest/nvidia_smi.txt" || true
fi

if [ -d /home/ubuntu/LipSyncAnim/.git ]; then
  (
    cd /home/ubuntu/LipSyncAnim
    git status --short --branch
    echo
    git rev-parse HEAD
    echo
    git remote -v
  ) > "$BACKUP_ROOT/manifest/LipSyncAnim_git_state.txt" || true
fi

if [ -x /home/ubuntu/LipSyncAnim/0325/.venv/bin/python ]; then
  /home/ubuntu/LipSyncAnim/0325/.venv/bin/python -m pip freeze \
    > "$BACKUP_ROOT/manifest/0325_venv_pip_freeze.txt" || true
fi

copy_if_exists /home/ubuntu/LipSyncAnim "$BACKUP_ROOT/files/home/ubuntu"
copy_if_exists /home/ubuntu/data "$BACKUP_ROOT/files/home/ubuntu"

for p in \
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
  copy_if_exists "$p" "$BACKUP_ROOT/files/home/ubuntu"
done

if [ "$INCLUDE_VSCODE" = "1" ]; then
  copy_if_exists /home/ubuntu/.vscode-server "$BACKUP_ROOT/files/home/ubuntu"
else
  log "skip /home/ubuntu/.vscode-server by default; set INCLUDE_VSCODE=1 to include it"
fi

if [ "$INCLUDE_PIP_CACHE" = "1" ]; then
  mkdir -p "$BACKUP_ROOT/files/home/ubuntu/.cache"
  copy_if_exists /home/ubuntu/.cache/pip "$BACKUP_ROOT/files/home/ubuntu/.cache"
else
  log "skip /home/ubuntu/.cache/pip by default; set INCLUDE_PIP_CACHE=1 to include it"
fi

cat > "$BACKUP_ROOT/RESTORE_HINTS.md" <<'EOF'
# Migration Restore Hints

Restore onto a fresh EC2 instance as the `ubuntu` user:

```bash
rsync -aH --numeric-ids files/home/ubuntu/LipSyncAnim /home/ubuntu/
rsync -aH --numeric-ids files/home/ubuntu/data /home/ubuntu/
rsync -aH --numeric-ids files/home/ubuntu/.codex /home/ubuntu/
rsync -aH --numeric-ids files/home/ubuntu/.claude /home/ubuntu/
rsync -aH --numeric-ids files/home/ubuntu/.claude.json /home/ubuntu/
rsync -aH --numeric-ids files/home/ubuntu/.ssh /home/ubuntu/
rsync -aH --numeric-ids files/home/ubuntu/.aws /home/ubuntu/
chmod 700 /home/ubuntu/.ssh
chmod 600 /home/ubuntu/.ssh/* 2>/dev/null || true
```

After restore, verify:

```bash
cd /home/ubuntu/LipSyncAnim
git status --short --branch
0325/.venv/bin/python -V
0325/.venv/bin/python -m pip freeze | head
```

The `.codex`, `.claude`, `.ssh`, and `.aws` paths may contain private credentials or session tokens. Keep this backup private.
EOF

log "local backup complete: $BACKUP_ROOT"

if [ -n "$RSYNC_DEST" ]; then
  log "rsync to remote destination: $RSYNC_DEST/$(basename "$BACKUP_ROOT")/"
  if [ -n "$RSYNC_SSH" ]; then
    RSYNC_RSH="$RSYNC_SSH" rsync -aH --numeric-ids --info=progress2 \
      "$BACKUP_ROOT/" "$RSYNC_DEST/$(basename "$BACKUP_ROOT")/"
  else
    rsync -aH --numeric-ids --info=progress2 \
      "$BACKUP_ROOT/" "$RSYNC_DEST/$(basename "$BACKUP_ROOT")/"
  fi
  log "remote rsync complete"
fi

if [ "$CREATE_ARCHIVE" = "1" ]; then
  mkdir -p "$ARCHIVE_DIR"
  archive="$ARCHIVE_DIR/$(basename "$BACKUP_ROOT").tar.zst"
  log "create archive: $archive"
  tar --xattrs --acls -C "$(dirname "$BACKUP_ROOT")" -cf - "$(basename "$BACKUP_ROOT")" \
    | zstd -T0 -3 -o "$archive"
  log "archive sha256"
  sha256sum "$archive" | tee "$archive.sha256"
  log "split archive into chunks of $SPLIT_SIZE"
  split -b "$SPLIT_SIZE" -d -a 3 "$archive" "$archive.part-"
  sha256sum "$archive".part-* > "$archive.parts.sha256"
  cat > "$ARCHIVE_DIR/RESTORE_SPLIT_ARCHIVE.md" <<EOF
# Restore Split Migration Archive

Recombine chunks:

\`\`\`bash
cat $(basename "$archive").part-* > $(basename "$archive")
sha256sum -c $(basename "$archive").sha256
tar --xattrs --acls --zstd -xf $(basename "$archive") -C /home/ubuntu
\`\`\`

If your tar does not support \`--zstd\`:

\`\`\`bash
zstd -dc $(basename "$archive") | tar --xattrs --acls -xf - -C /home/ubuntu
\`\`\`
EOF
  log "archive split complete: $ARCHIVE_DIR"
fi

if [ -n "$S3_DEST" ]; then
  if ! command -v aws >/dev/null 2>&1; then
    log "aws cli not found; cannot sync to S3_DEST=$S3_DEST"
    exit 1
  fi
  log "sync to S3: $S3_DEST"
  aws s3 sync "$BACKUP_ROOT" "$S3_DEST" --sse AES256
  log "S3 sync complete: $S3_DEST"
fi

log "done"
