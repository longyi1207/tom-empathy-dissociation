#!/usr/bin/env bash
# Rsync outputs/runs/<run_id>/ (checkpoints + summary.json) and
# outputs/vectors/ from the shared AML box back to the laptop.
# Usage: infra/pull.sh <run_id>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/infra/config.remote.env"

RUN_ID="${1:?usage: pull.sh <run_id>}"

if [[ -z "${SSH_HOST:-}" ]]; then
  SF_ENV="$ROOT/infra/${SHORTCUT_FORENSICS_ACTIVE_ENV}"
  [[ -f "$SF_ENV" ]] || { echo "[pull] no connection info available" >&2; exit 1; }
  # shellcheck disable=SC1090
  source "$SF_ENV"
fi
SSH_PORT="${SSH_PORT:-22}"
SSH_KEY="${SSH_KEY_PATH:?missing}"
SSH_OPTS=(-i "$SSH_KEY" -p "$SSH_PORT" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15)

mkdir -p "$ROOT/outputs/runs/$RUN_ID" "$ROOT/outputs/vectors"

rsync -az -e "ssh ${SSH_OPTS[*]}" \
  "${SSH_USER}@${SSH_HOST}:${REMOTE_DIR}/outputs/runs/${RUN_ID}/" "$ROOT/outputs/runs/${RUN_ID}/" 2>&1 \
  || echo "[pull] runs/ rsync failed -- box may not be reachable right now"

rsync -az -e "ssh ${SSH_OPTS[*]}" \
  "${SSH_USER}@${SSH_HOST}:${REMOTE_DIR}/outputs/vectors/" "$ROOT/outputs/vectors/" 2>&1 \
  || echo "[pull] vectors/ rsync failed -- box may not be reachable right now"

echo "[pull] $(date -u -Iseconds) synced outputs/runs/$RUN_ID and outputs/vectors/"
