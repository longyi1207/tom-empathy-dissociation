#!/usr/bin/env bash
# Sync code/tom_empathy to the shared AML box and set up a venv there.
# We're a guest on this box (shortcut_forensics' session provisions and
# owns its lifecycle via launch_aml.sh) -- this script does NOT install
# cron/autokill/relaunch. It only syncs our own directory and installs deps.
#
# Usage: infra/bootstrap.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
AI_NOTES_ROOT="$(cd "$ROOT/../.." && pwd)"

source "$ROOT/infra/config.remote.env"

# Connection info: prefer explicit SSH_HOST/PORT/USER/KEY_PATH if the caller
# already exported them (e.g. Long pasted connection details directly);
# otherwise read shortcut_forensics' active env (same box, they provisioned it).
if [[ -z "${SSH_HOST:-}" ]]; then
  SF_ENV="$ROOT/infra/${SHORTCUT_FORENSICS_ACTIVE_ENV}"
  if [[ ! -f "$SF_ENV" ]]; then
    echo "[bootstrap] no SSH_HOST set and no $SF_ENV found." >&2
    echo "[bootstrap] either export SSH_HOST/SSH_PORT/SSH_USER/SSH_KEY_PATH yourself," >&2
    echo "[bootstrap] or wait for the shortcut_forensics session to run launch_aml.sh." >&2
    exit 1
  fi
  # shellcheck disable=SC1090
  source "$SF_ENV"
fi

SSH_PORT="${SSH_PORT:-22}"
SSH_KEY="${SSH_KEY_PATH:?SSH_KEY_PATH missing from sourced env}"
SSH_OPTS=(-i "$SSH_KEY" -p "$SSH_PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=15)
# scp takes -P (capital) for port, not -p like ssh/rsync's -e "ssh ..." string --
# reusing SSH_OPTS as-is for scp makes it swallow "$SSH_PORT" as a source
# filename (scp's -p means "preserve mtimes", takes no argument). Separate array.
SCP_OPTS=(-i "$SSH_KEY" -P "$SSH_PORT" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15)

log() { echo "[bootstrap-tom_empathy@$SSH_HOST:$SSH_PORT] $*"; }

log "waiting for SSH ..."
for i in $(seq 1 60); do
  ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SSH_HOST}" "echo ok" 2>/dev/null && break
  sleep 10
done

ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SSH_HOST}" "mkdir -p $REMOTE_DIR"

log "rsync code/tom_empathy ..."
rsync -az -e "ssh ${SSH_OPTS[*]}" \
  --exclude '.venv' --exclude 'outputs/' --exclude '__pycache__/' --exclude '*.pt' \
  "$ROOT/" "${SSH_USER}@${SSH_HOST}:${REMOTE_DIR}/"

log "sync minimal secrets (Azure OpenAI + HF token only, never the full .env) ..."
TMPENV=$(mktemp); chmod 600 "$TMPENV"
python3 - "$AI_NOTES_ROOT/.env" >"$TMPENV" <<'PYEOF'
import sys
path = sys.argv[1]
keep = {
    "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT",
    "AZURE_OPENAI_API_VERSION", "OPENAI_PREFER_AZURE", "OPENAI_API_KEY",
    "HUGGING_FACE_TOKEN",
}
with open(path) as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k = line.split("=", 1)[0].strip()
        if k in keep:
            print(line)
PYEOF
scp "${SCP_OPTS[@]}" "$TMPENV" "${SSH_USER}@${SSH_HOST}:${REMOTE_DIR}/.env"
rm -f "$TMPENV"

log "remote setup: venv (on \$VENV_DIR, /mnt -- regenerable, keeps root disk light) + deps ..."
ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SSH_HOST}" \
  REMOTE_DIR="$REMOTE_DIR" VENV_DIR="$VENV_DIR" PIP_CACHE_DIR="$PIP_CACHE_DIR" bash -s <<'REMOTE'
set -euo pipefail
cd "$REMOTE_DIR"
mkdir -p "$(dirname "$VENV_DIR")" "$PIP_CACHE_DIR"
python3 -m venv "$VENV_DIR" 2>/dev/null || true
source "$VENV_DIR/bin/activate"
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "--- nvidia-smi (full box; we only touch GPUs 6,7 via CUDA_VISIBLE_DEVICES) ---"
nvidia-smi -L || echo "WARNING: nvidia-smi not found"
REMOTE

log "bootstrap done."
log "next: infra/run_remote.sh <run_id>"
log "manual attach: ssh -i $SSH_KEY -p $SSH_PORT ${SSH_USER}@${SSH_HOST}"
