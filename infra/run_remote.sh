#!/usr/bin/env bash
# Kick off P3 (extract_axes.py) then P4 (run_eval_matrix.py) on the shared
# AML box, inside tmux so an SSH drop doesn't kill the run. Safe to re-run:
# both scripts are checkpoint-resumable (extract_axes.py is cheap enough to
# just re-run in full; run_eval_matrix.py skips already-completed items).
#
# Usage: infra/run_remote.sh <run_id> [--skip-extract]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/infra/config.remote.env"

RUN_ID="${1:?usage: run_remote.sh <run_id> [--skip-extract]}"
SKIP_EXTRACT="${2:-}"

if [[ -z "${SSH_HOST:-}" ]]; then
  SF_ENV="$ROOT/infra/${SHORTCUT_FORENSICS_ACTIVE_ENV}"
  [[ -f "$SF_ENV" ]] || { echo "[run_remote] no connection info -- run bootstrap.sh first" >&2; exit 1; }
  # shellcheck disable=SC1090
  source "$SF_ENV"
fi
SSH_PORT="${SSH_PORT:-22}"
SSH_KEY="${SSH_KEY_PATH:?missing}"
SSH_OPTS=(-i "$SSH_KEY" -p "$SSH_PORT" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15)

# ICTD hygiene pass, 2026-08-21: hard-refuse rather than silently default to
# "all GPUs" if CUDA_VISIBLE_DEVICES isn't the agreed 6,7 -- an unset/wrong
# value here is exactly the failure mode that caused ICTD's NVML bug (their
# report). We check on the LAPTOP side (before ever touching the box) and
# again INSIDE the tmux command (in case config.remote.env got hand-edited
# wrong or the wrong env file got sourced).
: "${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES not set by config.remote.env -- refusing to run rather than risk defaulting to all GPUs}"
if [[ "$CUDA_VISIBLE_DEVICES" != "6,7" ]]; then
  echo "[run_remote] REFUSING: CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES', expected '6,7' per the agreed split. If this changed, that's a cross-project renegotiation through Long, not a local edit." >&2
  exit 1
fi

# Pass a plain flag (no spaces/quotes) through the ssh env, not a pre-built
# shell command string -- 2026-08-21: EXTRACT_CMD as a quoted multi-word
# string broke here. `ssh host VAR="$VAR" cmd` flattens all trailing args
# into ONE string and sends it to the remote shell to re-tokenize from
# scratch; a value containing its own quotes+spaces gets mis-split on that
# second parse (bash then tries to exec the quoted text itself as a command
# name -> "No such file or directory"). Deciding what to run with a plain
# if/flag on the remote side avoids the double round-trip entirely.
SKIP_EXTRACT_FLAG=0
[[ "$SKIP_EXTRACT" == "--skip-extract" ]] && SKIP_EXTRACT_FLAG=1

echo "[run_remote] starting tmux session 'tom_empathy' on ${SSH_USER}@${SSH_HOST}:${SSH_PORT} (GPUs $CUDA_VISIBLE_DEVICES)"

ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SSH_HOST}" \
  REMOTE_DIR="$REMOTE_DIR" VENV_DIR="$VENV_DIR" HF_HOME="$HF_HOME" PIP_CACHE_DIR="$PIP_CACHE_DIR" \
  RUN_ID="$RUN_ID" CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
  SKIP_EXTRACT_FLAG="$SKIP_EXTRACT_FLAG" bash -s <<'REMOTE'
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?refusing on the remote side too -- see run_remote.sh comment}"
cd "$REMOTE_DIR"
source "$VENV_DIR/bin/activate"
mkdir -p outputs/logs
tmux kill-session -t tom_empathy 2>/dev/null || true
tmux new-session -d -s tom_empathy "
  cd $REMOTE_DIR
  source $VENV_DIR/bin/activate
  export CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
  export HF_HOME=$HF_HOME
  export PIP_CACHE_DIR=$PIP_CACHE_DIR
  # huggingface_hub reads HF_TOKEN / HUGGING_FACE_HUB_TOKEN, not our vault's
  # HUGGING_FACE_TOKEN key name -- map it (found the hard way: 2026-08-21,
  # gave a 401 on a real gated-looking repo before this was added).
  set -a; [ -f .env ] && source .env; set +a
  export HF_TOKEN=\"\${HUGGING_FACE_TOKEN:-\$HF_TOKEN}\"
  echo '=== P3: extract_axes ===' | tee -a outputs/logs/${RUN_ID}.log
  if [ \"$SKIP_EXTRACT_FLAG\" = \"1\" ]; then
    echo '[run_remote] --skip-extract: reusing existing outputs/vectors/axes_vectors.pt' | tee -a outputs/logs/${RUN_ID}.log
  else
    python3 src/extract_axes.py --out outputs/vectors/axes_vectors.pt 2>&1 | tee -a outputs/logs/${RUN_ID}.log
  fi
  echo '=== P4: eval matrix ===' | tee -a outputs/logs/${RUN_ID}.log
  python3 scripts/run_eval_matrix.py --run-id $RUN_ID --vectors outputs/vectors/axes_vectors.pt 2>&1 | tee -a outputs/logs/${RUN_ID}.log
  echo '=== DONE (or see log for failure) ===' | tee -a outputs/logs/${RUN_ID}.log
"
echo "tmux session 'tom_empathy' started"
REMOTE

echo "[run_remote] attach with: ssh -i $SSH_KEY -p $SSH_PORT ${SSH_USER}@${SSH_HOST} -t 'tmux attach -t tom_empathy'"
echo "[run_remote] pull results periodically with: infra/pull.sh $RUN_ID"
