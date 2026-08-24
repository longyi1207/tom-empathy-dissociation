#!/usr/bin/env bash
# Generalized self-healing loop (v2 of infra/watchdog.sh, 2026-08-22 night 2):
# supports parameterized run_id / tmux session name / GPU / config / vectors /
# tasks, so multiple independent eval_matrix jobs can run in parallel (one per
# GPU) each with their own watchdog, without colliding on session names or
# hardcoded paths the way the original watchdog.sh does.
#
# Usage (run ON the box, inside its own tmux session):
#   bash infra/watchdog2.sh <session_name> <run_id> <cuda_devices> <config_path> <vectors_path> <tasks_csv>
set -uo pipefail
SESSION="${1:?usage: watchdog2.sh <session_name> <run_id> <cuda_devices> <config_path> <vectors_path> <tasks_csv>}"
RUN_ID="${2:?missing run_id}"
CUDA_VISIBLE_DEVICES="${3:?missing cuda_devices}"
CONFIG="${4:?missing config_path}"
VECTORS="${5:?missing vectors_path}"
TASKS="${6:?missing tasks_csv}"

REMOTE_DIR="/home/azureuser/localfiles/tom_empathy"
VENV_DIR="/mnt/tom_empathy/venv"
HF_HOME="/mnt/tom_empathy/cache/huggingface"
PIP_CACHE_DIR="/mnt/tom_empathy/cache/pip"
LOG="$REMOTE_DIR/outputs/logs/${RUN_ID}.log"
WATCHDOG_LOG="$REMOTE_DIR/outputs/logs/watchdog_${SESSION}.log"
DONE_MARKER="=== DONE (or see log for failure) ==="
CHECK_INTERVAL=120

cd "$REMOTE_DIR"
mkdir -p outputs/logs

wlog() { echo "[watchdog2:$SESSION $(date -u -Iseconds)] $*" | tee -a "$WATCHDOG_LOG"; }

wlog "started, watching session '$SESSION', run_id=$RUN_ID, GPUs=$CUDA_VISIBLE_DEVICES, config=$CONFIG, tasks=$TASKS"

while true; do
  if [ -f "$LOG" ] && tail -c 500 "$LOG" 2>/dev/null | grep -qF "$DONE_MARKER"; then
    wlog "DONE marker found in $LOG -- job finished, watchdog exiting"
    break
  fi

  if tmux has-session -t "=$SESSION" 2>/dev/null; then
    : # alive
  else
    wlog "session '$SESSION' not found and no DONE marker -- relaunching (resumes from checkpoints)"
    tmux new-session -d -s "$SESSION" "
      cd $REMOTE_DIR
      source $VENV_DIR/bin/activate
      export CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
      export HF_HOME=$HF_HOME
      export PIP_CACHE_DIR=$PIP_CACHE_DIR
      set -a; [ -f .env ] && source .env; set +a
      export HF_TOKEN=\"\${HUGGING_FACE_TOKEN:-\$HF_TOKEN}\"
      echo '=== watchdog2 relaunch $(date -u -Iseconds) ===' | tee -a $LOG
      python3 scripts/run_eval_matrix.py --run-id $RUN_ID --config $CONFIG --vectors $VECTORS --tasks $TASKS 2>&1 | tee -a $LOG
      echo '$DONE_MARKER' | tee -a $LOG
    "
    wlog "relaunched"
  fi

  sleep "$CHECK_INTERVAL"
done
