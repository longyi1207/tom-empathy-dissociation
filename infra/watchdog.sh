#!/usr/bin/env bash
# Self-healing loop for the P4 eval-matrix tmux session -- runs ON the box in
# its OWN detached tmux session ("tom_empathy_watchdog"), independent of any
# laptop-side polling. 2026-08-22: the "tom_empathy" session died twice in
# one night for two different reasons (systemd linger, then an
# unexplained-but-probably-host-level interruption that also hit a sibling
# project's session around the same timestamp) -- checking every 25 min from
# the laptop meant up to 25 min of dead time per incident. This checks every
# 2 min and relaunches immediately, so it survives unattended overnight.
#
# Usage (run this ON the box, inside its own tmux session):
#   bash infra/watchdog.sh <run_id>
set -uo pipefail  # NOT -e: a single failed check must not kill the watchdog loop
RUN_ID="${1:?usage: watchdog.sh <run_id>}"
REMOTE_DIR="/home/azureuser/localfiles/tom_empathy"
VENV_DIR="/mnt/tom_empathy/venv"
HF_HOME="/mnt/tom_empathy/cache/huggingface"
PIP_CACHE_DIR="/mnt/tom_empathy/cache/pip"
CUDA_VISIBLE_DEVICES="6,7"
LOG="$REMOTE_DIR/outputs/logs/${RUN_ID}.log"
WATCHDOG_LOG="$REMOTE_DIR/outputs/logs/watchdog.log"
DONE_MARKER="=== DONE (or see log for failure) ==="
CHECK_INTERVAL=120

cd "$REMOTE_DIR"
mkdir -p outputs/logs

wlog() { echo "[watchdog $(date -u -Iseconds)] $*" | tee -a "$WATCHDOG_LOG"; }

wlog "started, watching tmux session '$RUN_ID'-adjacent session 'tom_empathy', run_id=$RUN_ID"

while true; do
  if [ -f "$LOG" ] && tail -c 500 "$LOG" 2>/dev/null | grep -qF "$DONE_MARKER"; then
    wlog "DONE marker found in $LOG -- job finished, watchdog exiting"
    break
  fi

  if tmux has-session -t =tom_empathy 2>/dev/null; then
    : # alive, nothing to do
  else
    wlog "tom_empathy session not found and no DONE marker -- relaunching (resumes from checkpoints)"
    tmux new-session -d -s tom_empathy "
      cd $REMOTE_DIR
      source $VENV_DIR/bin/activate
      export CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
      export HF_HOME=$HF_HOME
      export PIP_CACHE_DIR=$PIP_CACHE_DIR
      set -a; [ -f .env ] && source .env; set +a
      export HF_TOKEN=\"\${HUGGING_FACE_TOKEN:-\$HF_TOKEN}\"
      echo '=== watchdog relaunch $(date -u -Iseconds) ===' | tee -a outputs/logs/${RUN_ID}.log
      python3 scripts/run_eval_matrix.py --run-id $RUN_ID --vectors outputs/vectors/axes_vectors.pt 2>&1 | tee -a outputs/logs/${RUN_ID}.log
      echo '$DONE_MARKER' | tee -a outputs/logs/${RUN_ID}.log
    "
    wlog "relaunched"
  fi

  sleep "$CHECK_INTERVAL"
done
