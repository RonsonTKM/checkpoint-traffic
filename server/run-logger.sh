#!/usr/bin/env bash
# Live logger loop for a small always-on server (installed by server/setup.sh as a systemd service).
# Every ~5 min: poll the cameras, rebuild the dashboard data, commit and push to GitHub.
# No images are kept. Exits after ~6 h so systemd restarts it with the latest code from the repo.
#
# Settings come from /etc/checkpoint-logger.env (LTA_ACCOUNT_KEY, POLL_SECONDS, ...).
{   # the braces make bash read the whole script before running it, so a 'git pull' can't change it mid-run
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
VENV=${VENV:-/opt/checkpoint-venv}
POLL_SECONDS=${POLL_SECONDS:-120}
CHUNK_MIN=${CHUNK_MIN:-5}
RUN_HOURS=${RUN_HOURS:-6}
export TZ=Asia/Singapore
export PYTHONUNBUFFERED=1

git config user.name  "checkpoint-server"
git config user.email "checkpoint-server@users.noreply.github.com"
git config pull.rebase true

log() { echo "[$(date '+%d/%m/%Y %H:%M:%S')] $*"; }

sync_repo() {
  # -X theirs: on a conflict keep this server's version of the file (it is the newer one)
  for _ in 1 2 3 4 5; do
    if git pull --rebase --autostash -X theirs -q; then
      git push -q && { log "pushed"; return 0; }
    else
      git rebase --abort 2>/dev/null || true
    fi
    sleep $((RANDOM % 15 + 5))
  done
  log "push failed after 5 tries (will retry next chunk)"
  return 1
}

# Leftover data from an interrupted run would block the pull: commit it first (it is real data), and
# autostash anything else so a local edit can't stop the update.
git add data/ docs/data/ 2>/dev/null
git diff --cached --quiet || git commit -q -m "data: leftover from previous run $(date '+%d/%m/%Y %H:%M') SGT (server)"
git pull --rebase --autostash -X theirs -q || { git rebase --abort 2>/dev/null; log "start-up pull failed, running on current code"; }
# New Python packages after a code update (e.g. onnx for the jammed-lane check, 20/12/2026)
STAMP="$VENV/.requirements.sha"
REQ_SHA=$(sha1sum requirements.txt | cut -d' ' -f1)
if [ "$(cat "$STAMP" 2>/dev/null)" != "$REQ_SHA" ]; then
  grep -v -i '^scikit-learn' requirements.txt > "$VENV/.req.txt"
  if "$VENV/bin/pip" install -q -r "$VENV/.req.txt"; then echo "$REQ_SHA" > "$STAMP"; log "packages updated"
  else log "package update failed (will retry at next restart)"; fi
fi
end=$(( $(date +%s) + RUN_HOURS * 3600 ))
log "logger started: poll every ${POLL_SECONDS}s, publish every ${CHUNK_MIN} min, no images kept"
while [ "$(date +%s)" -lt "$end" ]; do
  mkdir -p data/logs
  LOG="data/logs/server-$(date +%Y-%m-%d).log"
  "$VENV/bin/python" -u logger/collect.py --duration-min "$CHUNK_MIN" --interval "$POLL_SECONDS" --save-every 0 2>&1 | tee -a "$LOG" \
    || echo "collect chunk exited with error" | tee -a "$LOG"
  "$VENV/bin/python" -u analysis/build_dashboard.py 2>&1 | tee -a "$LOG" || true
  rm -rf images   # belt and braces: never keep camera images on this server
  git add data/ docs/data/
  if ! git diff --cached --quiet; then
    git commit -q -m "data: $(date '+%d/%m/%Y %H:%M') SGT (server)"
    sync_repo || true
  fi
done
log "planned restart to pick up new code"
exit 0
}
