#!/bin/bash
# ensure_orchestrator.sh — rawat orkestrator ratchet tetap hidup.
# Dipanggil manual saat check-in pemantauan (aman: orkestrator idempoten
# + fase recover in-flight dari .last_pushed, jadi relaunch tidak pernah
# menyebabkan push ganda).
set -u
LOG=/home/z/my-project/scripts/orchestrator.log

# 1) pastikan paket kaggle ada (container reset menghapus system packages)
if ! /usr/bin/python3 -c "import kaggle, kagglesdk" >/dev/null 2>&1; then
  echo '[ensure] reinstall kaggle+kagglesdk...'
  pip install kaggle kagglesdk --break-system-packages -q 2>&1 | tail -1
fi

# 2) relaunch bila tidak ada proses
if ! pgrep -f orchestrator_today.py >/dev/null; then
  cd /home/z/my-project/scripts
  setsid nohup /usr/bin/python3 orchestrator_today.py \
    >> orchestrator_stdout.log 2>&1 < /dev/null &
  sleep 3
  echo "[ensure] relaunched PID $(pgrep -f orchestrator_today.py | head -1)"
else
  echo "[ensure] orchestrator hidup PID $(pgrep -f orchestrator_today.py | head -1)"
fi

# 3) ringkasan terakhir
echo "--- log terakhir ---"
tail -n 6 "$LOG" 2>/dev/null
