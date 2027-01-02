#!/bin/bash
# $1 = record: record, then send label.html as a tar on stdout. $1 = get: send the model masks.
cd "$(dirname "$0")" || exit 1
PY="$HOME/DONT_LOOK_ME/.venv/bin/python"
[ -d models ] && [ -d main ] || { echo "1_start.bat를 먼저 실행해야 한다" >&2; exit 1; }
if [ "$1" = record ]; then
  # A new recording replaces the old one: stop its recording and mask computation.
  while pgrep -f "gt_(predict|record).py" >/dev/null; do pkill -f "gt_(predict|record).py"; sleep 1; done
  "$PY" -u gt_record.py >&2 || exit 1
  setsid nohup "$PY" -u gt_predict.py > gt/predict.log 2>&1 < /dev/null &
  tar c -C gt label.html frames.json
else
  while [ ! -f gt/PRED_DONE ]; do
    pgrep -f gt_predict.py >/dev/null || { echo "비교용 계산이 멈췄다" >&2; tail -n 20 gt/predict.log >&2; exit 1; }
    echo "계산 중: $(tail -n 1 gt/predict.log)" >&2; sleep 10
  done
  tar c -C gt single_256 track_256 single_320 track_320 single_416 track_416
fi
