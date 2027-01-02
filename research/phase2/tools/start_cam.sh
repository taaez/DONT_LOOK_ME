#!/bin/bash
cd "$(dirname "$0")" || exit 1
PY="$HOME/DONT_LOOK_ME/.venv/bin/python"
[ -d models ] && [ -d main ] || { echo "1_start.bat를 먼저 실행해야 한다"; exit 1; }
if pgrep -f "dlm_phase2/cam.py" >/dev/null; then
  echo "이미 돌고 있다. 진행 상황만 보여 준다."
else
  : > cam.log
  setsid nohup "$PY" -u "$PWD/cam.py" >> cam.log 2>&1 < /dev/null &
  sleep 1
fi
tail -n 30 -f cam.log &
T=$!
trap 'kill $T 2>/dev/null' EXIT
sleep 3
while pgrep -f "dlm_phase2/cam.py" >/dev/null; do sleep 2; done
sleep 1
[ -f results/DONE_E ] && echo "=== 완료. 2번 파일로 결과를 가져올 것 ===" || echo "=== 중간에 멈췄다. 위 내용을 확인할 것 ==="
