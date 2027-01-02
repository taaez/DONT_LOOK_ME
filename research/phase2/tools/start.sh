#!/bin/bash
# Starts the phase 2 run in the background so a dropped SSH session does not stop it.
cd "$(dirname "$0")" || exit 1
PY="$HOME/DONT_LOOK_ME/.venv/bin/python"
[ -x "$PY" ] || { echo "Pi에서 $PY 를 찾지 못했다"; exit 1; }
if pgrep -f "dlm_phase2/run.py" >/dev/null; then
  echo "이미 돌고 있다. 진행 상황만 보여 준다."
else
  echo "---- start" >> run.log
  setsid nohup "$PY" -u "$PWD/run.py" >> run.log 2>&1 < /dev/null &
  sleep 1
fi
echo "창을 닫거나 Ctrl+C를 눌러도 실험은 계속된다."
tail -n 25 -f run.log &
T=$!
trap 'kill $T 2>/dev/null' EXIT
sleep 3
while pgrep -f "dlm_phase2/run.py" >/dev/null; do sleep 3; done
sleep 2
[ -f results/DONE ] && echo "=== 완료. 2번 파일로 결과를 가져올 것 ===" || echo "=== 중간에 멈췄다. 위 마지막 줄을 확인할 것 ==="
