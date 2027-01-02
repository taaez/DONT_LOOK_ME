#!/bin/bash
# 랜선이 꽂히면 정비모드(마스킹 정지), 빠지면 운영모드(마스킹 시작)로 바꾼다.
# 상태가 바뀔 때만 동작하므로, 정비모드에서 손으로 켠 서비스는 끄지 않는다.
CARRIER=${DLM_CARRIER:-/sys/class/net/eth0/carrier}
SERVICE=dontlookme.service
PANEL=dlm-panel.service
PORTAL=dlm-portal.service
SETTLE=${DLM_SETTLE:-2}   # 이 시간(초) 동안 상태가 같아야 전환한다 (접촉 불량 대비)

# 읽을 수 없으면 랜선이 없는 것으로 본다 (운영모드가 기본)
cable() { [ "$(cat "$CARRIER" 2>/dev/null)" = "1" ] && echo 1 || echo 0; }

# 디스플레이에 안내 화면을 띄운다. 기다리지 않고, 실패해도 전환을 막지 않는다.
notice() {
    systemctl stop --no-block "dlm-notice@$2.service" 2>/dev/null
    systemctl start --no-block "dlm-notice@$1.service" 2>/dev/null
    return 0
}

prev=""
while true; do
    now=$(cable)
    if [ "$now" != "$prev" ]; then
        sleep "$SETTLE"
        if [ "$(cable)" = "$now" ]; then
            if [ "$now" = 1 ]; then
                echo "정비모드: 마스킹 정지, 5인치 정비 안내 표시 및 웹 제어패널·Captive Portal 시작"
                systemctl stop "$SERVICE" && prev=$now
                notice maintenance operation
                systemctl start --no-block "$PANEL" 2>/dev/null
                systemctl start --no-block "$PORTAL" 2>/dev/null
            else
                echo "운영모드: Captive Portal·웹 제어패널 종료, 5인치 운영 안내 표시 및 마스킹 시작"
                systemctl stop --no-block "$PORTAL" 2>/dev/null
                systemctl stop --no-block "$PANEL" 2>/dev/null
                notice operation maintenance
                systemctl start "$SERVICE" && prev=$now
            fi
        fi
    fi
    sleep 1
done
