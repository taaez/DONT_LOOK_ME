#!/bin/bash
# 정비모드/운영모드 설치. Pi에서 실행: sudo bash deploy/install.sh
# 랜 주소는 바꾸지 않는다. 192.168.50.1로 고정하려면: sudo bash deploy/install.sh --static-ip
# 무선(Wi-Fi/블루투스)은 끄지 않는다. docs/정비모드.md의 확인을 마친 뒤 직접 끈다.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "sudo로 실행하세요: sudo bash deploy/install.sh"; exit 1; }
cd "$(dirname "$0")"

APP=/home/dontlookme/DONT_LOOK_ME
[ -x "$APP/.venv/bin/python" ] || { echo "가상환경이 없습니다: $APP/.venv"; exit 1; }

MODEL=weights/v8n_256x320_ncnn_model
[ -d "$APP/$MODEL" ] || { echo "NCNN 모델이 없습니다: $APP/$MODEL"; exit 1; }

if [ "${1:-}" = --static-ip ] && ! nmcli -t -f NAME con show | grep -qx dlm-maint; then
    nmcli con add type ethernet ifname eth0 con-name dlm-maint \
        ipv4.method manual ipv4.addresses 192.168.50.1/24 ipv6.method disabled \
        connection.autoconnect-priority 100
fi

# 이미 있으면 고친 설정을 지키기 위해 덮어쓰지 않는다
if [ ! -e /etc/default/dontlookme ]; then
    cat > /etc/default/dontlookme <<CONF
# 디스플레이를 연결하면 "--fullscreen"으로 바꾼다. --no-show는 화면 출력 없이 실행만 한다.
DLM_OUTPUT="--no-show"
DLM_MODEL="--imgsz 320 --weights $MODEL"
# 원본 보관 검증(B1~B9)이 끝나면 아래 줄을 다음으로 바꾼다:
# DLM_VAULT="--vault /home/dontlookme/vault --vault-tmp /mnt/dlm/raw"
DLM_VAULT=""
CONF
fi

install -d -o dontlookme -g dontlookme /var/lib/dontlookme
install -m 755 dlm-mode.sh /usr/local/bin/dlm-mode.sh
install -d /usr/local/lib/dlm/notice
install -m 644 dlm_notice.py dlm_panel.py /usr/local/lib/dlm/
install -m 644 notice/operation.png notice/maintenance.png /usr/local/lib/dlm/notice/
install -m 644 dontlookme.service dlm-mode.service dlm-notice@.service dlm-panel.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable dlm-mode.service
systemctl restart dlm-mode.service
echo "설치 완료. 지금 모드: journalctl -u dlm-mode -n 1"
