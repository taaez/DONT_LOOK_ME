#!/bin/bash
# 정비모드/운영모드 설치. Pi에서 실행: sudo bash deploy/install.sh
# 랜 주소는 바꾸지 않는다. 192.168.50.1로 고정하려면: sudo bash deploy/install.sh --static-ip
# 무선(Wi-Fi/블루투스)은 끄지 않는다. docs/정비모드.md의 확인을 마친 뒤 직접 끈다.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "sudo로 실행하세요: sudo bash deploy/install.sh"; exit 1; }
cd "$(dirname "$0")"

APP=/home/dontlookme/DONT_LOOK_ME
[ -x "$APP/.venv/bin/python" ] || { echo "가상환경이 없습니다: $APP/.venv"; exit 1; }

# 카메라 16:9(640x360)에 맞춘 YOLO 입력 224x384. 만들기(PC에서, 저장소 루트):
#   python src/person_mask.py --export ncnn --imgsz 224 384
#   mv weights/yolov8n-seg_ncnn_model weights/v8n_224x384_ncnn_model
MODEL=weights/v8n_224x384_ncnn_model
[ -d "$APP/$MODEL" ] || { echo "NCNN 모델이 없습니다: $APP/$MODEL (만드는 방법은 install.sh 위쪽 주석)"; exit 1; }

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
# --imgsz는 모델을 변환한 크기(세로 가로)를 그대로 적는다. 숫자 하나면 정사각형으로 돌아 느려진다.
DLM_MODEL="--width 640 --height 360 --imgsz 224 384 --weights $MODEL"
CONF
fi
# 원본 보관 줄이 없으면 꺼진 상태로 추가한다. 켜는 방법: docs/원본보관_설정.md
if ! grep -q '^DLM_VAULT=' /etc/default/dontlookme; then
    cat >> /etc/default/dontlookme <<'CONF'
# 원본 보관: 열쇠(~/vault_keys.txt), age, /mnt/dlm 준비 후 아래 줄의 #을 지우고 빈 줄을 지운다
# DLM_VAULT="--vault /home/dontlookme/vault --vault-tmp /mnt/dlm/raw"
DLM_VAULT=""
CONF
fi

install -d -o dontlookme -g dontlookme /var/lib/dontlookme
install -m 755 dlm-mode.sh /usr/local/bin/dlm-mode.sh
install -m 755 dlm-portal.sh /usr/local/bin/dlm-portal.sh
install -d /usr/local/lib/dlm/notice
install -m 644 dlm_notice.py dlm_panel.py dlm_web_panel.py /usr/local/lib/dlm/
install -m 644 notice/operation.png notice/maintenance.png /usr/local/lib/dlm/notice/
install -m 644 dontlookme.service dlm-mode.service dlm-notice@.service dlm-panel.service dlm-portal.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable dlm-mode.service
systemctl restart dlm-mode.service
# 이미 켜져 있던 제어패널, 마스킹은 예전 코드로 계속 돌므로 다시 켠다 (꺼져 있으면 그대로 둔다)
systemctl try-restart dlm-panel.service dlm-portal.service dontlookme.service
echo "설치 완료. 지금 모드: journalctl -u dlm-mode -n 1"
echo "정비모드 웹 제어패널: http://192.168.50.1/ (아무 노트북이나 랜선 연결 시 자동 팝업/접속)"
