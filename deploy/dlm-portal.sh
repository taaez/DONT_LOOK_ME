#!/bin/bash
# 정비모드 전용 유선 LAN Captive Portal (DHCP + DNS).
# dlm-portal.service로 랜선 연결 시에만 실행되고, 랜선을 뽑으면 즉시 종료된다.
#
# 안전장치:
# - 이미 외부 공유기/학내망에서 DHCP IPv4(192.168.50.1, 169.254.x.x 외)를 받아온 경우
#   외부 망에 간섭하지 않도록 DHCP 서버를 띄우지 않고 종료한다. (최대 DLM_PORTAL_WAIT초 기다린 뒤 판단)
set -euo pipefail

IFACE=${DLM_IFACE:-eth0}
PORTAL_IP=${DLM_PORTAL_IP:-192.168.50.1}
LEASE_FILE=/tmp/dlm-dnsmasq.leases
NM_CON=dlm-portal

if [ ! -x /usr/sbin/dnsmasq ]; then
    echo "dnsmasq가 없어 Captive Portal을 생략합니다."
    exit 0
fi

# 외부 공유기(학내망)에 꽂혔는지 본다. 공유기 DHCP는 보통 몇 초 걸리므로 WAIT초 기다린 뒤 판단한다.
# 바로 판단하면 공유기 IP를 받기 전이라 남의 네트워크에 DHCP 서버를 띄울 수 있다.
WAIT=${DLM_PORTAL_WAIT:-5}
external_ip() {
    ip -4 -o addr show dev "$IFACE" scope global 2>/dev/null | awk '{print $4}' | cut -d/ -f1 \
        | grep -v -x "$PORTAL_IP" | grep -v '^169\.254\.' | head -n1 || true
}
for _ in $(seq "$WAIT"); do
    existing_ip=$(external_ip)
    if [ -n "$existing_ip" ]; then
        echo "외부 네트워크 IP($existing_ip) 감지: 유선 DHCP 서버를 실행하지 않습니다."
        exit 0
    fi
    sleep 1
done

# eth0에 포털 IP(192.168.50.1/24)를 붙인다.
# NetworkManager가 eth0을 맡고 있으면 ip 명령으로 붙인 주소는 NM의 DHCP 시도가 45초 뒤 실패할 때 함께 지워진다.
# 그래서 NM에 정비모드 전용 고정 주소 연결(dlm-portal)을 만들어 켠다. 끄는 것은 dlm-portal.service의 ExecStopPost.
if command -v nmcli >/dev/null && nmcli -t -f RUNNING general 2>/dev/null | grep -qx running; then
    if ! nmcli -t -f NAME con show | grep -qx "$NM_CON"; then
        nmcli con add type ethernet ifname "$IFACE" con-name "$NM_CON" connection.autoconnect no \
            ipv4.method manual ipv4.addresses "${PORTAL_IP}/24" ipv4.never-default yes \
            ipv6.method link-local >/dev/null
    fi
    nmcli con up "$NM_CON" >/dev/null
else
    ip addr replace "${PORTAL_IP}/24" dev "$IFACE"
fi

echo "정비모드 Captive Portal DHCP/DNS 시작: ${IFACE} (${PORTAL_IP})"
exec /usr/sbin/dnsmasq \
    --keep-in-foreground \
    --no-daemon \
    --no-resolv \
    --no-hosts \
    --interface="$IFACE" \
    --bind-interfaces \
    --listen-address="$PORTAL_IP" \
    --dhcp-range=192.168.50.10,192.168.50.50,255.255.255.0,10m \
    --dhcp-option=3,"$PORTAL_IP" \
    --dhcp-option=6,"$PORTAL_IP" \
    --dhcp-option=114,"http://${PORTAL_IP}/captive-portal-api" \
    --dhcp-authoritative \
    --dhcp-leasefile="$LEASE_FILE" \
    --address="/#/${PORTAL_IP}"
