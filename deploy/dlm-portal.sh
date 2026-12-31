#!/bin/bash
# 정비모드 전용 유선 LAN Captive Portal (DHCP + DNS).
# dlm-portal.service로 랜선 연결 시에만 실행되고, 랜선을 뽑으면 즉시 종료된다.
#
# 안전장치:
# - 이미 외부 공유기/학내망에서 DHCP IPv4(192.168.50.x, 169.254.x.x 외)를 받아온 경우
#   외부 망에 간섭하지 않도록 DHCP 서버를 띄우지 않고 종료한다.
set -euo pipefail

IFACE=${DLM_IFACE:-eth0}
PORTAL_IP=${DLM_PORTAL_IP:-192.168.50.1}
LEASE_FILE=/tmp/dlm-dnsmasq.leases

if [ ! -x /usr/sbin/dnsmasq ]; then
    echo "dnsmasq가 없어 Captive Portal을 생략합니다."
    exit 0
fi

# 외부 공유기에서 이미 받은 IPv4가 있으면 DHCP 서버를 띄우지 않는다.
existing_ip=$(ip -4 -o addr show dev "$IFACE" scope global 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n1 || true)
if [ -n "$existing_ip" ] && [ "$existing_ip" != "$PORTAL_IP" ] && [[ "$existing_ip" != 169.254.* ]]; then
    echo "외부 네트워크 IP($existing_ip) 감지: 유선 DHCP 서버를 실행하지 않습니다."
    exit 0
fi

# eth0에 정비모드 포털 IP(192.168.50.1/24) 부여 (IPv6 링크-로컬은 그대로 유지)
ip addr replace "${PORTAL_IP}/24" dev "$IFACE"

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
