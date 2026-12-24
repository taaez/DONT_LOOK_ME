#!/usr/bin/env bash
# Raspberry Pi 무선 통신 설정/현재 상태 확인 (읽기 전용)
# 저장소 루트에서: bash tools/check_wireless.sh
# 설정 파일 수정, rfkill 변경, 네트워크 재시작, 재부팅을 하지 않는다.
set -u

echo "=== DONT LOOK ME: Wireless status (read-only) ==="

echo
echo '[1] 부팅 설정 파일: disable-wifi / disable-bt'
config=''
for candidate in /boot/firmware/config.txt /boot/config.txt; do
    if [ -r "$candidate" ]; then
        config="$candidate"
        break
    fi
done

if [ -n "$config" ]; then
    printf 'config: %s\n' "$config"
    for overlay in disable-wifi disable-bt; do
        if ! grep -nE "^[[:space:]]*dtoverlay[[:space:]]*=[[:space:]]*${overlay}([[:space:]]*([#,].*)?)?$" "$config"; then
            printf '%s: 직접 설정 줄을 찾지 못함\n' "$overlay"
        fi
    done
    echo '참고: 조건부 섹션, include 및 재부팅 여부에 따라 실제 적용 상태가 다를 수 있습니다.'
else
    echo '읽을 수 있는 부팅 설정이 없습니다. Raspberry Pi OS인지 확인하세요.'
fi

echo
echo '[2] 현재 Wi-Fi 인터페이스 / PHY'
if command -v iw >/dev/null 2>&1; then
    if iw_output=$(iw dev 2>&1); then
        if [ -n "$iw_output" ]; then
            printf '%s\n' "$iw_output"
        else
            echo 'iw dev: 인터페이스가 표시되지 않음'
        fi
    else
        printf 'iw dev 확인 실패: %s\n' "$iw_output"
    fi
else
    echo 'iw 명령 없음 (미확인)'
fi
shopt -s nullglob
wifi=()
for entry in /sys/class/net/*; do
    if [ -d "$entry/wireless" ] || [ -e "$entry/phy80211" ]; then
        wifi+=("${entry##*/}")
    fi
done
phys=(/sys/class/ieee80211/*)
if [ "${#wifi[@]}" -gt 0 ] || [ "${#phys[@]}" -gt 0 ]; then
    printf 'Wi-Fi 장치가 커널에 등록됨:'
    printf ' %s' "${wifi[@]}"
    printf ' (PHY %s개)\n' "${#phys[@]}"
elif [ -d /sys/class/net ]; then
    echo 'sysfs: Wi-Fi 인터페이스/PHY를 찾지 못함'
else
    echo 'sysfs를 확인할 수 없음'
fi

echo
echo '[3] 현재 Bluetooth 컨트롤러'
if command -v bluetoothctl >/dev/null 2>&1; then
    # 데몬 미실행/응답 지연도 컨트롤러 부재로 오판하지 않는다.
    if command -v timeout >/dev/null 2>&1; then
        if bt_output=$(timeout 5 bluetoothctl list 2>&1); then
            if [ -n "$bt_output" ]; then
                printf '%s\n' "$bt_output"
            else
                echo 'bluetoothctl list: 컨트롤러가 표시되지 않음'
            fi
        else
            printf 'bluetoothctl 확인 실패 또는 시간 초과: %s\n' "$bt_output"
        fi
    else
        echo 'timeout 명령 없음: bluetoothctl 조회 생략'
    fi
else
    echo 'bluetoothctl 명령 없음 (미확인)'
fi
controllers=(/sys/class/bluetooth/hci*)
if [ "${#controllers[@]}" -gt 0 ]; then
    printf 'Bluetooth HCI가 커널에 등록됨:'
    printf ' %s' "${controllers[@]##*/}"
    printf '\n'
elif [ -d /sys/class/bluetooth ]; then
    echo 'sysfs: Bluetooth HCI를 찾지 못함'
else
    echo 'Bluetooth sysfs 클래스 없음 (드라이버 미로드 등도 가능)'
fi

echo
echo '[4] rfkill 상태 (지원되는 경우)'
if command -v rfkill >/dev/null 2>&1; then
    rfkill list || echo 'rfkill 조회 실패'
else
    echo 'rfkill 명령 없음 (미확인)'
fi

echo
echo '[5] 해석'
echo '- 두 overlay 설정이 확인되고 재부팅 후 Wi-Fi PHY/인터페이스와 Bluetooth HCI가 없으면 내장 무선 비활성화와 일치합니다.'
echo '- 장치가 등록되어 있으면 상시 비활성화로 단정하지 마세요. rfkill 차단은 별도의 런타임 상태입니다.'
echo '- 조회 실패나 장치 미표시만으로 완전한 물리적 차단을 확정할 수 없습니다. 외장 무선 어댑터도 별도 확인하세요.'
echo '- 이 스크립트는 확인만 하며 어떤 설정도 변경하지 않았습니다.'
