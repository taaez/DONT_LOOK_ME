# DONT LOOK ME 정비모드 웹 제어패널 원클릭 실행기 (Windows PowerShell)
# 1) 고정 IP(192.168.50.1) 또는 dontlookme.local:8080 직접 접속 시도
# 2) IPv4가 없으면 이더넷 링크-로컬 IPv6로 Pi를 자동 탐색해 SSH 터널(127.0.0.1:8080) 자동 연결
param(
    [int]$Port = 8080,
    [string]$User = "dontlookme"
)

$ErrorActionPreference = "SilentlyContinue"
Write-Host "=== DONT LOOK ME 정비모드 웹 제어패널 연결 중... ===" -ForegroundColor Cyan

function Test-PanelUrl([string]$Url) {
    try {
        $r = Invoke-WebRequest -UseBasicParsing "$Url/api/state" -TimeoutSec 2
        return ($r.StatusCode -eq 200)
    } catch {
        return $false
    }
}

# 1) 이미 열려 있거나 IPv4/mDNS로 직접 접속 가능한 경우
foreach ($url in @("http://127.0.0.1:$Port", "http://192.168.50.1:$Port", "http://dontlookme.local:$Port")) {
    if (Test-PanelUrl $url) {
        Write-Host "직접 연결 성공: $url" -ForegroundColor Green
        Start-Process $url
        exit 0
    }
}

# 2) 유선 이더넷 어댑터에서 Pi IPv6 링크-로컬 주소 자동 탐색
$adapters = Get-NetAdapter | Where-Object {
    $_.Status -eq "Up" -and
    $_.InterfaceDescription -notlike "*VirtualBox*" -and
    $_.InterfaceDescription -notlike "*VMware*" -and
    $_.InterfaceDescription -notlike "*Wi-Fi*" -and
    $_.InterfaceDescription -notlike "*Wireless*" -and
    $_.InterfaceDescription -notlike "*Bluetooth*"
}

$piTarget = $null
foreach ($ad in $adapters) {
    $idx = $ad.ifIndex
    Write-Host "유선 어댑터 탐색: $($ad.Name) (ifIndex=$idx)..." -ForegroundColor DarkGray
    ping -6 -n 1 -w 600 "ff02::1%$idx" | Out-Null
    $neighbors = Get-NetNeighbor -InterfaceIndex $idx -AddressFamily IPv6 | Where-Object {
        $_.IPAddress -like "fe80::*" -and $_.State -in @("Reachable", "Stale", "Delay", "Probe")
    }
    foreach ($nb in $neighbors) {
        $piTarget = "$($nb.IPAddress)%$idx"
        break
    }
    if ($piTarget) { break }
}

if (-not $piTarget) {
    Write-Host "라즈베리파이를 찾지 못했습니다. 랜선 연결과 Pi 전원을 확인해 주세요." -ForegroundColor Red
    Read-Host "엔터를 눌러 닫기"
    exit 1
}

Write-Host "라즈베리파이 발견: $piTarget" -ForegroundColor Green
Write-Host "SSH 포트포워딩 시작 (http://127.0.0.1:$Port) — 이 창을 닫으면 연결이 종료됩니다." -ForegroundColor Yellow

# 1.5초 뒤 브라우저 자동 열기
Start-Job -ScriptBlock {
    param($p)
    Start-Sleep -Milliseconds 1500
    Start-Process "http://127.0.0.1:$p"
} -ArgumentList $Port | Out-Null

ssh -N -o ExitOnForwardFailure=yes -L "127.0.0.1:${Port}:127.0.0.1:${Port}" "${User}@${piTarget}"
