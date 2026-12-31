# DONT LOOK ME 정비모드 자동 팝업 감시기 (Windows 백그라운드 상주)
#
# 동작:
# - 유선 이더넷 링크가 올라오면 라즈베리파이(dontlookme)를 자동 탐색한다.
# - Pi가 정비모드 웹 제어패널(포트 8080)을 열면 숨김 SSH 터널(필요 시)을 자동 연결하고
#   노트북 기본 브라우저에 http://127.0.0.1:8080 (또는 직접 URL)을 1회 자동으로 띄운다.
# - 랜선을 뽑으면 백그라운드 터널을 정리하고 다음 연결을 조용히 대기한다.
param(
    [int]$Port = 8080,
    [string]$User = "dontlookme",
    [int]$PollSeconds = 2
)

$ErrorActionPreference = "SilentlyContinue"

# 중복 실행 방지 (단일 인스턴스 뮤텍스)
$createdNew = $false
$mutex = New-Object System.Threading.Mutex($true, "Global\DLM_AutoPanelWatcher_v1", [ref]$createdNew)
if (-not $createdNew) {
    exit 0
}

$logPath = Join-Path $env:TEMP "dlm_auto_panel.log"
function Write-Log([string]$Msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $logPath -Value "[$ts] $Msg"
}

function Test-TcpPort([string]$HostAddr, [int]$TargetPort, [int]$TimeoutMs = 300) {
    $client = $null
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $ar = $client.BeginConnect($HostAddr, $TargetPort, $null, $null)
        if ($ar.AsyncWaitHandle.WaitOne($TimeoutMs, $false) -and $client.Connected) {
            $client.EndConnect($ar)
            return $true
        }
    } catch {} finally {
        if ($client) { $client.Close() }
    }
    return $false
}

function Test-PanelHttp([string]$HostAddr, [int]$TargetPort) {
    if (-not (Test-TcpPort $HostAddr $TargetPort 300)) {
        return $false
    }
    try {
        $wc = New-Object System.Net.WebClient
        $wc.Encoding = [System.Text.Encoding]::UTF8
        $body = $wc.DownloadString("http://${HostAddr}:${TargetPort}/api/state")
        return ($body -like '*"config"*')
    } catch {}
    return $false
}

function Get-WiredAdapters {
    return Get-NetAdapter | Where-Object {
        $_.Status -eq "Up" -and
        $_.InterfaceDescription -notlike "*VirtualBox*" -and
        $_.InterfaceDescription -notlike "*VMware*" -and
        $_.InterfaceDescription -notlike "*Wi-Fi*" -and
        $_.InterfaceDescription -notlike "*Wireless*" -and
        $_.InterfaceDescription -notlike "*Bluetooth*" -and
        $_.InterfaceDescription -notlike "*Hyper-V*"
    }
}

function Find-PiIPv6Target($Adapters) {
    foreach ($ad in $Adapters) {
        $idx = $ad.ifIndex
        ping -6 -n 1 -w 400 "ff02::1%$idx" | Out-Null
        $neighbors = Get-NetNeighbor -InterfaceIndex $idx -AddressFamily IPv6 | Where-Object {
            $_.IPAddress -like "fe80::*" -and $_.State -in @("Reachable", "Stale", "Delay", "Probe")
        }
        foreach ($nb in $neighbors) {
            return "$($nb.IPAddress)%$idx"
        }
    }
    return $null
}

$tunnelProc = $null
$openedForSession = $false
$lastCableUp = $false

function Stop-Tunnel {
    if ($script:tunnelProc -ne $null) {
        try {
            if (-not $script:tunnelProc.HasExited) {
                $script:tunnelProc.Kill()
            }
        } catch {}
        $script:tunnelProc = $null
    }
}

Write-Log "DLM Auto Panel Watcher 시작 (port=$Port)"

try {
    while ($true) {
        $wired = @(Get-WiredAdapters)
        $cableUp = ($wired.Count -gt 0)

        if (-not $cableUp) {
            if ($lastCableUp -or $openedForSession -or $tunnelProc -ne $null) {
                Write-Log "유선 랜 연결 해제 감지 -> 터널 정리 및 대기"
                Stop-Tunnel
                $openedForSession = $false
            }
            $lastCableUp = $false
            Start-Sleep -Seconds $PollSeconds
            continue
        }

        $lastCableUp = $true

        # 이미 이번 랜선 연결 세션에서 브라우저를 열었으면 터널 생존 여부만 감시
        if ($openedForSession) {
            if ($tunnelProc -ne $null -and $tunnelProc.HasExited) {
                Write-Log "SSH 터널 종료 감지 -> 세션 리셋"
                $tunnelProc = $null
                $openedForSession = $false
            }
            Start-Sleep -Seconds $PollSeconds
            continue
        }

        # 1) 고정 IP(192.168.50.1) 또는 이미 열린 로컬 터널(127.0.0.1) 빠른 확인 (300ms)
        $directHost = $null
        foreach ($h in @("192.168.50.1", "127.0.0.1")) {
            if (Test-PanelHttp $h $Port) {
                $directHost = $h
                break
            }
        }
        if ($directHost) {
            $url = "http://${directHost}:${Port}"
            Write-Log "웹 제어패널 직접 감지 -> 브라우저 자동 열기: $url"
            Start-Process $url
            $openedForSession = $true
            Start-Sleep -Seconds $PollSeconds
            continue
        }

        # 2) 유선 어댑터의 IPv6 링크-로컬로 Pi 자동 탐색 -> 숨김 SSH 터널 연결
        $piTarget = Find-PiIPv6Target $wired
        if ($piTarget) {
            Stop-Tunnel
            Write-Log "Pi 감지($piTarget) -> 숨김 SSH 터널 연결 시도"
            $sshArgs = @(
                "-N",
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=4",
                "-o", "ServerAliveInterval=5",
                "-o", "ServerAliveCountMax=2",
                "-o", "ExitOnForwardFailure=yes",
                "-L", "127.0.0.1:${Port}:127.0.0.1:${Port}",
                "${User}@${piTarget}"
            )
            $tunnelProc = Start-Process -FilePath "ssh.exe" -ArgumentList $sshArgs -WindowStyle Hidden -PassThru

            # Pi 정비모드 전환(약 2~4초)을 기다리며 /api/state 확인
            $ready = $false
            for ($i = 0; $i -lt 12; $i++) {
                Start-Sleep -Milliseconds 500
                if ($tunnelProc.HasExited) { break }
                if (Test-PanelHttp "127.0.0.1" $Port) {
                    $ready = $true
                    break
                }
            }

            if ($ready) {
                Write-Log "정비모드 웹 제어패널 준비 완료 -> 브라우저 자동 열기: http://127.0.0.1:$Port"
                Start-Process "http://127.0.0.1:$Port"
                $openedForSession = $true
            } else {
                Write-Log "웹 제어패널 응답 없음 -> 터널 정리"
                Stop-Tunnel
            }
        }

        Start-Sleep -Seconds $PollSeconds
    }
} finally {
    Stop-Tunnel
    $mutex.ReleaseMutex() | Out-Null
    $mutex.Dispose()
}
