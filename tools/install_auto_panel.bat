@echo off
chcp 65001 >nul
echo === DONT LOOK ME 랜선 연결 시 제어패널 자동 팝업 설치 ===
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$vbs = '%~dp0dlm_auto_panel.vbs';" ^
  "$act = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument ('\"' + $vbs + '\"') -WorkingDirectory '%~dp0';" ^
  "$me = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name;" ^
  "$trg = New-ScheduledTaskTrigger -AtLogOn -User $me;" ^
  "$set = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew;" ^
  "Register-ScheduledTask -TaskName 'DLM_AutoPanel' -Action $act -Trigger $trg -Settings $set -Force | Out-Null;" ^
  "Start-ScheduledTask -TaskName 'DLM_AutoPanel';" ^
  "Write-Host '작업 스케줄러 등록 및 백그라운드 실행 완료 (DLM_AutoPanel)' -ForegroundColor Green"
echo 이제 랜선을 꽂아 정비모드로 들어가면 노트북 브라우저가 자동으로 열립니다!
echo (제거하려면 tools\uninstall_auto_panel.bat 실행)
pause
