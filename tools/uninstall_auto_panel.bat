@echo off
chcp 65001 >nul
echo === DONT LOOK ME 자동 팝업 감시기 제거 ===
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Stop-ScheduledTask -TaskName 'DLM_AutoPanel' -ErrorAction SilentlyContinue;" ^
  "Unregister-ScheduledTask -TaskName 'DLM_AutoPanel' -Confirm:$false -ErrorAction SilentlyContinue;" ^
  "$startup = [Environment]::GetFolderPath('Startup');" ^
  "$lnk = Join-Path $startup 'DLM_AutoPanel.lnk';" ^
  "if (Test-Path $lnk) { Remove-Item -Force $lnk }" ^
  "Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -like '*dlm_auto_panel.ps1*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force };" ^
  "Write-Host '제거 완료 (DLM_AutoPanel)' -ForegroundColor Yellow"
pause
