# Wesley wrote this
# Start the vision pipeline:  start.ps1          Rehearse it in a few minutes:  start.ps1 -Mode test
# S4U so it runs from the login screen: after a reboot nobody is signed in, and WSL works this way (checked 2026-12-23)
param([string]$Mode = 'real')
$t = 'mine-vision-train'
if ((Get-ScheduledTask $t -ErrorAction SilentlyContinue).State -eq 'Running') { Write-Host 'Already running.'; exit 1 }
$a = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File C:\Users\wesle\mine-vision\run.ps1 -Mode $Mode"
$p = New-ScheduledTaskPrincipal -UserId 'wesle' -LogonType S4U -RunLevel Highest
$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Seconds 0)
Register-ScheduledTask -TaskName $t -Action $a -Principal $p -Settings $s -Force | Out-Null
Start-ScheduledTask $t
Write-Host "Started ($Mode). Log: ~/mine-vision-$Mode.log in WSL."
