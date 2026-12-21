# Wesley wrote this
# Press train:  start.ps1          Rehearse the plumbing:  start.ps1 -Mode test
param([string]$Mode = 'real')
$t = 'mine-d12-train'
if ((Get-ScheduledTask $t -ErrorAction SilentlyContinue).State -eq 'Running') { Write-Host 'Already training.'; exit 1 }
$a = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File C:\Users\wesle\mine-d12\run.ps1 -Mode $Mode"
$p = New-ScheduledTaskPrincipal -UserId 'wesle' -LogonType Interactive -RunLevel Highest
$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Seconds 0)
Register-ScheduledTask -TaskName $t -Action $a -Principal $p -Settings $s -Force | Out-Null
Start-ScheduledTask $t
Write-Host "Started ($Mode). The first training step takes a few minutes to appear."
