# Wesley wrote this
# Start the research queue supervisor (queue.ps1) as a scheduled task. S4U so it runs with nobody signed in.
$t = 'wesleygpt-queue'
if ((Get-ScheduledTask $t -ErrorAction SilentlyContinue).State -eq 'Running') { Write-Host 'Already running.'; exit 1 }
$a = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File C:\Users\wesle\queue\queue.ps1"
$p = New-ScheduledTaskPrincipal -UserId 'wesle' -LogonType S4U -RunLevel Highest
$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Seconds 0)
Register-ScheduledTask -TaskName $t -Action $a -Principal $p -Settings $s -Force | Out-Null
Start-ScheduledTask $t
Write-Host "Started. Supervisor log: C:\Users\wesle\queue-supervisor.log; results: ~/queue/RESULTS.md in WSL."
