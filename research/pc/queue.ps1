# Wesley wrote this
# Supervises research/pc/queue.sh: first keeps the encoder run's lease alive until that run ends (its own lease
# would otherwise run out at 23:35 and the model server would take the card back mid-run), then hands the GPU to
# the queue: return, borrow as 'wesleygpt-queue', run queue.sh in WSL, renew every 30 min, return at the end.
# Same pattern as research/vision/pc/run.ps1. Runs as the scheduled task "wesleygpt-queue", so it survives ssh.
$gpu = 'C:\Users\wesle\gpu'; $who = 'wesleygpt-queue'
$log = "C:\Users\wesle\queue-supervisor.log"
function Log($m) { "$(Get-Date -Format s) $m" | Add-Content $log }
function Gpu($script, $a) { $o = & powershell -NoProfile -ExecutionPolicy Bypass -File "$gpu\$script" @a 2>&1 | Out-String; $c = $LASTEXITCODE; Log "$script $($a -join ' ') exit $c"; if ($c) { Log $o }; return $c }
function Wsl($cmd) { (& wsl.exe -e bash -c $cmd 2>$null | Out-String).Trim() }

Log 'waiting for the encoder run (siglip_train --tag siglip-s16) to end'
while ((Wsl 'pgrep -f "siglip_trai[n] --tag siglip-s16" | head -n 1') -ne '') {
  $null = Gpu 'gpu-borrow.ps1' @('-Extend', '-Minutes', 90, '-Who', 'siglip-s16')
  Start-Sleep 1800
}
Log 'encoder run ended; handing the GPU to the queue'
$null = Gpu 'gpu-return.ps1' @('-NoWait')
$c = Gpu 'gpu-borrow.ps1' @('-Minutes', 120, '-Who', $who, '-Why', 'WesleyGPT research queue (Wesley approved the chain 2026-12-28)')
if ($c) { Log 'could not borrow the GPU; queue not started'; exit 2 }
try {
  $p = Start-Process wsl.exe -ArgumentList 'bash -c "bash ~/research/research/pc/queue.sh >> ~/queue/queue.log 2>&1"' -PassThru -WindowStyle Hidden
  $null = $p.Handle   # without this, ExitCode is empty after the process ends
  Log 'queue started'
  while (-not $p.WaitForExit(1800 * 1000)) { $null = Gpu 'gpu-borrow.ps1' @('-Extend', '-Minutes', 120, '-Who', $who) }
  Log "queue ended, exit $($p.ExitCode)"
} finally { $null = Gpu 'gpu-return.ps1' @('-NoWait') }
