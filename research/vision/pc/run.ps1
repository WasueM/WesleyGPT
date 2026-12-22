# Wesley wrote this
# Supervises the vision pipeline: borrow the GPU, run pipeline.sh in WSL, renew the lease hourly, return the GPU at the end.
# Same pattern as wesley/pc/mine-d12/run.ps1. Runs as the scheduled task "mine-vision-train", so it survives ssh.
param([string]$Mode = 'real')
$gpu = 'C:\Users\wesle\gpu'; $who = 'wesley-mine-vision'
$log = "C:\Users\wesle\mine-vision\supervisor.log"
function Log($m) { "$(Get-Date -Format s) $m" | Add-Content $log }
function Gpu($script, $a) { $o = & powershell -NoProfile -ExecutionPolicy Bypass -File "$gpu\$script" @a 2>&1 | Out-String; $c = $LASTEXITCODE; Log "$script exit $c"; if ($c) { Log $o }; return $c }
$minutes = if ($Mode -eq 'test') { 60 } else { 600 }
$c = Gpu 'gpu-borrow.ps1' @('-Minutes', $minutes, '-Who', $who, '-Why', "nanochat d12 vision arm 1 ($Mode)")
if ($c) { Log 'could not borrow the GPU; not training'; exit 2 }
try {
  $p = Start-Process wsl.exe -ArgumentList "bash -c `"bash /mnt/c/Users/wesle/mine-vision/pipeline.sh $Mode >> ~/mine-vision-$Mode.log 2>&1`"" -PassThru -WindowStyle Hidden
  $null = $p.Handle   # without this, ExitCode is empty after the process ends
  Log "pipeline started ($Mode)"
  while (-not $p.WaitForExit(3600 * 1000)) { $null = Gpu 'gpu-borrow.ps1' @('-Extend', '-Minutes', 60, '-Who', $who) }
  Log "pipeline ended, exit $($p.ExitCode)"
} finally { $null = Gpu 'gpu-return.ps1' @('-NoWait') }
