# Wesley wrote this
# Supervises one training run: borrow the GPU, run train.sh in WSL, renew the lease hourly, return the GPU at the end.
# Runs as the on-demand scheduled task "mine-d12-train", so it survives the ssh session and the Mac sleeping.
param([string]$Mode = 'real')
$gpu = 'C:\Users\wesle\gpu'; $who = 'wesley-mine-d12'
$log = "C:\Users\wesle\mine-d12\supervisor.log"
function Log($m) { "$(Get-Date -Format s) $m" | Add-Content $log }
function Gpu($script, $a) { $o = & powershell -NoProfile -ExecutionPolicy Bypass -File "$gpu\$script" @a 2>&1 | Out-String; $c = $LASTEXITCODE; Log "$script exit $c"; if ($c) { Log $o }; return $c }
$minutes = if ($Mode -eq 'test') { 20 } else { 1440 }
$c = Gpu 'gpu-borrow.ps1' @('-Minutes', $minutes, '-Who', $who, '-Why', "nanochat d12 pretraining ($Mode)")
if ($c) { Log 'could not borrow the GPU; not training'; exit 2 }
try {
  $p = Start-Process wsl.exe -ArgumentList "bash -c `"bash ~/mine-d12/train.sh $Mode >> ~/mine-d12/train-$Mode.log 2>&1`"" -PassThru -WindowStyle Hidden
  $null = $p.Handle   # without this, ExitCode is empty after the process ends
  Log "training started ($Mode)"
  $every = if ($Mode -eq 'test') { 20 } else { 3600 }
  $add = if ($Mode -eq 'test') { 1 } else { 60 }
  while (-not $p.WaitForExit($every * 1000)) {
    # adds back only the time already used: a lease may not end more than 24 h from now
    $null = Gpu 'gpu-borrow.ps1' @('-Extend', '-Minutes', $add, '-Who', $who)
  }
  Log "training ended, exit $($p.ExitCode)"
} finally { $null = Gpu 'gpu-return.ps1' @('-NoWait') }
