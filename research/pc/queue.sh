#!/bin/bash
# Wesley wrote this
# Runs research jobs one after another on the PC, unattended. Jobs are lines in research/pc/jobs.txt
# ("name<TAB>command", run from ~/research). The list is re-read after every job, so a job appended while the
# queue runs still gets its turn. A job that finished (~/queue/done/<name>) is skipped; one that fails is
# retried once (each job script skips its own finished steps), then marked failed and the queue moves on: a
# later job that needs it fails fast on its missing input. Every job's output is in ~/queue/logs/<name>.log;
# its RESULT lines, and each job's start, end and outcome, go to ~/queue/RESULTS.md for Wesley to review.
# Stops before a job when C: is under the 30 GB cushion. The GPU lease is held from Windows (queue.ps1).
main() {
  set -uo pipefail
  export PATH=$HOME/.local/bin:$PATH
  Q=$HOME/queue
  mkdir -p "$Q/logs" "$Q/done" "$Q/failed"
  note() { echo "$*" | tee -a "$Q/RESULTS.md"; }
  while true; do
    local next=""
    while IFS=$'\t' read -r name command; do
      [[ -z "$name" || "$name" == \#* ]] && continue
      [[ -f "$Q/done/$name" || -f "$Q/failed/$name" ]] && continue
      next=$name; break
    done < ~/research/research/pc/jobs.txt
    [ -z "$next" ] && { note "- $(date '+%F %T') queue empty, stopping"; return 0; }
    local free
    free=$(timeout 60 powershell.exe -NoProfile -Command "[int]((Get-PSDrive C).Free/1GB)" 2>/dev/null | tr -d '\r')
    if [[ "$free" =~ ^[0-9]+$ ]] && (( free < 35 )); then note "- $(date '+%F %T') STOPPED before $next: C: has $free GB free (cushion 30)"; return 1; fi
    command=$(awk -F'\t' -v n="$next" '$1 == n { print $2 }' ~/research/research/pc/jobs.txt)
    note ""; note "## $next"; note "- $(date '+%F %T') start: \`$command\`"
    local ok=0
    for try in 1 2; do
      (cd ~/research && bash -c "$command") >> "$Q/logs/$next.log" 2>&1 && { ok=1; break; }
      note "- $(date '+%F %T') try $try failed (exit $?), see logs/$next.log"
    done
    grep -h "^RESULT" "$Q/logs/$next.log" | sed 's/^RESULT /- /' >> "$Q/RESULTS.md"
    if (( ok )); then touch "$Q/done/$next"; note "- $(date '+%F %T') done"; else touch "$Q/failed/$next"; note "- $(date '+%F %T') FAILED twice; moving on"; fi
  done
}
main "$@"; exit $?
