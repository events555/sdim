#!/bin/bash
# Run "name<TAB>command" lines from stdin, N at a time; each job's output goes to <logdir>/<name>.log
# and one line "name rc=<rc> <secs>s <last pytest/fingerprint summary line>" to <logdir>/summary.txt.
#   jobs.sh <logdir> <N> < jobs.tsv
set -uo pipefail
LOGDIR=$1; N=$2
mkdir -p "$LOGDIR"
export LOGDIR
one() {
  local name=${1%%$'\t'*} cmd=${1#*$'\t'} s rc last
  s=$(date +%s)
  bash -c "$cmd" > "$LOGDIR/$name.log" 2>&1
  rc=$?
  last=$(grep -E "^(=+ )?[0-9]+ (passed|failed|error|skipped|deselected)|no tests ran|^check against|^modes: |^TIME " "$LOGDIR/$name.log" | tail -1)
  echo "$name rc=$rc $(( $(date +%s) - s ))s $last" >> "$LOGDIR/summary.txt"
}
export -f one
tr '\n' '\0' | xargs -0 -P "$N" -I{} bash -c 'one "$1"' _ {}
