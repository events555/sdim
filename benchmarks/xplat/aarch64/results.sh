# Sourced by the aarch64 runners. proot exits with the status of the last process to end, not of the
# command it started: a child that outlives a failed main process makes it exit 0. So a run's status
# comes from what the command itself printed, and a nonzero status from proot is kept as it is.

# The summary line pytest prints last, e.g. "1 failed, 3 passed in 2.01s" or "== no tests ran in 0.01s ==".
_PYTEST_ITEM='[0-9]+ (subtests? )?(passed|failed|errors?|skipped|xfailed|xpassed|deselected|warnings?|rerun)'
PYTEST_SUMMARY="^(=+ )?(no tests ran|$_PYTEST_ITEM(, $_PYTEST_ITEM)*) in [0-9.]+s"

#   pytest_status <log> <status of the command> [number of pytest runs in the log, default 1] [empty-ok]
# Prints the run's status: 1 when a summary line reports failed tests or errors, 5 when one reports that
# no tests ran or only deselected tests (pytest's own codes: a -k that matches nothing exits 5), 99 when
# the log has fewer summary lines than runs (pytest did not finish), 0 otherwise. A nonzero status of the
# command is kept, except with empty-ok: a runner that gives pytest one file passes it for a file that
# holds no tests (every summary line is "no tests ran", not a deselection). compare_tests.py still
# compares each file's test counts with the x86_64 sweep, so a file that lost its tests shows there.
pytest_status() {
  local log=$1 rc=$2 runs=${3:-1} empty_ok=${4:-} lines
  lines=$(grep -E "$PYTEST_SUMMARY" "$log" 2>/dev/null)
  # pytest also prints "no tests ran" after "ERROR: file or directory not found" (exit 4): not an empty file.
  if [ "$empty_ok" = empty-ok ] && [ "$rc" -eq 0 -o "$rc" -eq 5 ] && [ -n "$lines" ] \
      && ! grep -vqE '^(=+ )?no tests ran in ' <<< "$lines" && ! grep -q '^ERROR: ' "$log"; then echo 0; return; fi
  if [ "$rc" -ne 0 ]; then echo "$rc"; return; fi
  if [ "$(printf '%s' "$lines" | grep -c .)" -lt "$runs" ]; then echo 99
  elif grep -qE '[0-9]+ (subtests? )?(failed|errors?)( |,)' <<< "$lines"; then echo 1
  elif grep -q 'no tests ran' <<< "$lines" \
      || grep -vqE '[0-9]+ (subtests? )?(passed|skipped|xfailed|xpassed)( |,)' <<< "$lines"; then echo 5
  else echo 0
  fi
}

#   fingerprint_status <log> <status of the command>
# For benchmarks/fingerprints.py --check: the command's status when it is nonzero, else 99 without the
# "check against" line, 1 when that line counts changed, missing or new keys (unless --no-fail was given),
# 0 otherwise.
fingerprint_status() {
  local log=$1 rc=$2 line
  if [ "$rc" -ne 0 ]; then echo "$rc"; return; fi
  line=$(grep '^check against' "$log" 2>/dev/null | tail -n 1)
  if [ -z "$line" ]; then echo 99
  elif grep -q '^--no-fail:' "$log"; then echo 0
  elif grep -qE ': [0-9]+ equal, 0 changed, 0 missing, 0 new$' <<< "$line"; then echo 0
  else echo 1
  fi
}
