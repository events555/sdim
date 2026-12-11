#!/usr/bin/env bash
# Rewrite origin/main..origin/test so every commit reads Sohan100 only (user, 2026-12-11).
# Sets committer GitHub to Sohan100 and cleans every message with scrub-msg.py (Copilot
# trailers, claim notes and clauses, conflict lists). Trees are unchanged; the script checks it.
# Run only when no session is pushing to test. Writes local branch test-clean; pushing is a
# separate, explicit step.
set -euo pipefail
git fetch -q origin main test
git branch -f test-clean origin/test
export FILTER_BRANCH_SQUELCH_WARNING=1
export SCRUB_MSG="$(cd "$(dirname "$0")" && pwd)/scrub-msg.py"
git filter-branch -f \
  --env-filter 'if [ "$GIT_COMMITTER_NAME" = "GitHub" ]; then
      export GIT_COMMITTER_NAME="Sohan100"
      export GIT_COMMITTER_EMAIL="57604769+Sohan100@users.noreply.github.com"; fi' \
  --msg-filter 'python3 "$SCRUB_MSG"' origin/main..test-clean
test "$(git rev-parse test-clean^{tree})" = "$(git rev-parse origin/test^{tree})"
test "$(git log --format=%B origin/main..test-clean | grep -ci copilot)" = 0
test "$(git log --format='%an%cn' origin/main..test-clean | sort -u)" = "Sohan100Sohan100"
echo "test-clean ready: $(git rev-list --count origin/main..test-clean) commits, same tree as origin/test"
