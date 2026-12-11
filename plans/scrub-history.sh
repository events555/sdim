#!/usr/bin/env bash
# Rewrite origin/main..origin/test so every commit reads Sohan100 only (user, 2026-12-11).
# Removes Co-authored-by lines naming Copilot, sets committer GitHub to Sohan100, and rewords
# the one merge message that names the review branch. Trees are unchanged; the script checks it.
# Run only when no session is pushing to test. Writes local branch test-clean; pushing is a
# separate, explicit step.
set -euo pipefail
git fetch -q origin main test
git branch -f test-clean origin/test
export FILTER_BRANCH_SQUELCH_WARNING=1
git filter-branch -f \
  --env-filter 'if [ "$GIT_COMMITTER_NAME" = "GitHub" ]; then
      export GIT_COMMITTER_NAME="Sohan100"
      export GIT_COMMITTER_EMAIL="57604769+Sohan100@users.noreply.github.com"; fi' \
  --msg-filter 'python3 -c "
import sys, re
m = sys.stdin.read()
m = re.sub(r\"(?im)^co-authored-by:.*\n?\", \"\", m)
m = m.replace(\"post-copilot\", \"post-merge-review\")
m = re.sub(r\"(?m)^# Conflicts:\\n(^#\\t.*\\n?)*\", \"\", m)
sys.stdout.write(m.rstrip() + \"\n\")
"' origin/main..test-clean
test "$(git rev-parse test-clean^{tree})" = "$(git rev-parse origin/test^{tree})"
test "$(git log --format=%B origin/main..test-clean | grep -ci copilot)" = 0
test "$(git log --format='%an%cn' origin/main..test-clean | sort -u)" = "Sohan100Sohan100"
echo "test-clean ready: $(git rev-list --count origin/main..test-clean) commits, same tree as origin/test"
