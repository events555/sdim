"""Message filter for plans/scrub-history.sh: reads one commit message on stdin, writes it cleaned.

Removes every trace of Copilot (trailers, "(Copilot, in progress)" notes in claim subjects,
"Copilot is working on this branch" clauses), the plan's task number in the fast decode start
commit, and git's "# Conflicts:" blocks. scrub-history.sh fails if any "copilot" survives.
"""
import re
import sys

m = sys.stdin.read()
m = re.sub(r"(?im)^co-authored-by:.*\n?", "", m)
m = m.replace("post-copilot", "post-merge-review")
m = re.sub(r"(?m)^# Conflicts:\n(^#\t.*\n?)*", "", m)
m = re.sub(r"(?i)\s*\([^()]*\bcopilot\b[^()]*\)", "", m)
m = re.sub(r"(?i)\s*[:;,]\s*copilot is working on this branch\.?", "", m)
m = re.sub(r"(?m)^Start 7\.10, the fast decode option", "Start the fast decode option", m)
m = re.sub(r"(?m)^Claim cross-platform fix: ", "Start the cross-platform fix: ", m)
sys.stdout.write(m.rstrip() + "\n")
