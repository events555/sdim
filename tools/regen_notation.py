#!/usr/bin/env python3
"""Run the reviewed q/d conversion and verify it against the target checkout's own HEAD.

Usage: python /path/to/tools/regen_notation.py <checkout>

Use a clean, unconverted SDIM checkout. The tools can live in another worktree. The
result is an unstaged diff for review; this command never commits or resets files.
"""

import argparse
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import check_ast_equiv, notation_rewrite
else:
    import check_ast_equiv
    import notation_rewrite


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    root = check_ast_equiv.git(str(args.checkout), "rev-parse", "--show-toplevel").strip()
    if not (Path(root) / "sdim" / "__init__.py").is_file():
        parser.error(f"not an SDIM checkout: {root}")
    status = check_ast_equiv.git(root, "status", "--porcelain")
    if status:
        parser.error(f"expected a clean checkout; refusing to mix edits in {root}:\n{status}")
    base = check_ast_equiv.git(root, "rev-parse", "HEAD").strip()
    print(f"Regenerating {root} at {base}", flush=True)
    result = notation_rewrite.main(["--root", root, "--apply"])
    if result:
        return result
    result = check_ast_equiv.main(["--root", root, "--base", base, "--verbose"])
    if result:
        return result
    subprocess.run(["git", "-C", root, "diff", "--check", base], check=True)
    if check_ast_equiv.git(root, "rev-parse", "HEAD").strip() != base:
        sys.exit("HEAD moved during regeneration; do not use the diff.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
