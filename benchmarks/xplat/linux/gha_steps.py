#!/usr/bin/env python3
"""Write the `run:` steps of one job of a GitHub workflow as shell scripts, unchanged, so that they
can be run outside GitHub exactly as written (see run_job.sh).

    gha_steps.py <workflow.yml> <job> <outdir> [matrix.os]

<outdir>/steps.tsv lists, per step: the step number, the shell GitHub would use, and the step name.
<outdir>/step-NN.sh holds the step's `run:` text; `${{ matrix.os }}` is replaced by the given os
(default ubuntu-latest), any other `${{ ... }}` expression is an error. <outdir>/env holds the job's
`env:` (sh `export VAR=value` lines). `uses:` steps are listed with shell "uses" and not run: checkout is
the extracted snapshot, setup-python is the runner image's Python (setup_runner.sh) and
upload-artifact uploads nothing (nothing may be published from here).

Shells (docs.github.com, "Defaults for run"): no `shell:` -> `bash -e {0}`; `shell: bash` ->
`bash --noprofile --norc -eo pipefail {0}`.
"""
import os
import re
import shlex
import sys

import yaml


def main():
    wf, job, out = sys.argv[1:4]
    os_name = sys.argv[4] if len(sys.argv) > 4 else "ubuntu-latest"
    doc = yaml.safe_load(open(wf))
    j = doc["jobs"][job]
    default_shell = (j.get("defaults", {}).get("run", {}) or {}).get("shell")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "env"), "w") as f:
        for k, v in (j.get("env") or {}).items():
            f.write(f"export {k}={shlex.quote(str(v))}\n")
    rows = []
    for n, step in enumerate(j["steps"], 1):
        name = step.get("name") or step.get("uses") or step.get("run", "").splitlines()[0]
        if "uses" in step:
            rows.append((n, "uses", f"{step['uses']} {step.get('with', '')}"))
            continue
        text = step["run"].replace("${{ matrix.os }}", os_name)
        if "${{" in text:
            raise SystemExit(f"step {n}: unhandled expression in {text!r}")
        shell = step.get("shell") or default_shell
        if shell is None:
            cmd = "bash -e {0}"
        elif shell == "bash":
            cmd = "bash --noprofile --norc -eo pipefail {0}"
        else:
            raise SystemExit(f"step {n}: shell {shell} not handled")
        with open(os.path.join(out, f"step-{n:02d}.sh"), "w") as f:
            f.write(text)
        rows.append((n, cmd, re.sub(r"\s+", " ", name)))
    with open(os.path.join(out, "steps.tsv"), "w") as f:
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    for r in rows:
        print(*r, sep="\t")


if __name__ == "__main__":
    main()
