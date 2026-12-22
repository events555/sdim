"""Text of a memory circuit with its repeated rounds kept in a REPEAT block."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "compare"))

from circuits import Spec, build, to_stim_text  # noqa: E402


def loop_text(spec: Spec) -> str:
    """
    The stim text of `spec` with its rounds in one `REPEAT` block, or the flat text when it has
    fewer than four rounds. The block's body is one round: a memory circuit's rounds after the
    first are the same lines, since detectors count records backwards.
    """
    lines = to_stim_text(build(spec)).splitlines()
    if spec.num_rounds < 4:
        return "\n".join(lines) + "\n"
    # One more round adds exactly one body.
    period = (len(to_stim_text(build(spec.replace(rounds=4))).splitlines())
              - len(to_stim_text(build(spec.replace(rounds=3))).splitlines()))
    for start in range(len(lines) - 2 * period + 1):
        if lines[start:start + period] != lines[start + period:start + 2 * period]:
            continue
        count = 2
        body = lines[start:start + period]
        while lines[start + count * period:start + (count + 1) * period] == body:
            count += 1
        head, tail = lines[:start], lines[start + count * period:]
        return "\n".join(head + [f"REPEAT {count} {{"] + ["    " + ln for ln in body] + ["}"] + tail) + "\n"
    raise ValueError(f"no repeated round found in {spec.key()}")
