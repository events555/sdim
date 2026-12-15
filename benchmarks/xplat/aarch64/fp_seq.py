#!/usr/bin/env python3
"""Compare the floating-point instructions of two aarch64 `objdump -d --no-show-raw-insn` listings.

    fp_seq.py <a dis.txt> <b dis.txt>

Takes every FP arithmetic, conversion and compare instruction (fmadd, fmsub, fnmadd, fnmsub, fmla, fmls, fmul,
fadd, fsub, fdiv, fsqrt, fcvt*, scvtf, ucvtf, frint*, fneg, fabs, fmax*, fmin*, fcmp*, fccmp*, fcsel) with its
registers and prints the counts, whether the opcode and the (opcode + registers) multisets are equal, and the blocks
that differ in address order (code that only moved shows up as matching delete/insert pairs).
"""
import collections
import difflib
import re
import sys

FP = re.compile(r"^(fmadd|fmsub|fnmadd|fnmsub|fmla|fmls|fmul|fadd|fsub|fdiv|fsqrt|fcvt\w*|scvtf|ucvtf|frint\w*"
                r"|fneg|fabs|fmax\w*|fmin\w*|fcmp\w*|fccmp\w*|fcsel)\s")


def fp_instructions(path):
    out = []
    with open(path) as f:
        for line in f:
            m = re.match(r"^\s+[0-9a-f]+:\s+(.*)$", line.rstrip("\n"))
            if m and FP.match(m.group(1).strip()):
                out.append(re.sub(r"\s+", " ", m.group(1).strip()))
    return out


def main(pa, pb):
    a, b = fp_instructions(pa), fp_instructions(pb)
    ops_equal = collections.Counter(x.split()[0] for x in a) == collections.Counter(x.split()[0] for x in b)
    print(f"FP instructions: a {len(a)} b {len(b)}; opcode multiset equal: {ops_equal}")
    ca, cb = collections.Counter(a), collections.Counter(b)
    print(f"FP instruction multiset with registers equal: {ca == cb} "
          f"(only in a {sum((ca - cb).values())}, only in b {sum((cb - ca).values())})")
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    blocks = [o for o in sm.get_opcodes() if o[0] != "equal"]
    print(f"FP sequence (opcode + registers, address order): differing blocks {len(blocks)}, "
          f"instructions a {sum(i2 - i1 for _, i1, i2, _, _ in blocks)} b {sum(j2 - j1 for _, _, _, j1, j2 in blocks)}")
    for tag, i1, i2, j1, j2 in blocks[:6]:
        print(" ", tag, a[i1:i2][:4], b[j1:j2][:4])


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    main(*sys.argv[1:3])
