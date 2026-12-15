"""fuzz-dem-2: classify every finding of a fuzz_dem campaign (OLD bc3bd5d vs b17 81ec04d) into
(a) known and documented, (b) commit 03327bb, (c) harness / cascade, or UNEXPLAINED.

python classify_b17.py OUT/findings.jsonl [--show N] [--sigs]   (exit 1 if a finding is UNEXPLAINED)

Rules are per finding (seed, block, signature); a seed-level rule needs evidence in the same seed:
  F1      NEW raises "a generator refers to target -..." (union_find compile refuses negative targets, 41e03bb)
  F1-cascade  a decoder / fallback block after the first F1 refusal of the seed: NEW has no `dec` (NameError) or still
          holds a decoder compiled by an earlier block (e.g. genie, 29295), OLD the union_find decoder it accepted
  0efe7be '<' vs '<=' TypeError text for a str / None probability (exact-merge stream; known since b12m)
  03327bb legacy/scalar blocks; seeds whose text has a non-ASCII digit (b12m: 21856, 92426, 94746, 48546, 68886, 74116)
          refused by b17's readers, and every later block of that seed (the case continues with another model)
  class-split, N2, apply_fired: the seed lists of the b12m report (fuzz-dem.md, signature table)
  LLVM    a numba-path env aborts with 'LLVM ERROR: Unable to allocate section memory' (recheck each new seed with recheck_b17.sh)
  RECHECKED  seeds whose campaign record is a process exit, classified by a fresh recheck_b17.sh run (value = class)
"""
import collections
import json
import sys

ASCII_SEEDS = {21856, 92426, 94746, 48546, 68886, 74116}
CLASS_SPLIT = {22429, 46749, 54172, 62997, 63299, 71082, 78193, 90001, 96102, 97013, 107397, 108893, 120919,
               124522, 128539}
N2 = {11976, 25566, 32966, 49876, 58476, 68476, 80016, 81335, 92155, 98866, 113315, 31104, 84634, 101235, 116504,
      112960}
APPLY_FIRED = {4571, 84925, 105942, 11917, 38752, 53594, 102064}
# Seeds whose campaign record is a memory-cap item, rechecked fresh with recheck_b17.sh (one process at a time).
# The value is the class.
RECHECKED = {
    29630: "(c) memory cap of the campaign, fresh recheck: OLD std::bad_alloc abort in the campaign; fresh at 4 GB 0 differences in 4 envs (also b12m HARNESS)",
    38514: "(a) F1 fix (41e03bb), OLD process ends: OLD compiles union_find for a target -1 (block 6) and its decode (block 9, "
           "union_find._decode_sparse) reads an invalid index, signal 11, also fresh; b17 refuses at block 6, 3 b17 envs 0 differences",
}
CLASS_SPLIT_KEYS = ("dem/from_circuit", "dem/str", "dem/mechs", "dem/file", "fallback", "dem/to_lines_alias")


def main():
    path = sys.argv[1]
    show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 5
    recs = [json.loads(line) for line in open(path) if line.strip()]
    f1_first = {}
    for r in recs:
        if "a generator refers to target -" in r["detail"]:
            f1_first[r["seed"]] = min(f1_first.get(r["seed"], 10 ** 9), r.get("idx", -1))
    ascii_seeds = {r["seed"] for r in recs if r["seed"] in ASCII_SEEDS and r["key"] == "dem/build"}
    counts = collections.Counter()
    seeds = collections.defaultdict(set)
    sigs = collections.defaultdict(collections.Counter)
    unexplained = []
    for r in recs:
        s, key, sig, d = r["seed"], r["key"], r["sig"], r["detail"]
        if s in RECHECKED:
            c = RECHECKED[s]
        elif sig.startswith("case|crash|exit -6") and "LLVM ERROR: Unable to allocate section memory" in d:
            c = "(c) numba JIT abort after an intended MemoryError (fresh recheck: 26452)"
        elif key.startswith("legacy/"):
            c = "(b) 03327bb legacy targets"
        elif s in ascii_seeds:
            c = "(b) 03327bb ASCII digits (+ later blocks of the seed)"
        elif "a generator refers to target -" in d:
            c = "(a) F1 fix (41e03bb)"
        elif s in f1_first and r.get("idx", -1) > f1_first[s] and (key.startswith("dec/") or key == "fallback"):
            c = "(c) cascade of the F1 refusal"
        elif sig.endswith("|exc-msg|TypeError|TypeError") and "'<' not supported" in d and "'<=' not supported" in d:
            c = "(a) '<' vs '<=' text (0efe7be)"
        elif s in CLASS_SPLIT and key in CLASS_SPLIT_KEYS:
            c = "(a) class split (b12m list)"
        elif s in N2 and key == "dem/to_lines":
            c = "(a) N2 (b12m list)"
        elif s in APPLY_FIRED and key == "s/apply_fired":
            c = "(a) apply_fired stream (b12m list)"
        else:
            c = "UNEXPLAINED"
            unexplained.append(r)
        counts[c] += 1
        seeds[c].add(s)
        sigs[c][sig] += 1
    print(f"{len(recs)} finding records, {len({r['sig'] for r in recs})} signatures, {len({r['seed'] for r in recs})} seeds")
    for c in sorted(counts):
        ss = sorted(seeds[c])
        print(f"  {c}: {counts[c]} records, {len(ss)} seeds {ss[:12]}{' ...' if len(ss) > 12 else ''}")
    if "--sigs" in sys.argv:
        for c in sorted(sigs):
            print(c)
            for sig, n in sorted(sigs[c].items()):
                print(f"    {n:5d}  {sig}")
    by_sig = collections.defaultdict(list)
    for r in unexplained:
        by_sig[r["sig"]].append(r)
    for sig, rs in sorted(by_sig.items()):
        print(f"UNEXPLAINED {sig}: seeds {sorted({r['seed'] for r in rs})[:20]}")
        for r in rs[:show]:
            print("    ", r["pair"], r["seed"], r.get("idx"), r["detail"][:400])
    return 1 if unexplained else 0


if __name__ == "__main__":
    sys.exit(main())
