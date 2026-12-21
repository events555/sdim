"""
python -m sdim: sampling and detector error models from the command line.

    python -m sdim detect         --in C [--dimension Q] --shots N [--seed S]
                                  [--out F] [--out_format 01|b8|dets|r8|txt] [--obs_out F]
    python -m sdim analyze_errors --in C [--dimension Q] [--out F]
                                  [--clifford-cutoff T|inf] [--erasure] [--format dem|xdem|qxdem]

The verbs are those of xtim's and Stim's command lines. `--in` reads a Stim circuit (a file ending in
`.stim`, or any file with `--stim`) through `sdim.stim_io.from_stim` at the dimension `--dimension`
(a prime, 2 by default), or an sdim `.chp` circuit through `sdim.circuit_io.read_circuit` (its dimension
is in the file, and `--dimension`, if given, must match it). A circuit with non-Clifford gates goes to
`sdim.magic`, any other to `sdim.dem`.

`detect` samples the detectors to `--out` (default stdout) and, with `--obs_out`, the observables, from
one run of the exact sampler, as shifts from their noiseless values. The output formats at q = 2 are
Stim's, byte for byte:

- `01`: one line per shot of `0` and `1` characters.
- `b8`: per shot ceil(n / 8) bytes, bit k of the row at byte k >> 3, bit k & 7.
- `dets`: one line per shot, `shot` followed by the set bits as `D<k>` (detectors) or `L<k>`
  (observables, in the `--obs_out` file).
- `r8`: per shot, the number of 0s before each set bit as a byte, then the 0s after the last set bit,
  each count of 255 or more written as 255 bytes followed by the rest.

At q > 2 the shifts are residues mod q, so only `txt` (one line per shot of residues separated by spaces,
the default there) and `dets` (`D<k>=<value>` for each non-zero value) apply.

`analyze_errors` writes the detector error model of `sdim.magic.detector_error_model_text`, as xtim's
`analyze_errors` does: at q = 2 Stim's DEM text, which Stim and PyMatching read, and at q > 2 sdim's DEM
syntax, which `sdim.dem.DetectorErrorModel.read_from_file` reads. A fault with a Clifford residue becomes
pattern lines that flip at most `--clifford-cutoff` detectors (2 by default, `inf` for every pattern),
and the dropped mass is reported in a comment. `--erasure` writes each such fault as one erasure line
instead, which no decoder reads. The detector coordinates of a Stim circuit are kept. `--format xdem`
writes xtim's extended xdem file (q = 2), and `--format qxdem` the exact extended model of
`sdim.magic.to_dem` (or the `.qdem` text of `sdim.dem` for a circuit without non-Clifford gates), at
every q.

Exit codes, as xtim's: 0 success, 2 a circuit that cannot be read (the message gives the line), 3 a
circuit outside the class of `sdim.magic` (a `MagicCircuitError` other than
`NONDETERMINISTIC_DETECTOR`), 4 a circuit with no detector error model (a detector or observable that
is random without noise, or another `ValueError` of the model, such as a line budget), 1 anything
else (unreadable files, usage errors).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_USAGE = 1
_PARSE = 2
_REJECT = 3
_NO_DEM = 4


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(_USAGE, f"{self.prog}: error: {message}\n")


class _Exit(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _read(path: str, stim_text: bool, dimension):
    """
    The circuit of `path`, and the `StimInfo` of a Stim circuit (None for a .chp file).

    `dimension` is the value of --dimension, None when it was not given: 2 for a Stim circuit, and
    for a .chp file it must equal the dimension the file declares.
    """
    from .circuit_io import read_circuit
    from .gatedata import _is_prime_dimension
    from .stim_io import from_stim

    if dimension is not None and not _is_prime_dimension(dimension):
        raise _Exit(_USAGE, f"--dimension must be a prime (2, 3, 5, ...), not {dimension}")
    p = Path(path)
    if not p.is_file():
        raise _Exit(_USAGE, f"cannot open {path}")
    if stim_text or p.suffix.lower() == ".stim":
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            raise _Exit(_USAGE, f"cannot read {path}: {error}") from None
        try:
            return from_stim(text, 2 if dimension is None else dimension, return_info=True)
        except ValueError as error:
            raise _Exit(_PARSE, str(error)) from None
    try:
        circuit = read_circuit(str(p))
    except (OSError, UnicodeDecodeError) as error:
        raise _Exit(_USAGE, f"cannot read {path}: {error}") from None
    except ValueError as error:
        raise _Exit(_PARSE, str(error)) from None
    if dimension is not None and dimension != circuit.dimension:
        raise _Exit(_USAGE, f"--dimension {dimension} differs from the dimension {circuit.dimension} that {path} "
                            "declares; a .chp file sets its own dimension")
    return circuit, None


def _has_magic(circuit) -> bool:
    from .gatedata import _MAGIC_ONLY_GATE_IDS

    # SPP and record-controlled Paulis are Clifford, but only sdim.magic samples them.
    return any(instr.gate_id in _MAGIC_ONLY_GATE_IDS for instr in circuit.operations)


def _refusal(error: Exception) -> _Exit:
    from .magic import MagicCircuitError

    if isinstance(error, MagicCircuitError) and error.code != "NONDETERMINISTIC_DETECTOR":
        return _Exit(_REJECT, str(error))
    return _Exit(_NO_DEM, str(error))


def _sampler(circuit, seed):
    try:
        if _has_magic(circuit):
            from .magic import compile_sampler

            return compile_sampler(circuit, seed=seed, dtype="auto")
        from .dem import DetectorErrorModel

        return DetectorErrorModel.from_circuit(circuit).compile_sampler(seed=seed, dtype="auto")
    except ValueError as error:
        raise _refusal(error) from None


def _check_format(fmt: str, q: int) -> None:
    """Refuses an output format that cannot hold residues mod q, before anything is sampled or opened."""
    if fmt in ("01", "b8", "r8") and q != 2:
        raise _Exit(_USAGE, f"--out_format {fmt} writes bits and needs q = 2 (this circuit has q = {q}); "
                            "use txt or dets")


def _write_rows(rows: np.ndarray, out, fmt: str, label: str, q: int) -> None:
    """Writes the shot rows (shots x n residues) in one of the formats of the module docstring."""
    n = rows.shape[1]
    _check_format(fmt, q)
    if fmt == "01":
        for row in rows:
            out.write(("".join("1" if v else "0" for v in row) + "\n").encode())
    elif fmt == "b8":
        packed = np.packbits(rows.astype(bool), axis=1, bitorder="little")
        out.write(packed.tobytes())
    elif fmt == "dets":
        for row in rows:
            nz = np.flatnonzero(row)
            if q == 2:
                parts = [f"{label}{k}" for k in nz]
            else:
                parts = [f"{label}{k}={int(row[k])}" for k in nz]
            out.write((" ".join(["shot"] + parts) + "\n").encode())
    elif fmt == "r8":
        buf = bytearray()
        for row in rows:
            last = -1
            for k in list(np.flatnonzero(row)) + [n]:
                gap = int(k) - last - 1
                while gap >= 255:
                    buf.append(255)
                    gap -= 255
                buf.append(gap)
                last = int(k)
        out.write(bytes(buf))
    elif fmt == "txt":
        for row in rows:
            out.write((" ".join(str(int(v)) for v in row) + "\n").encode())
    else:
        raise _Exit(_USAGE, f"unknown --out_format {fmt}")


def _open_out(path):
    if path is None:
        return sys.stdout.buffer, False
    try:
        return open(path, "wb"), True
    except OSError as error:
        raise _Exit(_USAGE, f"cannot write {path}: {error}") from None


def _detect(args) -> None:
    circuit, _ = _read(args.in_file, args.stim, args.dimension)
    q = int(circuit.dimension)
    fmt = args.out_format or ("01" if q == 2 else "txt")
    if args.shots < 0:
        raise _Exit(_USAGE, "--shots must not be negative")
    _check_format(fmt, q)
    sampler = _sampler(circuit, args.seed)
    try:
        det, obs = sampler.sample(args.shots)
    except ValueError as error:
        raise _refusal(error) from None
    out, close = _open_out(args.out)
    try:
        _write_rows(np.asarray(det), out, fmt, "D", q)
    finally:
        if close:
            out.close()
    if args.obs_out is not None:
        out, close = _open_out(args.obs_out)
        try:
            _write_rows(np.asarray(obs), out, fmt, "L", q)
        finally:
            if close:
                out.close()


def _analyze(args) -> None:
    circuit, info = _read(args.in_file, args.stim, args.dimension)
    cutoff = None if args.clifford_cutoff == "inf" else args.clifford_cutoff
    if args.format != "dem" and (args.erasure or args.clifford_cutoff != 2):
        raise _Exit(_USAGE, f"--clifford-cutoff and --erasure are options of --format dem, not of --format "
                            f"{args.format}: " + ("the exact model cuts nothing" if args.format == "qxdem" else
                                                  "an xdem file keeps every Clifford fault as it is"))
    if args.format == "xdem" and int(circuit.dimension) != 2:
        raise _Exit(_USAGE, f"--format xdem writes xtim's files, which hold qubit circuits (q = 2); this circuit "
                            f"has q = {circuit.dimension}. Use --format dem or qxdem")
    try:
        if args.format == "qxdem":
            if _has_magic(circuit):
                from .magic import to_dem

                text = str(to_dem(circuit))
            else:
                from .dem import DetectorErrorModel

                text = str(DetectorErrorModel.from_circuit(circuit))
        else:
            from .magic import detector_error_model_text

            coords = info.detector_coords if info is not None and info.detector_coords else None
            text = detector_error_model_text(circuit, clifford_cutoff=cutoff, erasure=args.erasure,
                                             detector_coordinates=coords, format="stim" if args.format == "dem"
                                             else "xdem", stim_info=info)
    except ValueError as error:
        raise _refusal(error) from None
    out, close = _open_out(args.out)
    try:
        out.write(text.encode() if text.endswith("\n") else (text + "\n").encode())
    finally:
        if close:
            out.close()


def _seed(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, not {text!r}")
    return value


def _cutoff(text: str):
    if text == "inf":
        return "inf"
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer or inf, not {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer or inf, not {value}")
    return value


def main(argv=None) -> int:
    """Runs the command line on argv (sys.argv[1:] by default) and returns the exit code."""
    parser = _Parser(prog="python -m sdim", description="Sampling and detector error models of sdim circuits.")
    sub = parser.add_subparsers(dest="verb", required=True)

    def common(p):
        p.add_argument("--in", dest="in_file", required=True, metavar="FILE",
                       help="the circuit: Stim text (.stim, or any file with --stim) or an sdim .chp file")
        p.add_argument("--stim", action="store_true", help="read the input as Stim text whatever its name")
        p.add_argument("--dimension", type=int, default=None, metavar="Q",
                       help="the qudit dimension of a Stim circuit, a prime (default 2); a .chp file has its "
                            "own, which --dimension must match if given")
        p.add_argument("--out", default=None, metavar="FILE", help="default: stdout")

    dp = sub.add_parser("detect", help="sample detectors (and observables)")
    common(dp)
    dp.add_argument("--shots", type=int, required=True)
    dp.add_argument("--seed", type=_seed, default=None, help="a non-negative integer (default: a random seed)")
    dp.add_argument("--out_format", choices=("01", "b8", "dets", "r8", "txt"), default=None,
                    help="01 (default at q = 2), b8, dets, r8 or txt (default at q > 2)")
    dp.add_argument("--obs_out", default=None, metavar="FILE", help="also write the observables here")
    ap = sub.add_parser("analyze_errors", help="write the detector error model")
    common(ap)
    ap.add_argument("--clifford-cutoff", dest="clifford_cutoff", type=_cutoff, default=2, metavar="T|inf",
                    help="keep the patterns of a Clifford fault that flip at most T detectors (default 2)")
    ap.add_argument("--erasure", action="store_true",
                    help="write each Clifford fault as one erasure line (read by no decoder)")
    ap.add_argument("--format", choices=("dem", "xdem", "qxdem"), default="dem",
                    help="dem (default): xtim's DEM text; xdem: xtim's extended file (q = 2); "
                         "qxdem: sdim's exact extended model")
    args = parser.parse_args(argv)
    try:
        if args.verb == "detect":
            _detect(args)
        else:
            _analyze(args)
    except _Exit as error:
        print(str(error), file=sys.stderr)
        return error.code
    except BrokenPipeError:
        return 0
    except MemoryError as error:
        print(f"not enough memory for this circuit and these options{f': {error}' if str(error) else ''}",
              file=sys.stderr)
        return _USAGE
    return 0


if __name__ == "__main__":
    sys.exit(main())
