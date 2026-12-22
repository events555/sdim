"""
Compact detector error models (DEMs) for qudit circuits.

`DetectorErrorModel.from_circuit` turns a circuit with N1/N2 noise, detectors
and logical observables into a list of independent error mechanisms, one per
noise gate that a detector or observable can see, or up to 15 for a gate whose
`pauli_probs` has class keys. The model is exact, and its size does not
depend on the qudit dimension. It works the same at q = 3 and at
q = 1000003.

The older model in `sdim.dem_legacy` makes one mechanism per Pauli error value
(`q**2 - 1` for each N1 and `q**4 - 1` for each N2) and treats them as
independent. At q = 1000003 that is 10**24 mechanisms per N2 gate. It is also
only approximate. A depolarizing channel applies exactly one of its errors, so
those errors are disjoint cases, not independent events.

## Example

```python
from sdim import Circuit
from sdim.dem import DetectorErrorModel

# Two data qudits and an ancilla that measures x0 - x1.
circuit = Circuit(3, 1000003)
circuit.add_gate("RESET", [0, 1, 2])
circuit.add_gate("N1", [0, 1], noise_channel="f", prob=0.01)
circuit.add_gate("CNOT", 0, 2)
circuit.add_gate("CNOT_INV", 1, 2)
circuit.add_gate("N2", 1, 2, prob=0.001)
circuit.add_gate("M", [2, 0, 1])
circuit.add_gate("DETECTOR", expr="rec[-3]")
circuit.add_gate("DETECTOR", expr="rec[-3] - rec[-2] + rec[-1]")
circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")

dem = DetectorErrorModel.from_circuit(circuit)
print(dem)
detectors, observables = dem.sample(100_000)
```

Output:
```plaintext
DIMENSION 1000003
DETECTORS 2
OBSERVABLES 1
ERROR(0.01000000999998) D0=1 # N1[f]@3:q0
ERROR(0.01000000999998) D0=1 L0=1000002 # N1[f]@4:q1
ERROR(0.001) D1=1 L0=1 | D0=1 D1=1 # N2@7:q1,q2
```

An `ERROR(pi) g_1 | g_2 | ...` line means that with probability `pi` the
mechanism adds `a_1*g_1 + a_2*g_2 + ...` to the detectors and observables,
where each `a_j` is uniform on Z_q (zero included). `Dk=v` and `Lk=v` give
the coefficient, mod q, on detector k and observable k. The comment names the
noise gate(s) the mechanism came from. `write_to_file` and `read_from_file`
use the same format, with detector and observable labels written as JSON
string literals on `DETECTOR Dk "label"` and `LOGICAL_OBSERVABLE Lk "label"`
lines.

The N1 lines show `pi` slightly above 0.01 because one of the q equally likely
shifts is the identity, so `pi = p / (1 - 1/q)`. The X fault after the second
N1 changes detector 0 by -1 and observable 0 by +1. A mechanism with one
generator adds a uniformly random multiple of it, so `merge_lines` scales
every such generator to make its first coefficient 1. The line becomes
`D0=1 L0=-1`, which prints as `L0=1000002` since coefficients are written as
residues mod q.

`dem.sample` checks and packs the whole model on every call. To draw many
small batches (a decoder taking 256 shots at a time, say), compile a sampler
once. Its calls continue one random stream, so with a seed the batches are,
row for row, what one `dem.sample` call with that seed returns:

```python
sampler = dem.compile_sampler(seed=5)
for _ in range(100):
    detectors, observables = sampler.sample(256)  # all 100: dem.sample(25_600, seed=5)
```

A compiled sampler can also say which mechanisms fired. With
`return_fired=True`, `sample` returns a third item, a `FiredMechanisms`: for
each shot the indices into `dem.mechanisms` of the mechanisms that fired, in
increasing order, and for each of them what it drew, the coefficient a_j of
every generator for a subgroup mechanism and the row for a table mechanism.
`dem.apply_fired` computes the detector and observable values back from the
lists:

```python
detectors, observables, fired = sampler.sample(256, return_fired=True)
first = fired.mechanism_index[fired.offsets[0]:fired.offsets[1]]   # the mechanisms of shot 0
assert (dem.apply_fired(fired)[0] == detectors).all()
```

The rows and the random stream are the same with and without the lists, and
the lists take one index per fired mechanism and one number per drawn
coefficient, whatever q and the number of detectors.
`sample_with_fault_count` takes `return_fired=True` as well.

## Fault-count sampling

Let K be the number of mechanisms that fire in a shot, counted over the
mechanisms with 0 < pi < 1 and at least one generator entry. A mechanism
with pi >= 1 fires in every shot and is not counted. At low noise most shots
have a small K and tell little about the logical error rate, so
`sdim.fault_count` samples each K apart:

```python
probabilities, below, above = dem.fault_count_distribution(2, 6)   # P(K = k) for 2 <= k <= 6, P(K < 2), P(K > 6)
sampler = dem.compile_sampler(seed=5)
detectors, observables = sampler.sample_with_fault_count(3, 1000)   # exactly 3 mechanisms fire
```

`fault_count_distribution` is exact (a convolution of binomials with
non-negative terms only), and `sample_with_fault_count` draws from the exact
law of a shot given K = k. A fired subgroup mechanism still draws its
coefficients uniformly on Z_q, zero included. A fired table mechanism draws
row k of its table with probability p_k / P, P being the total of the
table, and adds that row's combination of its generators, which can be
zero. K counts a table mechanism once, whatever its number of rows.
`sdim.fault_count.stratified_logical_error_rate` decodes shots for each k
of a window and returns sum_k P(K = k) f_k, with f_k the failure rate at
K = k, together with the mass of K outside the window, which bounds what
the strata left out can add. Mechanisms of equal probability are handled
as one group, so the cost follows the number of distinct probabilities and
the fault count, not the number of mechanisms or q. These draws use their
own random stream, so they leave the values of `sample` unchanged. The
docstring of `sdim.fault_count` has the details.

## How it works

Write an n-qudit Pauli error, up to phase, as a vector
`(x_1, z_1, ..., x_n, z_n)` in G = Z_q^(2n). Call the channel "with
probability pi, apply a uniformly random element of the subgroup S" a
subgroup mechanism. Its Fourier transform is `1 - pi` on the characters of G
that are non-trivial on S, and 1 on the rest. Independent channels multiply in
the Fourier domain, so subgroup mechanisms combine by multiplying their
`1 - pi` factors. For prime q this gives three facts the module relies on.

1. Depolarizing noise of strength p on n qudits (a uniformly random
   non-identity Pauli with probability p) is a single subgroup mechanism on
   all of G, with `pi = p * q**(2n) / (q**(2n) - 1)`. The detector responses
   of its 2n unit faults, X and Z on each qudit, describe it completely. When
   it fires it adds `sum_j a_j * response_j` with each `a_j` uniform on Z_q.
   This is what `from_circuit` stores.
2. The same mechanism splits exactly into `(q**(2n) - 1) / (q - 1)`
   independent mechanisms, one per line (1-dimensional subgroup) of G, each
   with `pi_line = 1 - (1 - pi) ** (q ** (1 - 2n))`. This works because every
   non-trivial character is non-trivial on exactly `q**(2n-1)` lines. At
   q = 2 a line {I, P} that fires with probability pi applies P with
   probability pi / 2, and the formulas reduce to Gidney's decorrelated
   depolarization, `1/2 - 1/2 sqrt(1 - 4p/3)` and
   `1/2 - 1/2 (1 - 16p/15)**(1/8)` (https://algassert.com/post/2001).
   `DetectorErrorModel.to_lines` does this expansion.
3. Two mechanisms on the same subgroup merge into one with
   `1 - pi = (1 - pi_1)(1 - pi_2)`. At q = 2 this is the usual XOR rule
   `p_1 (1 - p_2) + (1 - p_1) p_2`. The XOR rule is wrong for q > 2, since a
   shift applied twice adds up to twice the shift instead of cancelling.

The unit-fault responses follow the frame update rules of
`sdim.program.simulate_frame`. Rather than pushing every unit fault forward
to the end of the circuit, which costs time quadratic in the number of rounds,
`from_circuit` makes one backward sweep, as stim does: for each qudit it keeps
the linear maps from its X and Z frame components to the detectors and
observables, and updates them with the transpose of each gate's frame rule.
Each noise gate then reads the responses of its unit faults directly.
Every response, and every generator built from one, lists its targets in
increasing order (detectors first, then observables). Detector and
observable coefficients are read from sdim's own compiled detector
expressions.

Every noise gate becomes one of three forms, all built from these
responses and all exact:

1. N1 'd', 'f' and 'p' and N2 `prob` give one subgroup mechanism (a subgroup mechanism,
   defined above). It has 2 generators for N1 'd', 1 for 'f' and 'p', and 4 for
   N2.
2. A `pauli_probs` mapping of Pauli keys, and an N2 `prob_dist`, gives one
   table mechanism that lists the Paulis of the channel (see "General Pauli
   channels").
3. A `pauli_probs` mapping of class keys gives up to 3 (N1) or 15 (N2)
   independent subgroup mechanisms, the exact split of the channel, or is
   refused when the channel has no such split (see "Channels of class
   keys").

`sample` draws all three from their exact law. `to_lines` splits the
subgroup mechanisms of forms 1 and 3 exactly, and replaces a table
mechanism by first-order lines only when it is called with
`approximate=True`.

## General Pauli channels

An N1 or N2 gate with `pauli_probs`, and an N2 gate with `prob_dist`, gives
one probability per Pauli. Such a channel is not a subgroup mechanism, and
in general it is no product of independent mechanisms either: if X is listed
and X**2 is not, the exact split gives X**2 a negative rate. `from_circuit`
stores it as a table mechanism, which is exact:

```python
circuit = Circuit(2, 3)
circuit.add_gate("RESET", [0, 1])
circuit.add_gate("N1", 0, pauli_probs={"X": 0.01, "X2": 0.002, "Z": 0.01})
circuit.add_gate("CNOT", 0, 1)
circuit.add_gate("N2", 0, 1, pauli_probs={"I,X": 0.001, "X,X2": 0.001})
circuit.add_gate("M", [1, 0])
circuit.add_gate("DETECTOR", expr="rec[-2]")
circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
print(DetectorErrorModel.from_circuit(circuit))
```

Output:
```plaintext
DIMENSION 3
DETECTORS 1
OBSERVABLES 1
TABLE T0 2 0.01:0,1 0.01:1,0 0.002:2,0
TABLE T1 4 0.001:0,0,1,0 0.001:1,0,2,0
ERROR[T0] D0=1 L0=1 | 0 # N1@2:q0
ERROR[T1] L0=1 | 0 | D0=1 | 0 # N2@4:q0,q1
```

A `TABLE Tk n` line lists the alternatives of one channel as
`probability:c_1,...,c_n` items, where the coordinates are the exponents of
X then Z on each qudit (n = 2 for N1, 4 for N2). An `ERROR[Tk]` line has
one generator per coordinate, the response of that unit fault, written `0`
when it is empty. `read_from_file` reads a blank generator, such as the
second one of `ERROR[T0] D0=1 L0=1 |`, as empty too. With the probability
of a row the mechanism adds
`c_1*g_1 + ... + c_n*g_n`, and with 1 minus the total of the table it adds
nothing. Gates whose tables have the same rows share one `PauliTable`, and a
table costs its listed rows whatever q is.

`sample` and `compile_sampler` draw a table mechanism from its exact law.
The mechanism fires with the total of its table, in the same probability
bins as every other mechanism. When it fires, the sampler draws one row
from the alias table of its `PauliTable` (`PauliTable.alias_table`, built
once per table in time linear in its rows) and adds that row's combination
of the generators. A firing costs two random draws and the entries of the
generators, whatever the number of rows and whatever q.

A table mechanism has no exact split into independent lines, so `to_lines`
and `to_generator_lines` refuse it unless they are called with
`approximate=True`. Then the rows are grouped by the line their shift
spans, rows that shift nothing are dropped, and a group of total
probability r becomes one line with pi = min(1, r q / (q - 1)), at most one
line per row whatever q is. The lines keep, to first order, the probability
that each line of detector space is hit, but within a line the values
become uniform, which matches the table to first order only at q = 2 or
when the rows are uniform on the line. The result is marked `approximate`,
which a file keeps as an `APPROXIMATE` line, and an approximate model
refuses `sample` and `compile_sampler`. `to_lines` has the details.

## Channels of class keys

A `pauli_probs` key with `*` in place of its exponents (`X*`, `Z*` and `X*Z*`
on N1, `Z*,Z*` or `X*,I` on N2) names a class: the Paulis whose non-zero
exponents are exactly the starred coordinates. Its probability p_S is spread
uniformly over the (q - 1)**|S| Paulis of the class S. This is the form of a
biased channel at large q, since a class costs one entry whatever q is. Such
a channel is the same on every Pauli of a class, so its Fourier transform at
a character depends only on the support U of the character:

```plaintext
F(U) = sum_S p_S (-1/(q - 1))**|S and U|      (p of S = {} is 1 - sum p_S)
```

A subgroup mechanism on G_T, the Paulis supported on the coordinates T,
multiplies F(U) by 1 - pi_T when T meets U. `from_circuit` therefore solves
`log F(U) = -sum over T meeting U of lambda_T` by a Moebius inversion over
the subsets (xtim's dem_solve_channel does the same at q = 2 with a
Walsh-Hadamard transform) and sets pi_T = 1 - exp(-lambda_T). Each T with
pi_T > 0 becomes an ordinary subgroup mechanism whose generators are the
responses of the coordinates in T, named by the class key of T:

```python
circuit = Circuit(2, 1000003)
circuit.add_gate("RESET", [0, 1])
circuit.add_gate("H", 0)
circuit.add_gate("CNOT", 0, 1)  # a Bell pair on qudits 0 and 1
circuit.add_gate("N1", 0, pauli_probs={"Z*": 0.01, "X*": 0.001, "X*Z*": 0.0001})
circuit.add_gate("CNOT_INV", 0, 1)
circuit.add_gate("H_INV", 0)
circuit.add_gate("M", [0, 1])
circuit.add_gate("DETECTOR", expr="rec[-2]")  # sees the Z part of a fault on qudit 0
circuit.add_gate("DETECTOR", expr="rec[-1]")  # sees the X part
print(DetectorErrorModel.from_circuit(circuit))
```

Output:
```plaintext
DIMENSION 1000003
DETECTORS 2
OBSERVABLES 0
ERROR(0.0010102039703011815) D1=1 # N1[X*]@4:q0
ERROR(0.010011022035230955) D0=1 # N1[Z*]@4:q0
ERROR(8.988793484528131e-05) D1=1000002 | D0=1 # N1[X*Z*]@4:q0
```

The rates differ from the class totals because independent X* and Z*
mechanisms that fire together already make an X*Z* Pauli.

These mechanisms are exact and independent, so `sample`, `to_lines`,
`to_generator_lines` and the decoders take them as they take any other
subgroup mechanism. The
solve costs at most 256 terms per distinct table (N2) whatever q is, with
the transform summed exactly over a common denominator and each binary64
logarithm and exponential correctly rounded, so that it keeps its
precision at q = 2147483629 and near full mixing, and so that every platform
and Python gives the same bits. The C library's `log1p` and `expm1` do not:
they differ between platforms and between processor features, and the sums
of the transform magnify a difference of one unit in the last place.
Every rate is within a few units in the last place of the largest
|log F(U)|, so a rate far below it keeps its absolute precision, not its
relative precision. Rates below `CLASS_SPLIT_TOLERANCE` (2**-44) times the
largest |log F(U)| are rounding and become 0 (see `_class_split`).

Not every class channel has this split. When some lambda_T is negative,
`from_circuit` raises a ValueError that names the gate and, for the most
negative rate, the class T, its weight, and the weight that the other rates,
as independent mechanisms, already put on T. A Z-biased channel with no X*Z*
part, `{"X*": 1e-3, "Z*": 1e-2}`, is such a case at every q: it gives X*Z*
the weight 0, and independent X* and Z* parts put about 1.01e-05 there. At q = 2 the split covers fewer channels than stim's split
into lines {I, P}: PAULI_CHANNEL_1(0.001, 0.002, 0.01) has stim's split and
no subgroup split, since Y would need a larger rate than X. A `pauli_probs`
table that lists every Pauli compiles to an exact table mechanism instead,
at small q.

## Limitations

- The dimension must be prime, so that Z_q is a field. `from_circuit` with
  `check_dimension_prime=False` still builds the model for a composite q
  (the frame rules and the subgroup argument hold over Z_q), but `merge_lines`
  then leaves lines whose leading coefficient is not a unit unmerged, and
  `to_lines` refuses composite dimensions.
- An N2 `prob_dist` lists all q**4 two-qudit Paulis, so `from_circuit` reads
  one of at most 10**7 entries (q up to 56) and keeps its non-zero entries
  as a table. Use `pauli_probs`, which lists only the Paulis that can occur,
  at larger q.
- A `pauli_probs` table holds only the Paulis it lists, so it cannot give
  every power of X at large q. Use class keys there.
- `to_lines` and `to_generator_lines` raise a ValueError for a model with a
  table mechanism, unless they are called with `approximate=True`, which
  gives first-order lines and marks the result approximate. Such a model
  refuses `sample` and `compile_sampler`. Sample the original model.
- Detector and observable expressions must be linear in their measurement
  records, with no constant term. `from_circuit` checks this exactly for
  plain arithmetic at prime q (and at any q when it has degree at most 1)
  and for expressions over few records (q**n <= 4096), and other
  expressions only on random inputs, which can miss one that is not linear
  (see its docstring). At prime q, plain arithmetic too large to check
  raises a ValueError.
- Every detector and observable must be deterministic without noise.
  `from_circuit` checks this.
- Noise probabilities can go up to the fully mixing value (`1 - 1/q` for
  N1 'f' and 'p', `1 - 1/q**2` for N1 'd', `1 - 1/q**4` for N2), where
  pi = 1. Stronger noise biases away from the identity and has no subgroup
  form, so `from_circuit` rejects it.
- A channel of class keys compiles only when its split into subgroup
  mechanisms has no negative rate (see above), and only below full mixing on
  every subgroup. Otherwise `from_circuit` raises a ValueError that names the
  gate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
import array
import copy
import dis
import functools
import gc as gc
import itertools
import math
import opcode
import operator
import os
import re
import threading
import types
import warnings
import weakref
from typing import NamedTuple

import numpy as np

from . import _tls  # noqa: F401  (right after NumPy loads; see sdim/_tls.py)
from ._dem_primality import (
    _is_prime,
    _jacobi,
    _strong_lucas_probable_prime,
    _MILLER_RABIN_BASES,
    _MILLER_RABIN_EXACT,
)
from ._gc import _gc_paused
from ._geometric import _skip_unit, log_keep as _log_keep
from .dem_fast import _table_row
from . import _backend
from ._lazy_jit import _kernel, njit, thread_count as _thread_count
from ._random import unread_draws
from ._sampling import (_MAX_SAMPLE_DIMENSION, _SAMPLE_DTYPES, _bit_packed_rows, _check_bit_packed,
                        _check_sample_dtype, _sample_dtype as _cached_sample_dtype)
from .circuit import Circuit, _OperationStore
from .pauli_channel import STAR, canonical_pauli_probs, format_pauli_key, is_class_table
from .program import (DetectorData, Program, _IR_DTYPE, _detector_mod, _gate_table, _member, _prob_dist_cdf,
                      _detector_caches, _refuse_non_clifford_gates, _store_detectors,
                      _store_ir)
from . import program as _program_module

# NumPy's warning about ragged nested sequences, in np.exceptions from NumPy 1.25 and in np before.
_VISIBLE_DEPRECATION_WARNING = getattr(np, "exceptions", np).VisibleDeprecationWarning
# NumPy before 1.24 warns about ragged input to np.array instead of raising ValueError.
_RAGGED_ONLY_WARNS = tuple(int(x) for x in np.__version__.split(".")[:2]) < (1, 24)

# Gate ids, in the order GateData registers the gates.
_X, _X_INV, _Z, _Z_INV = 1, 2, 3, 4
_H, _H_INV, _P, _P_INV = 5, 6, 7, 8
_CNOT, _CNOT_INV, _CZ, _CZ_INV, _SWAP = 9, 10, 11, 12, 13
_M, _M_X, _RESET = 14, 15, 16
_N1, _N2, _DETECTOR, _OBSERVABLE = 17, 18, 19, 20
_MUL = 22
_FRAME_GATES = {_H, _H_INV, _P, _P_INV, _CNOT, _CNOT_INV, _CZ, _CZ_INV, _SWAP, _M, _M_X, _RESET, _MUL}
_TWO_QUDIT_FRAME_GATES = (_CNOT, _CNOT_INV, _CZ, _CZ_INV, _SWAP)
_FRAME_GATE_TABLE = _gate_table(_FRAME_GATES)
_TWO_QUDIT_GATE_TABLE = _gate_table(_TWO_QUDIT_FRAME_GATES)

# Shots per independently seeded sampler block.
_SAMPLE_CHUNK = 256
# Below this estimated amount of work, sample on the calling thread rather than start worker threads.
_SAMPLE_PARALLEL_WORK = 200_000
# Sampler tasks per thread. Each task is a run of consecutive blocks; more tasks balance the load better.
_SAMPLE_TASKS_PER_THREAD = 8
# With fewer unit-fault probes than this, the forward kernel runs them on the calling thread.
_PROBE_PARALLEL_MIN = 2048
# from_circuit reads an N2 prob_dist, which lists all q**4 two-qudit Paulis, up to this many entries.
_MAX_PROB_DIST_ENTRIES = 10 ** 7
# Compute unit-fault responses with one backward sweep (True) or by pushing every unit fault forward
# to the end of the circuit (False). Both give the same model; the forward kernel is the reference.
_BACKWARD = True

# Whether the samplers draw with the chain walk of `sdim.dem_chain`: another random stream of the
# same law. Off unless SDIM_DEM_CHAIN is 1 when this module loads.
_CHAIN_STREAM = os.environ.get("SDIM_DEM_CHAIN", "") == "1"


def _sample_threads(blocks: int, shots: int, cost: float) -> int:
    return _thread_count() if blocks > 1 and shots * cost > _SAMPLE_PARALLEL_WORK else 1


def _run_tasks(task, n_tasks: int, n_threads: int) -> None:
    """
    Calls task(i) for every i in range(n_tasks), on up to n_threads threads.

    Each task should spend its time in a `nogil` numba kernel so the threads
    run at the same time. Threads take the next task as they finish one, and
    the calling thread works too. Every task writes only its own output, so
    the result does not depend on the number of threads or on scheduling.

    These are plain Python threads, started for this call and joined before it
    returns. numba's `parallel=True` thread pool is not used: under the GNU
    OpenMP layer it aborts processes forked after it has run, and under the
    workqueue layer it aborts when two Python threads use it at once.

    Raises:
        BaseException: The first exception a task raised. The other threads
            stop taking tasks, and all of them are joined first.
    """
    n_threads = min(n_threads, n_tasks)
    if n_threads <= 1:
        for i in range(n_tasks):
            task(i)
        return
    lock = threading.Lock()
    next_task = [0]
    failures = []

    def work():
        try:
            while True:
                with lock:
                    i = next_task[0]
                    if i >= n_tasks or failures:
                        return
                    next_task[0] = i + 1
                task(i)
        except BaseException as e:
            with lock:
                failures.append(e)

    threads = []
    for _ in range(n_threads - 1):
        thread = threading.Thread(target=work, name="sdim-dem-worker", daemon=True)
        try:
            thread.start()
        except RuntimeError:
            # No more threads can be started (for example at interpreter shutdown). The threads
            # already running and this one share the remaining tasks.
            break
        threads.append(thread)
    try:
        work()
    finally:
        try:
            for thread in threads:
                thread.join()
        except BaseException as e:
            # Interrupted while waiting: make the workers stop after their current task.
            with lock:
                failures.append(e)
            raise
    if failures:
        raise failures[0]


def _padded_labels(labels, count) -> list:
    """`labels` (None counts as empty) padded with "" up to `count` entries."""
    labels = [] if labels is None else labels
    try:
        missing = int(count) - len(labels)
    except (TypeError, ValueError):
        return labels
    return list(labels) + [""] * missing if missing > 0 else labels


# A high surrogate followed by a low one: JSON decodes their two escapes as one character.
_SURROGATE_PAIR = re.compile("[\ud800-\udbff][\udc00-\udfff]")
# The first line of a file written by format v1, which wrote labels verbatim, contains this.
_V1_HEADER_TAG = "(format: qdem v1)"


def _read_probability(text: str) -> float:
    """Read an ASCII probability in qdem or qxdem; float alone also accepts Unicode digits."""
    if not text.strip().isascii():
        raise ValueError("a probability must be written with ASCII digits")
    return float(text)


def _read_label(text: str) -> str:
    """A label in a format v2 file: a JSON string literal, or else the text itself (as format v1 wrote it)."""
    if text.startswith('"'):
        import json     # here, not at import: only DEM files with labels read it
        try:
            value = json.loads(text)
        except ValueError:
            return text
        if isinstance(value, str):
            return value
    return text


def _as_integer(x, what: str) -> int:
    """`operator.index(x)`, or a ValueError naming the generator entry."""
    try:
        return operator.index(x)
    except TypeError:
        raise ValueError(f"a generator has {what} {x!r}, which is not an integer") from None


def _plain_int(x):
    """x as a Python int if it is an integer of any type (a NumPy integer, say), else x itself."""
    if type(x) is int:
        return x
    try:
        return operator.index(x)
    except TypeError:
        return x


def _all_ints(gens: list) -> bool:
    """Whether every target and coefficient of these generators is a Python int."""
    return (set(map(type, itertools.chain.from_iterable(gens))) <= {int}
            and set(map(type, itertools.chain.from_iterable(g.values() for g in gens))) <= {int})


def _normalize_generators(mechanisms) -> bool:
    """
    Makes every integer target and coefficient in the mechanisms' generators a Python int.

    A mechanism with an entry of another type gets new generator dicts, in the same order.
    Entries that are not integers (floats, say) stay as they are, for `sample` to reject.
    Returns True when every entry was a Python int already, and False otherwise.
    """
    if _all_ints([g for m in mechanisms for g in m.generators]):
        return True
    for m in mechanisms:
        if any(type(t) is not int or type(v) is not int for g in m.generators for t, v in g.items()):
            m.generators = [{_plain_int(t): _plain_int(v) for t, v in g.items()} for g in m.generators]
    return False


def depolarizing_subgroup_probability(p: float, dimension: int, num_qudits: int) -> float:
    """
    Converts a depolarizing probability into a subgroup mechanism probability.

    Depolarizing noise applies a uniformly random non-identity Pauli with
    probability p. The equivalent subgroup mechanism applies a uniformly random
    Pauli, identity included, with probability pi. One in q**(2n) of those
    draws is the identity, so pi = p / (1 - q**(-2n)).

    q**(-2n) is the quotient of two Python ints, rounded once (to 0.0 when it
    is below the smallest float), so pi is the same on every platform and no q
    or n overflows.

    Args:
        p (float): Depolarizing probability.
        dimension (int): Qudit dimension q.
        num_qudits (int): Number of qudits n the channel acts on.

    Returns:
        float: The subgroup mechanism probability pi.
    """
    return p / (1.0 - 1 / _plain_int(dimension) ** (2 * _plain_int(num_qudits)))


def line_probability(pi: float, dimension: int, subgroup_rank: int) -> float:
    """
    Probability of each line mechanism when a subgroup mechanism is split into lines.

    A mechanism with probability pi on a rank-k subgroup is the same channel as
    (q**k - 1) / (q - 1) independent mechanisms, one per line of the subgroup,
    each with probability 1 - (1 - pi) ** (q ** (1 - k)). For q = 2 this is
    Gidney's decorrelated depolarization. A rank-1 mechanism is its own only
    line, so its line probability is pi exactly; the formula, evaluated in
    floating point, can change the last bit, and differently on different
    platforms.

    For rank 2 or more the formula is evaluated as -expm1(w * log1p(-pi)), as
    with the C library, but with w = q ** (1 - k) the quotient of two integers
    rounded once and log1p and expm1 correctly rounded (`sdim._class_math`,
    integer arithmetic only). Each step is then the same on every platform and
    every Python version, while the `pow`, `log1p` and `expm1` of a C library
    are not correctly rounded and differ between libraries. Where glibc's
    log1p and expm1 round correctly the result is the one glibc gave, but they
    misround often enough that on Linux about 8% of results differ from
    glibc's in the last bit or two.

    Args:
        pi (float): Probability of the rank-k mechanism.
        dimension (int): Qudit dimension q.
        subgroup_rank (int): Rank k of the subgroup (2n for n-qudit depolarizing).

    Returns:
        float: Probability of each line mechanism.

    Raises:
        ValueError: If pi is not in [0, 1].
    """
    if pi > 1.0:
        raise ValueError(f"pi = {pi} is above 1")
    if not pi >= 0.0:
        raise ValueError(f"pi = {pi} is not in [0, 1]")
    if pi == 1.0:
        # Uniform on the subgroup: every line is uniform too, and their sum is uniform again.
        return 1.0
    if subgroup_rank == 1:
        return float(pi)
    if pi == 0.0:
        return 0.0
    return _line_probability(float(pi), _plain_int(dimension), _plain_int(subgroup_rank))


@functools.lru_cache(maxsize=4096)
def _line_probability(pi: float, d: int, k: int) -> float:
    """
    `line_probability(pi, d, k)` for 0 < pi < 1 and a rank k other than 1: -expm1(w * log1p(-pi)),
    w = q ** (1 - k), with every step correctly rounded and no libm.

    The same arguments give the same result, so it is cached: a circuit has few distinct
    probabilities, and a call costs some microseconds (a few 160-bit integer products; the
    `decimal` fallback of `_class_math` runs only within about 2**-100 ulp of a midpoint).
    """
    from . import _class_math

    # For pi > 1/2, 1 - pi is exact (Sterbenz), and log(1 - pi) is the real number log1p(-pi).
    log_keep = _class_math.log1p(-pi) if pi <= 0.5 else _class_math.log(1.0 - pi)
    w = 1 / d ** (k - 1) if k >= 1 else float(d ** (1 - k))
    return _class_math.one_minus_exp(-(w * log_keep))


def merge_subgroup_probabilities(*pis: float) -> float:
    """
    Merges independent mechanisms that act on the same subgroup.

    The merged probability satisfies 1 - pi = (1 - pi_1)(1 - pi_2)...
    At q = 2, where a line that fires with probability pi applies its Pauli
    with probability pi / 2, this is the XOR rule p_1 (1 - p_2) + (1 - p_1) p_2.

    The result is the double nearest to the real number 1 - (1 - pi_1)(1 - pi_2)...
    (ties to even), found in exact integer arithmetic. It is therefore the same on
    every platform and every version of Python, NumPy and numba. For two
    probabilities that is a + b - a * b rounded once. The `log1p` and `expm1` of
    the C library, which this function used before, are not correctly rounded:
    they differ in the last bits between libraries, and between CPUs that run
    the same library. One probability merges to itself, none to 0.0 (never -0.0),
    and a probability of 1 makes the result 1.0.

    Args:
        *pis (float): Probabilities of the mechanisms to merge, each in [0, 1].

    Returns:
        float: Probability of the merged mechanism, 0.0 if there are none.

    Raises:
        ValueError: If a probability is not in [0, 1] (NaN included).
    """
    if len(pis) == 2 and isinstance(pis[0], float) and isinstance(pis[1], float):
        return _merge_pair(*pis)
    for pi in pis:
        if not 0.0 <= pi <= 1.0:
            raise ValueError(f"cannot merge a mechanism with probability {pi}: it is not in [0, 1]")
    # Each pi is n / m exactly, so 1 - prod(1 - pi) is (M - prod(m - n)) / M, M = prod(m), and the
    # division of two Python ints is correctly rounded. For a float, m is a power of 2.
    ratios = [_ratio(pi) for pi in pis]
    keep = _product([den - num for num, den in ratios])
    den = _product([den for _, den in ratios])
    return (den - keep) / den


def _ratio(pi) -> tuple:
    """pi as (numerator, denominator); NumPy integers and 0-d arrays, which lack as_integer_ratio, through float."""
    as_ratio = getattr(pi, "as_integer_ratio", None)
    return as_ratio() if as_ratio is not None else float(pi).as_integer_ratio()


def _product(values: list) -> int:
    """The product of Python ints, multiplied in pairs so that a long list costs about one big product."""
    while len(values) > 1:
        half = len(values) // 2
        values = [x * y for x, y in zip(values[:half], values[half:2 * half])] + values[2 * half:]
    return values[0] if values else 1


@functools.lru_cache(maxsize=4096)
def _merge_pair(a: float, b: float) -> float:
    """
    `merge_subgroup_probabilities(a, b)` for two floats, bit for bit: a + b - a * b rounded once.

    A circuit has few distinct pairs of probabilities and a model has many merges, so the
    results are cached; a hit costs less than the `log1p` and `expm1` that this replaced.
    """
    if not 0.0 <= a <= 1.0:
        raise ValueError(f"cannot merge a mechanism with probability {a}: it is not in [0, 1]")
    if not 0.0 <= b <= 1.0:
        raise ValueError(f"cannot merge a mechanism with probability {b}: it is not in [0, 1]")
    na, da = a.as_integer_ratio()
    nb, db = b.as_integer_ratio()
    den = da * db
    return (den - (da - na) * (db - nb)) / den


def _merge_other(a, b) -> float:
    """
    `merge_lines`' merge of two probabilities that `_merge_pair` declines (not floats, or not
    hashable). They are compared as daa2041's `_merge_pair` compared them first, so that one that
    cannot be compared with a float fails with the same TypeError ("'<' not supported ...").
    """
    if 0.0 < a < 1.0 and 0.0 < b < 1.0:
        pass
    return merge_subgroup_probabilities(a, b)


@dataclass(frozen=True, eq=False)
class PauliTable:
    """
    The alternatives of a general Pauli channel, shared by the mechanisms that use it.

    Row k says that the channel applies the Pauli with exponents
    `coefficients[k]` with probability `probabilities[k]`. The coordinates
    are X then Z on each qudit: (x, z) for a one-qudit channel and
    (x1, z1, x2, z2) for a two-qudit channel. The rows are disjoint
    outcomes, so the channel applies a listed Pauli with probability
    `probability`, the sum of the rows, and no Pauli otherwise.

    A table holds the rows that were written down and nothing else. Its
    size does not depend on the dimension, and it does not know the
    dimension: `check` tests the rows against one.

    A table cannot be changed. The constructor copies both arrays and
    marks the copies read-only, so many mechanisms can share one table.
    Two tables are equal when they have the same rows in the same order
    (probabilities compared bit for bit), and equal tables have equal
    hashes.

    Attributes:
        num_coords (int): Number of coordinates, 2 for N1 and 4 for N2.
        coefficients (np.ndarray): int64 array of shape
            (alternatives, num_coords) with residues mod q.
        probabilities (np.ndarray): float64 array of shape (alternatives,).

    Raises:
        ValueError: If num_coords is not 2 or 4, the
            coefficients are not integers that fit in int64 or do not have
            num_coords columns, or the number of probabilities is not the
            number of rows.
    """

    num_coords: int
    coefficients: np.ndarray
    probabilities: np.ndarray

    def __post_init__(self):
        n = _plain_int(self.num_coords)
        if type(n) is not int or n not in (2, 4):
            raise ValueError("a PauliTable needs num_coords = 2 (one qudit) or 4 (two qudits), not "
                             f"{self.num_coords!r}")
        try:
            if _RAGGED_ONLY_WARNS:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", _VISIBLE_DEPRECATION_WARNING)
                    coefficients = np.array(self.coefficients)
            else:       # the warning filters belong to the process, so they are left alone
                coefficients = np.array(self.coefficients)
        except (ValueError, OverflowError, _VISIBLE_DEPRECATION_WARNING):
            raise ValueError("the coefficients of a PauliTable must be a rectangular array of integers") from None
        if coefficients.size == 0:
            coefficients = np.zeros((0, n), dtype=np.int64)
        elif coefficients.dtype.kind not in "iu" or (coefficients.dtype.kind == "u" and coefficients.dtype.itemsize == 8
                                                     and int(coefficients.max()) > np.iinfo(np.int64).max):
            raise ValueError("the coefficients of a PauliTable must be integers that fit in int64, not "
                             f"an array of dtype {coefficients.dtype}")
        if coefficients.ndim != 2 or coefficients.shape[1] != n:
            raise ValueError(f"the coefficients of a PauliTable with num_coords = {n} must have shape "
                             f"(alternatives, {n}), not {coefficients.shape}")
        coefficients = np.ascontiguousarray(coefficients, dtype=np.int64)
        try:
            probabilities = np.array(self.probabilities, dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError("the probabilities of a PauliTable must be real numbers") from None
        if probabilities.shape != (coefficients.shape[0],):
            raise ValueError(f"a PauliTable with {coefficients.shape[0]} rows of coefficients needs "
                             f"{coefficients.shape[0]} probabilities, not an array of shape {probabilities.shape}")
        coefficients.flags.writeable = False
        probabilities.flags.writeable = False
        object.__setattr__(self, "num_coords", n)
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "probabilities", probabilities)
        object.__setattr__(self, "_total", None)
        object.__setattr__(self, "_hash", None)
        object.__setattr__(self, "_alias", None)

    @property
    def num_alternatives(self) -> int:
        """Number of rows."""
        return self.coefficients.shape[0]

    @property
    def probability(self) -> float:
        """
        The probability that the channel applies one of its rows: `math.fsum`
        of the probabilities, computed once.

        Returns:
            float: The total. For a table that passes `check` it is at most 1.0.
        """
        total = self._total
        if total is None:
            total = math.fsum(self.probabilities.tolist())
            object.__setattr__(self, "_total", total)
        return total

    def alias_table(self) -> tuple:
        """
        Walker's alias table of the rows given that the channel fires, built once and kept.

        Row k has the conditional probability probabilities[k] / probability.
        To draw a row, pick a slot i uniformly among the rows and a uniform
        64-bit integer r, and take row i when r < keep[i] and row alias[i]
        otherwise. The table is built by Vose's method in time and memory
        linear in the number of rows. It does not depend on the dimension.

        keep[i] is the keep probability of slot i times 2**64, rounded down,
        and at least 1 for a row of positive probability, so every such row
        can be drawn. A slot that always keeps its row has alias[i] = i. The
        law the table draws differs from the conditional law by the rounding
        of float64 sums, about 1e-16 per row, and by at most 2**-64 per slot.

        Returns:
            tuple[np.ndarray, np.ndarray]: keep (uint64) and alias (int64),
                one entry per row, both read-only. Every mechanism that
                holds this table shares them.

        Raises:
            ValueError: If the table has no row, a probability is NaN,
                infinite or negative, or every probability is zero.
        """
        cached = self._alias
        if cached is None:
            probabilities = self.probabilities
            total = self.probability
            if not (len(probabilities) and np.isfinite(probabilities).all() and float(probabilities.min()) >= 0.0
                    and 0.0 < total < math.inf):
                raise ValueError("a PauliTable needs at least one row and finite probabilities that are not "
                                 "negative and not all zero to have an alias table")
            accept = np.ones(len(probabilities), dtype=np.float64)
            alias = np.arange(len(probabilities), dtype=np.int64)
            if len(probabilities) > 1:
                _vose_alias(probabilities / total, accept, alias)
            keep = np.full(len(accept), np.iinfo(np.uint64).max, dtype=np.uint64)
            partial = alias != np.arange(len(alias))
            # A slot with an alias has accept < 1, so accept * 2**64 is below 2**64 and converts exactly.
            keep[partial] = np.maximum((accept[partial] * 18446744073709551616.0).astype(np.uint64),
                                       (probabilities[partial] > 0.0).astype(np.uint64))
            keep.flags.writeable = False
            alias.flags.writeable = False
            cached = (keep, alias)
            object.__setattr__(self, "_alias", cached)
        return cached

    def check(self, dimension: int) -> None:
        """
        Checks the rows against a dimension.

        The cost is linear in the number of entries and does not depend on
        the dimension.

        Args:
            dimension (int): Qudit dimension q.

        Raises:
            ValueError: If a coefficient is outside 0 .. q - 1, a row is all
                zero (the identity is the outcome that no row lists), a
                probability is NaN, infinite, zero or negative, or the
                probabilities sum to more than 1. The sum is tested exactly:
                1 is allowed and anything above it is refused.
        """
        d = _plain_int(dimension)
        coefficients, probabilities = self.coefficients, self.probabilities
        if not len(probabilities):
            return
        if int(coefficients.min()) < 0 or int(coefficients.max()) >= d:
            row = int(np.flatnonzero(((coefficients < 0) | (coefficients >= d)).any(axis=1))[0])
            raise ValueError(f"row {row} of the table is {coefficients[row].tolist()}, with a coefficient outside "
                             f"0 .. {d - 1}")
        zero = np.flatnonzero(~coefficients.any(axis=1))
        if len(zero):
            raise ValueError(f"row {int(zero[0])} of the table is the identity (all coefficients zero); the identity "
                             "is the outcome that no row lists, so leave it out")
        bad = np.flatnonzero(~(np.isfinite(probabilities) & (probabilities > 0.0)))
        if len(bad):
            raise ValueError(f"row {int(bad[0])} of the table has probability {float(probabilities[bad[0]])!r}; "
                             "a probability must be finite and above 0")
        excess = math.fsum(itertools.chain(probabilities.tolist(), (-1.0,)))
        if excess > 0.0:
            raise ValueError(f"the probabilities of the table sum to {self.probability!r}, which is more than 1 by "
                             f"{excess!r}; the rows are disjoint outcomes")

    def __eq__(self, other):
        if other is self:
            return True
        if not isinstance(other, PauliTable):
            return NotImplemented
        return (self.num_coords == other.num_coords
                and np.array_equal(self.coefficients, other.coefficients)
                and np.array_equal(self.probabilities.view(np.uint64), other.probabilities.view(np.uint64)))

    def __hash__(self):
        value = self._hash
        if value is None:
            value = hash((self.num_coords, self.coefficients.tobytes(), self.probabilities.tobytes()))
            object.__setattr__(self, "_hash", value)
        return value

    def __reduce__(self):
        return PauliTable, (self.num_coords, self.coefficients, self.probabilities)


@dataclass
class ErrorMechanism:
    """
    One independent error mechanism in a `DetectorErrorModel`.

    Without a table this is a subgroup mechanism. With probability
    `probability` it fires and adds
    a_1 * generators[0] + a_2 * generators[1] + ... to the detector and
    observable values, with each a_j uniform on Z_q. Zero is included, so a
    mechanism can fire and still change nothing.

    With a table this is a table mechanism, the exact form of a general
    Pauli channel. `generators` is then positional: generators[j] is the
    response of a unit fault on coordinate j of the table (X then Z on each
    qudit), and it is an empty dict when no detector or observable sees
    that fault. There are exactly `table.num_coords` generators. With
    probability `table.probabilities[k]` the mechanism adds
    sum_j table.coefficients[k, j] * generators[j], and with probability
    1 - `probability` it adds nothing. The alternatives are disjoint, and
    `probability` must equal `table.probability`, the `math.fsum` of the
    rows. The constructor does not check this. `str` and `write_to_file`
    raise a ValueError for a table mechanism whose probability differs
    from its table's total or that does not have one generator per
    coordinate.

    Attributes:
        probability (float): Firing probability. For a table mechanism, the
            total of the table.
        generators (list[dict[int, int]]): Sparse vectors {target: coefficient mod q}.
            Targets 0 to num_detectors - 1 are detectors, and target
            num_detectors + k is logical observable k.
        source (str): Name of the noise gate(s) the mechanism came from.
        table (PauliTable, optional): The table of a table mechanism, None
            for a subgroup mechanism. Mechanisms can share one table.
    """

    probability: float
    generators: list
    source: str = ""
    table: PauliTable | None = None

    @property
    def rank(self) -> int:
        """Number of generators. For a table mechanism this is `table.num_coords`."""
        return len(self.generators)


@dataclass
class DetectorErrorModel:
    """
    A detector error model made of independent `ErrorMechanism`s.

    A mechanism is a subgroup mechanism or, for a general Pauli channel, a
    table mechanism (see `ErrorMechanism`). `sample` and `compile_sampler`
    draw both kinds from their exact laws. `to_lines` and
    `to_generator_lines` raise a ValueError for a model with a table
    mechanism, unless they are called with `approximate=True`, which
    replaces each table mechanism by first-order lines and marks the
    result with `approximate`. `merge_lines` leaves table mechanisms as
    they are.

    Build one from a circuit with `from_circuit`, or load one with
    `read_from_file`. The constructor turns NumPy integers in the dimension,
    the counts and the generators of the given mechanisms into Python ints
    (one pass over their entries), so every method computes with exact ints.
    Mechanisms added later may hold NumPy integers too: `str` and
    `write_to_file` convert their generators the same way, `merge_lines`
    those of the rank-1 mechanisms it merges, and `to_lines` all of them
    when it expands them in Python (q above 2**31 - 1); `sample` reads them
    as Python ints.

    `sample` checks and packs every mechanism on each call. To draw many
    batches from one model, compile a sampler once and call it instead; its
    calls continue one random stream:

        sampler = dem.compile_sampler(seed=5)
        for _ in range(100):
            detectors, observables = sampler.sample(256)

    The 100 batches are, row for row, `dem.sample(25_600, seed=5)`.

    Attributes:
        dimension (int): Qudit dimension q.
        num_detectors (int): Number of detectors.
        num_observables (int): Number of logical observables.
        mechanisms (list[ErrorMechanism]): The error mechanisms.
        detector_labels (list[str]): Label of each detector, "" if it has none.
            A shorter list (the default is empty) is padded with "" to
            num_detectors entries, as `read_from_file` and `from_circuit` give.
        observable_labels (list[str]): Label of each logical observable, "" if
            it has none, padded the same way.
        approximate (bool): True when the model is an approximation of
            another model and not the same channel: a result of `to_lines`
            or `to_generator_lines` that replaced a table mechanism, or a
            mechanism of rank 2 or more in `to_generator_lines`, by lines.
            Defaults to False. `merge_lines` keeps it, `to_lines` and
            `to_generator_lines` pass it on to their result, and `str`,
            `write_to_file` and `read_from_file` keep it as an
            `APPROXIMATE` line. `sample` and `compile_sampler` raise a
            ValueError while it is True.
    """

    dimension: int
    num_detectors: int = 0
    num_observables: int = 0
    mechanisms: list = field(default_factory=list)
    detector_labels: list = field(default_factory=list)
    observable_labels: list = field(default_factory=list)
    approximate: bool = False

    # The method that makes approximate models of this class, for the message of `_refuse_sampling`.
    _approximated_by = "to_lines or to_generator_lines"

    def __post_init__(self):
        # NumPy integers have no three-argument pow and overflow int64 (q ** k in to_lines, say).
        self.dimension = _plain_int(self.dimension)
        self.num_detectors = _plain_int(self.num_detectors)
        self.num_observables = _plain_int(self.num_observables)
        _normalize_generators(self.mechanisms)
        self.detector_labels = _padded_labels(self.detector_labels, self.num_detectors)
        self.observable_labels = _padded_labels(self.observable_labels, self.num_observables)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_circuit(cls, circuit: Circuit, merge: bool = True, check_dimension_prime: bool = True) -> "DetectorErrorModel":
        """
        Builds the DEM of a noisy circuit.

        Every N1 or N2 gate with non-zero probability and a visible effect
        becomes one mechanism, so the size of the model does not depend on q.
        A gate with `pauli_probs`, and an N2 gate with `prob_dist`, becomes a
        table mechanism (see `ErrorMechanism` and `PauliTable`): its
        generators are the responses of the X and Z unit faults on each of
        its qudits, in that order, and its table lists the Paulis of the
        channel with their probabilities. Gates whose tables have the same
        rows share one `PauliTable`. A `pauli_probs` table costs its listed
        entries. A `prob_dist` costs its q**4 entries and is refused above
        10**7 of them. A `pauli_probs` table of class keys (`X*`, `Z*,Z*`)
        becomes up to 3 (N1) or 15 (N2) ordinary subgroup mechanisms, its
        exact split (see "Channels of class keys" in the module docstring),
        at a cost that does not depend on q.
        Negative qudit indices count back from the end of the circuit's
        qudits, as in `Program`.

        Detector and observable expressions must be linear in their records,
        with no constant term. This is checked exactly for any expression
        over n records with q**n <= 4096, which is evaluated on all of
        Z_q^n, and for plain arithmetic (rec[k], integer constants, unary
        minus, binary +, - and *, ** by a non-negative integer constant, and
        % by a non-zero multiple of q) where no product multiplies out more
        than 4096 pairs of terms, at prime q, or at any q when it has degree
        at most 1. At prime q, plain arithmetic with a larger product (of
        long sums of records, say) raises instead, unless q**n <= 4096.
        Other expressions over more records, such as ones that call abs or
        use //, unary + or a negative power, and at a composite q plain
        arithmetic of degree 2 or more or with a larger product, are checked
        on random inputs: one that is not linear but agrees with a linear
        expression on all of them is missed, and the model is then wrong for
        it.

        Args:
            circuit (Circuit): Circuit with N1/N2 noise and DETECTOR /
                LOGICAL_OBSERVABLE instructions.
            merge (bool): Merge mechanisms with one generator that act on the
                same line of detector space, see `merge_lines`. Defaults to
                True.
            check_dimension_prime (bool): Raise if the dimension is not prime.
                Defaults to True. With False, a composite q is compiled with
                the same frame rules, which hold over Z_q; merging then skips
                lines whose leading coefficient is not a unit mod q, and
                `to_lines` and `read_from_file` (by default) refuse the model.

        Returns:
            DetectorErrorModel: The compiled model. Every generator lists its
                targets in increasing order.

        Raises:
            ValueError: If the circuit holds T or T_INV (not Clifford gates;
                see sdim.magic), the dimension is not prime, an N1 gate has an
                unknown noise channel, a `pauli_probs` table is not valid
                (it is checked again here, since a stored table is kept
                without a copy), a `prob_dist` is not valid or has more
                than 10**7 entries, a `pauli_probs` table of class keys has
                no split into independent subgroup mechanisms (a negative
                rate, or full mixing on a subgroup), a noise
                probability is above the fully mixing value, a two-qudit gate
                acts on one qudit twice, or a detector or observable has a
                non-zero constant term, is found not to be linear in its
                records, is plain arithmetic too large to check at prime q
                (see above), or is not deterministic without noise.
            IndexError: If a gate acts on a qudit outside the circuit.
        """
        d = circuit.dimension
        if check_dimension_prime and not _is_prime(d):
            raise ValueError("Compact qudit DEMs require a prime dimension (Z_d must be a field).")
        with _gc_paused():
            direct = cls is DetectorErrorModel and type(circuit) is Circuit and type(merge) is bool
            compiled = _shared_compile(circuit, merge if direct else None)
            if cls is DetectorErrorModel:
                # What __init__ and __post_init__ do with these arguments (the mechanisms are set below).
                dem = object.__new__(cls)
                dem.dimension = _plain_int(d)
                if type(compiled) is tuple:
                    nd, no, det, obs, dem.mechanisms = compiled
                    dem.num_detectors, dem.num_observables = nd, no
                    dem.detector_labels = _padded_labels(det, nd)
                    dem.observable_labels = _padded_labels(obs, no)
                    dem.approximate = False
                    return dem
                dem.num_detectors = _plain_int(compiled.num_detectors)
                dem.num_observables = _plain_int(compiled.num_observables)
                dem.mechanisms = []
                dem.detector_labels = _padded_labels(list(compiled.detector_labels), dem.num_detectors)
                dem.observable_labels = _padded_labels(list(compiled.observable_labels), dem.num_observables)
                dem.approximate = False
            else:
                dem = cls(dimension=d,
                          num_detectors=compiled.num_detectors,
                          num_observables=compiled.num_observables,
                          detector_labels=list(compiled.detector_labels),
                          observable_labels=list(compiled.observable_labels))
            # Same result as keeping every noise gate with prob > 0 and a visible unit fault, then
            # calling merge_lines(), but built from flat arrays.
            dem.mechanisms = compiled.mechanisms(merge)
        return dem

    def merge_lines(self) -> None:
        """
        Merges rank-1 mechanisms that act on the same line of detector space.

        Two generators are on the same line when one is a unit multiple of
        the other. Each generator is reduced mod q, sorted by target, and
        scaled so its first coefficient is 1, and mechanisms with equal scaled
        generators are merged with `merge_subgroup_probabilities`, in order of
        first appearance. The merged source joins the sources of all the
        merged mechanisms with "+", in order; each source goes into exactly
        one merged source, so the sources take no more room than before.
        Mechanisms of rank 2 or more come after the lines, as they are,
        since two of them almost never share a subgroup. Table mechanisms
        are never merged, whatever their number of generators: they stay
        as they are, among the mechanisms that come after the lines.

        A generator with no non-zero coefficient, or (composite q only) one
        whose first coefficient is not a unit mod q, cannot be scaled that
        way; its mechanism stays in its place, reduced and sorted but not
        merged with any other.

        Raises:
            ValueError: If two merged mechanisms have probabilities outside [0, 1].
        """
        d = _plain_int(self.dimension)
        merged: dict = {}
        sources: dict = {}
        lines: list = []
        others: list = []
        with _gc_paused():
            for mech in self.mechanisms:
                (lines if len(mech.generators) == 1 and mech.table is None else others).append(mech)
            # Mechanisms added after the constructor may hold NumPy integers, which overflow here.
            _normalize_generators(lines)
            for mech in lines:
                key, scaled = _canonical_line(mech.generators[0], d)
                if key is None:
                    merged[object()] = ErrorMechanism(mech.probability, [scaled], mech.source)
                    continue
                prev = merged.get(key)
                if prev is not None:
                    try:
                        prev.probability = _merge_pair(prev.probability, mech.probability)
                    except (TypeError, AttributeError):
                        # A probability that is not a float, such as a NumPy integer or 0-d array.
                        prev.probability = _merge_other(prev.probability, mech.probability)
                    parts = sources.get(key)
                    if parts is None:
                        sources[key] = [prev.source, mech.source]
                    else:
                        parts.append(mech.source)
                else:
                    merged[key] = ErrorMechanism(mech.probability, [scaled], mech.source)
            # Joining once gives the same string as appending "+" + source on every merge.
            for key, parts in sources.items():
                merged[key].source = "+".join(parts)
            self.mechanisms = list(merged.values()) + others

    # -------------------------------------------------------- decorrelation
    def to_lines(self, max_lines_per_mechanism: int = 10 ** 6, *, approximate: bool = False) -> "DetectorErrorModel":
        """
        Expands the model into independent rank-1 (line) mechanisms.

        A rank-k mechanism with probability pi becomes (q**k - 1) / (q - 1)
        line mechanisms with probability `line_probability(pi, d, k)`. Lines
        are enumerated in the error space Z_q^k and then mapped through the
        generators, so the expansion stays exact when the generators are
        linearly dependent. Lines with no effect are dropped and repeated
        lines are merged.

        Each line mechanism, when it fires, adds a uniformly random multiple
        a * v (a uniform on Z_q, zero included) of its one vector v. At q = 2
        that is a single shift applied with probability pi / 2; for q > 2 the
        q - 1 non-zero multiples of v are equally likely. The number of lines
        grows like q**(k-1), so this is only practical for small q. It is the
        form to use for decoders that expect independent mechanisms that each
        move along one direction of detector space, and for comparing with
        stim at q = 2.

        Table mechanisms. A general Pauli channel has no exact split into
        independent lines, so a model with a table mechanism is refused
        unless `approximate` is True. Then each table mechanism becomes
        first-order lines, as follows:

        1. Row k of the table, with probability p_k and coefficients c_k,
           shifts the detectors and observables by s_k = sum_j c_kj g_j mod q,
           g_j being the mechanism's generators. Rows with s_k = 0 are dropped.
        2. The rows are grouped by the line their shift spans, so s and a * s
           (a a unit mod q) are in one group. Let r be the sum of the
           probabilities of a group.
        3. Each group becomes one line mechanism on its shift, scaled so its
           first coefficient is 1, with probability
           pi = min(1, r * q / (q - 1)).

        The table mechanism moves along a group's line with probability r,
        and a line mechanism with probability pi moves along its line with
        probability pi * (q - 1) / q, so this pi matches r exactly while
        r <= (q - 1) / q. What the lines keep, at every q: the probability
        that the mechanism's shift is a non-zero point of a given line, and
        so the probability that a detector or observable changes, to first
        order in the probabilities of the table. Two lines of one table both
        fire with probability of order r**2, where the rows of the table are
        disjoint, so the joint law agrees to first order only. Within a line
        the shift becomes uniform on the q - 1 non-zero multiples, so the
        law of the values themselves agrees to first order only at q = 2, or
        when the rows of each group put equal probability on all q - 1
        multiples of its shift. A table with one such group, and r at most
        (q - 1) / q, is copied exactly. A table mechanism gives at most one
        line per row, whatever q is, and the lines go through the same
        merging as the others. The result is marked `approximate`.

        Args:
            max_lines_per_mechanism (int): Raise instead of expanding a
                mechanism into more lines than this. Defaults to 10**6.
            approximate (bool): Replace each table mechanism by the
                first-order lines above. Defaults to False, which refuses a
                model with a table mechanism. A model without one gives the
                same result either way.

        Returns:
            DetectorErrorModel: A new model in which every mechanism has rank 1.
                Its `approximate` is True when a table mechanism was replaced
                or this model is approximate itself, and False otherwise.

        Raises:
            ValueError: If the dimension is not prime (the line decomposition
                needs Z_q to be a field), a mechanism needs more than
                `max_lines_per_mechanism` lines, a probability is not in
                [0, 1], or the model has a table mechanism and `approximate`
                is False. With `approximate` True, also if a table mechanism
                is not consistent with its table (see `ErrorMechanism`) or a
                table fails `PauliTable.check`.
        """
        d, has_tables, mechs, pls = self._line_inputs(max_lines_per_mechanism, approximate)
        out = DetectorErrorModel(d, self.num_detectors, self.num_observables, [],
                                 list(self.detector_labels), list(self.observable_labels),
                                 approximate=bool(self.approximate) or has_tables)
        with _gc_paused():
            lines = _lines_from_arrays(mechs, pls, d)
            if lines is not None:
                out.mechanisms = lines
                return out
            # q above 2**31 - 1, or entries that are not integers: expand one dict at a time.
            _normalize_generators(mechs)
            for mech, pl in zip(mechs, pls):
                for direction in _projective_points(d, mech.rank):
                    combined: dict = {}
                    for coeff, gen in zip(direction, mech.generators):
                        if coeff == 0:
                            continue
                        for t, v in gen.items():
                            combined[t] = (combined.get(t, 0) + coeff * v) % d
                    combined = {t: v for t, v in combined.items() if v}
                    if combined:
                        out.mechanisms.append(ErrorMechanism(pl, [combined], mech.source))
            out.merge_lines()
        return out

    def _line_inputs(self, max_lines_per_mechanism: int, approximate: bool) -> tuple:
        """
        The checks of `to_lines` and the mechanisms it expands, before any expansion.

        Returns (d, has_tables, mechs, pls): the dimension as a Python int, whether the model has
        a table mechanism, the mechanisms to expand (each table mechanism replaced by its
        first-order lines) and the line probability of each. Raises what `to_lines` raises
        before it expands anything.
        """
        d = _plain_int(self.dimension)
        if not _is_prime(d):
            raise ValueError(f"to_lines needs a prime dimension, not {d}: the split into independent line "
                             "mechanisms only holds when Z_d is a field")
        has_tables = _any_table(self.mechanisms)
        if has_tables and not approximate:
            self._refuse_tables("to_lines", "A general Pauli channel has no exact split into independent line "
                                "mechanisms. Pass approximate=True for first-order lines, at most one per row "
                                "of the table.")
        if has_tables:
            # Checks every table, and that each table mechanism has its table's total and coordinates.
            self._tables()
        if not has_tables:
            pls = _subgroup_line_probabilities(self.mechanisms, d, max_lines_per_mechanism)
            if pls is not None:
                return d, has_tables, list(self.mechanisms), pls
        with _gc_paused():
            # The checks and line probabilities, mechanism by mechanism. A table mechanism is
            # replaced by its first-order lines, whose probabilities are used as they are.
            mechs = []
            pls = []
            rows: dict = {}
            for mech in self.mechanisms:
                if mech.table is not None:
                    lines = _table_lines(mech, d, rows)
                    if len(lines) > max_lines_per_mechanism:
                        raise ValueError(f"{len(lines)} lines for one table mechanism, above "
                                         f"max_lines_per_mechanism = {max_lines_per_mechanism}")
                    mechs.extend(lines)
                    pls.extend(line.probability for line in lines)
                    continue
                k = mech.rank
                num_lines = (d ** k - 1) // (d - 1)
                if num_lines > max_lines_per_mechanism:
                    raise ValueError(f"{num_lines} lines for one mechanism; use the compact form for this dimension")
                mechs.append(mech)
                pls.append(line_probability(mech.probability, d, k))
        return d, has_tables, mechs, pls

    def _line_arrays(self, approximate: bool = False):
        """
        The mechanisms of `to_lines(approximate=approximate)` as arrays, without building them.

        Returns (probability, lptr, ltgt, lval): line l has the probability probability[l] and
        the entries lptr[l]:lptr[l + 1] of ltgt / lval, and the lines are those of `to_lines`, in
        its order, with the same probabilities bit for bit. Returns None where `to_lines` expands
        one dict at a time (see `_lines_from_arrays`) or merges lines the kernel leaves to Python
        (see `_merge_line_groups`), and raises what `to_lines` raises.
        """
        d, _, mechs, pls = self._line_inputs(10 ** 6, approximate)
        expanded = _expanded_lines(mechs, d)
        if expanded is None:
            return None
        line_mech, lptr, ltgt, lval = expanded
        group = _line_groups(lptr, ltgt, lval)
        n_groups = int(group.max()) + 1 if group.shape[0] else 0
        probability = np.empty(n_groups, dtype=np.float64)
        first = np.empty(n_groups, dtype=np.int64)
        bad = _merge_line_groups(group, np.array(pls, dtype=np.float64)[line_mech], probability, first)
        if bad >= 0:
            return None             # a probability outside [0, 1], where to_lines raises, or a merge for Python
        sizes = lptr[first + 1] - lptr[first]
        rptr = np.zeros(n_groups + 1, dtype=np.int64)
        np.cumsum(sizes, out=rptr[1:])
        take = _segments(lptr[first], sizes)
        return probability, rptr, ltgt[take], lval[take]

    def to_generator_lines(self, *, approximate: bool = False) -> "GeneratorLineModel":
        """
        Replaces every mechanism by one line per basis vector of its subgroup.

        `to_lines` is exact and makes (q**k - 1) / (q - 1) lines from a rank-k
        mechanism. This method makes k of them, so the size of its result does
        not depend on q. The price is that the result is an approximation of
        the model whenever a mechanism has rank 2 or more. The returned
        `GeneratorLineModel` says so in its `approximate` attribute.

        The basis. For each mechanism the method computes a basis b_1, ..., b_r
        of the subgroup S spanned by its generators (r is the rank of S, which
        is below the number of generators when they are linearly dependent).
        Count the detectors a vector touches and call that its weight
        (observables do not count). The basis is chosen greedily by weight
        from the generators themselves, the rows of the reduced row echelon
        form of S, and differences of two such rows whose entries outside
        their pivots are parallel. This makes the number of basis vectors of
        weight 0, of weight at most 1 and of weight at most 2 as large as any
        basis of S allows: if S has two independent vectors that touch at most
        two detectors each, the basis has two such vectors. Among candidates
        of equal weight the mechanism's own generators come first. Vectors of
        weight 3 or more are rows of the reduced row echelon form, which is a
        heuristic and not a minimum. Every basis vector is sorted by target
        and scaled so that its first coefficient is 1, as `merge_lines` does.
        The work for one mechanism is polynomial in its number of generators
        and in the number of targets they touch, and nothing depends on q.

        The probability rule. A mechanism that fires with probability pi adds
        a_1 * b_1 + ... + a_r * b_r with (a_1, ..., a_r) uniform on Z_q^r. Its
        coordinate a_j is therefore zero with probability 1 - pi * (1 - 1/q)
        and takes each non-zero value with probability pi / q. That is the law
        of a line mechanism on b_j with probability pi, so every line gets

            probability(line j) = pi.

        The same number comes out of the exact decomposition: q**(r - 1) of
        the lines of `to_lines` have a non-zero j-th coordinate, each has
        probability 1 - (1 - pi) ** (q ** (1 - r)), and merging them with
        `merge_subgroup_probabilities` gives 1 - (1 - pi) = pi.

        What is exact and what is not. Each line alone has the exact law of
        its coordinate, for every pi. So the probability that line j carries a
        non-zero shift, pi * (1 - 1/q), is exact, and so is the expected
        number of lines that do, r * pi * (1 - 1/q). A detector touched by
        exactly one line of a mechanism fires with its exact probability. The
        joint law is not kept: the r lines fire independently, while the r
        coordinates of the mechanism fire together. Two coordinates are both
        non-zero with probability pi * (1 - 1/q)**2 in the mechanism and
        pi**2 * (1 - 1/q)**2 in the result, and a detector touched by m lines
        of one mechanism fires with probability (1 - (1 - pi)**m) * (1 - 1/q)
        in place of pi * (1 - 1/q). No choice of r independent lines can match
        the joint law to first order in pi when r >= 2, because the mechanism
        puts first-order weight on all (q**r - 1) / (q - 1) lines of S. A
        mechanism of rank 1 is copied exactly.

        Lines of different mechanisms that coincide are not merged, so the
        number of lines is the sum of the ranks. Call `merge_lines` on the
        result to merge them. A line that touches no detector (it moves
        observables only) is kept, since it is part of the subgroup.

        Table mechanisms. A general Pauli channel is not a subgroup, so it
        has no basis of lines, and a model with a table mechanism is refused
        unless `approximate` is True. Then each table mechanism becomes the
        first-order lines that `to_lines` makes from it, by the same rule:
        the rows are grouped by the line their shift spans, rows with no
        shift are dropped, and a group with total probability t gets
        pi = min(1, t * q / (q - 1)). That is at most one line per row,
        whatever q is, and the result is marked `approximate`.

        Use this as the input of a decoder at large q, where `to_lines` cannot
        be built. It is not for sampling: `sample` and `compile_sampler` of an
        approximate result raise a ValueError, since they would draw the lines
        independently. Sample this model instead.

        Args:
            approximate (bool): Replace each table mechanism by first-order
                lines (see above). Defaults to False, which refuses a model
                with a table mechanism. A model without one gives the same
                result either way.

        Returns:
            GeneratorLineModel: A new model in which every mechanism has rank
                1. `line_mechanism[i]` is the index in this model of the
                mechanism that line i came from, and `approximate` is True
                when some mechanism has rank 2 or more, a table mechanism was
                replaced, or this model is approximate itself.

        Raises:
            ValueError: If the dimension is not prime (a basis needs Z_q to be
                a field), a target or coefficient is not an integer, or the
                model has a table mechanism and `approximate` is False. With
                `approximate` True, also if a table mechanism is not
                consistent with its table (see `ErrorMechanism`) or a table
                fails `PauliTable.check`.
        """
        has_tables = _any_table(self.mechanisms)
        if has_tables and not approximate:
            self._refuse_tables("to_generator_lines", "A general Pauli channel is not a subgroup, so it has no "
                                "basis of lines. Pass approximate=True for first-order lines, at most one per row "
                                "of the table.")
        d = _plain_int(self.dimension)
        if not _is_prime(d):
            raise ValueError(f"to_generator_lines needs a prime dimension, not {d}: a subgroup has a basis "
                             "only when Z_d is a field")
        if has_tables:
            self._tables()
        nd = _plain_int(self.num_detectors)
        arrays = None if has_tables else _generator_line_arrays(
            self.mechanisms, d, nd, nd + _plain_int(self.num_observables))
        if arrays is not None:
            # The same lines, computed in numba. Their entries are Python ints already.
            line_mech, lptr, ltgt, lval, replaced = arrays
            mechs = self.mechanisms
            line_mechanism = line_mech.tolist()
            starts, tgt, val = lptr.tolist(), ltgt.tolist(), lval.tolist()
            with _gc_paused():
                mechanisms = [ErrorMechanism(mechs[i].probability,
                                             [dict(zip(tgt[starts[l]:starts[l + 1]], val[starts[l]:starts[l + 1]]))],
                                             mechs[i].source)
                              for l, i in enumerate(line_mechanism)]
            model = GeneratorLineModel(d, self.num_detectors, self.num_observables, [],
                                       list(self.detector_labels), list(self.observable_labels),
                                       approximate=bool(self.approximate) or replaced,
                                       line_mechanism=line_mechanism)
            model.mechanisms = mechanisms
            return model
        with _gc_paused():
            mechanisms, line_mechanism, replaced = _generator_lines(self.mechanisms, d, nd)
        return GeneratorLineModel(d, self.num_detectors, self.num_observables, mechanisms,
                                  list(self.detector_labels), list(self.observable_labels),
                                  approximate=bool(self.approximate) or replaced, line_mechanism=line_mechanism)

    # ---------------------------------------------------------------- sample
    def _flatten(self):
        """
        Packs the mechanisms into flat arrays for the numba sampler, checking every entry.

        A table mechanism is packed like any other, with its probability
        and its generators in coordinate order, empty ones included.
        `_table_arrays` packs the tables themselves.

        Returns mech_prob (probability of each mechanism), n_gens (number of
        generators of each mechanism), sizes (number of entries of each
        generator), and ent_tgt / ent_val (targets, and coefficients reduced
        mod q, of all entries, generator by generator, in dict order).

        Raises:
            ValueError: If a target or coefficient is not an integer, or a
                target is outside 0 .. num_detectors + num_observables - 1.
        """
        mechs = self.mechanisms
        d = int(self.dimension)
        n_targets = int(self.num_detectors) + int(self.num_observables)
        mech_prob = np.array([m.probability for m in mechs], dtype=np.float64)
        flat = _flat_generators(mechs)
        if flat is not None:
            # Plain ints that fit in int64, converted in C (see _flat_generators).
            n_gens, sizes, ent_tgt, ent_val = flat
            return self._checked_flat(mech_prob, n_gens, sizes, ent_tgt, ent_val, d, n_targets)
        n_gens = np.fromiter((len(m.generators) for m in mechs), dtype=np.int64, count=len(mechs))
        gens = [g for m in mechs for g in m.generators]
        sizes = np.fromiter(map(len, gens), dtype=np.int64, count=len(gens))
        n_ent = int(sizes.sum())
        ent_tgt = ent_val = None
        targets = itertools.chain.from_iterable(gens)
        values = itertools.chain.from_iterable(g.values() for g in gens)
        if set(map(type, targets)) <= {int} and set(map(type, values)) <= {int}:
            # Plain ints: convert in bulk. Anything beyond int64 takes the entry-by-entry path.
            try:
                ent_tgt = np.fromiter(itertools.chain.from_iterable(gens), dtype=np.int64, count=n_ent)
                ent_val = np.fromiter(itertools.chain.from_iterable(g.values() for g in gens), dtype=np.int64,
                                      count=n_ent)
            except OverflowError:
                ent_tgt = None
        if ent_tgt is None:
            ent_tgt = np.empty(n_ent, dtype=np.int64)
            ent_val = np.empty(n_ent, dtype=np.int64)
            k = 0
            for g in gens:
                for t, v in g.items():
                    index = _as_integer(t, "target")
                    if not 0 <= index < n_targets:
                        raise ValueError(self._bad_target_message(t))
                    ent_tgt[k] = index
                    # Reduced in Python first, so coefficients of any size are exact.
                    ent_val[k] = _as_integer(v, "coefficient") % d
                    k += 1
        return self._checked_flat(mech_prob, n_gens, sizes, ent_tgt, ent_val, d, n_targets)

    def _checked_flat(self, mech_prob, n_gens, sizes, ent_tgt, ent_val, d: int, n_targets: int) -> tuple:
        """The arrays of `_flatten`, once every target is checked and the coefficients are reduced mod the dimension q (`d`)."""
        bad = np.flatnonzero((ent_tgt < 0) | (ent_tgt >= n_targets))
        if len(bad):
            raise ValueError(self._bad_target_message(int(ent_tgt[bad[0]])))
        # Coefficients as residues mod q (np.remainder by a positive int64 is never negative).
        np.remainder(ent_val, d, out=ent_val)
        return mech_prob, n_gens, sizes, ent_tgt, ent_val

    def _table_arrays(self):
        """
        Packs the tables of the model for the numba sampler, checking each one.

        Equal tables are packed once, whether or not they are one object, so
        the cost is the rows of the distinct tables plus one step per
        mechanism. Nothing here depends on the size of the dimension.

        Returns:
            tuple or None: None for a model without a table mechanism.
                Otherwise (mech_table, tab_info, tab_keep, tab_alias,
                tab_coef). mech_table[i] is the packed table of mechanism i,
                or -1. Row t of tab_info (int64) is (first slot, number of
                rows, first coefficient, number of coordinates,
                2**32 mod number of rows) of table t. tab_keep (uint64) and
                tab_alias (int64) are the alias tables of
                `PauliTable.alias_table`, one slot per row, with the alias as
                a row of its own table. tab_coef (uint64) holds the
                coefficients row by row.

        Raises:
            ValueError: As `_tables`, or if a table has 2**32 rows or more.
        """
        mechs = self.mechanisms
        if not _any_table(mechs):
            return None
        tabled = [i for i, m in enumerate(mechs) if m.table is not None]
        self._tables()
        packed: dict = {}
        mech_table = np.full(len(mechs), -1, dtype=np.int64)
        for i in tabled:
            mech_table[i] = packed.setdefault(mechs[i].table, len(packed))
        info = np.zeros((len(packed), 5), dtype=np.int64)
        keeps, aliases, coefs = [], [], []
        slot = coef = 0
        for table, t in packed.items():
            rows = table.num_alternatives
            if rows >= 1 << 32:
                raise ValueError(f"the sampler draws a row of a table from 32 random bits, and a table has {rows} rows")
            info[t] = (slot, rows, coef, table.num_coords, (1 << 32) % rows if rows else 0)
            if rows:
                keep, alias = table.alias_table()
                keeps.append(keep)
                aliases.append(alias)
                coefs.append(table.coefficients.reshape(-1))
            slot += rows
            coef += rows * table.num_coords
        tab_keep = np.concatenate(keeps) if keeps else np.zeros(0, dtype=np.uint64)
        tab_alias = np.concatenate(aliases) if aliases else np.zeros(0, dtype=np.int64)
        tab_coef = (np.concatenate(coefs) if coefs else np.zeros(0, dtype=np.int64)).astype(np.uint64)
        return mech_table, info, tab_keep, tab_alias, tab_coef

    def _refuse_sampling(self, method: str) -> None:
        """
        Raises if the model is approximate, for `sample` and `compile_sampler`.

        Raises:
            ValueError: Naming the method and the model it approximates.
        """
        if self.approximate:
            raise ValueError(f"{method} refuses an approximate {type(self).__name__}: its lines are independent, "
                             "while the mechanisms of rank 2 or more they came from fire their lines together and "
                             "a table mechanism applies one row at a time, so the samples would follow another "
                             f"distribution. Sample the model that {self._approximated_by} was called on")

    def _refuse_tables(self, method: str, reason: str) -> None:
        """
        Raises if the model has a table mechanism, for a method that reads subgroup mechanisms only.

        Args:
            method (str): Name of the public method, for the message.
            reason (str): One sentence on why the method cannot read a table.

        Raises:
            ValueError: Naming the method and the first table mechanism.
        """
        for index, mech in enumerate(self.mechanisms):
            if mech.table is not None:
                name = f" ({mech.source})" if mech.source else ""
                raise ValueError(f"{method} does not support table mechanisms, and mechanism {index}{name} is one. "
                                 f"{reason} from_circuit makes a table mechanism (an ERROR[T] line) for every "
                                 "N1 or N2 gate with pauli_probs and every N2 gate with prob_dist.")

    def _tables(self) -> tuple:
        """
        The distinct tables of the model, checked, with the names they are written under.

        Tables are told apart by identity, so two mechanisms share a name
        only when they hold the same `PauliTable` object. The names are
        T0, T1, ... in order of first use.

        Returns:
            tuple[list, dict]: The tables in order, and {id(table): name}.

        Raises:
            ValueError: If a mechanism's table is not a PauliTable or fails
                its `check`, a table mechanism does not have one generator
                per coordinate, or its probability is not the table's total.
        """
        tables: list = []
        names: dict = {}
        for index, mech in enumerate(self.mechanisms):
            table = mech.table
            if table is None:
                continue
            what = f"mechanism {index}" + (f" ({mech.source})" if mech.source else "")
            if id(table) not in names:
                if not isinstance(table, PauliTable):
                    raise ValueError(f"{what} has a table of type {type(table).__name__}, not a PauliTable")
                try:
                    table.check(self.dimension)
                except ValueError as error:
                    raise ValueError(f"{what}: {error}") from None
                names[id(table)] = f"T{len(tables)}"
                tables.append(table)
            if len(mech.generators) != table.num_coords:
                raise ValueError(f"{what} has {len(mech.generators)} generators, but its table has "
                                 f"{table.num_coords} coordinates; a table mechanism has one generator per "
                                 "coordinate, empty ones included")
            if mech.probability != table.probability:
                raise ValueError(f"{what} has probability {mech.probability!r}, but its table sums to "
                                 f"{table.probability!r}; the probability of a table mechanism is the total "
                                 "of its table")
        return tables, names

    def _bad_target_message(self, target) -> str:
        return (f"a generator refers to target {target!r}, but the model has {self.num_detectors} detectors "
                f"and {self.num_observables} observables (targets 0 to "
                f"{int(self.num_detectors) + int(self.num_observables) - 1})")

    def sample(self, shots: int, seed: int | Sequence[int] | np.random.SeedSequence | None = None,
               dtype=np.int64, *, postselect=None, bit_packed: bool = False, fast: bool = False):
        """
        Samples detector and observable values.

        Mechanisms are grouped into bins of similar probability. Within a bin
        the sampler jumps straight to the next candidate firing with a
        geometric skip, and a mechanism whose probability is below the bin's
        maximum keeps each candidate with probability pi / pi_max. Each shot
        only visits the bins that have a candidate in it (found in a bitmap
        of the bins), so the cost grows with the number of firings plus one
        skip per bin per block of shots, not with shots * len(mechanisms) or
        shots * (number of bins).

        Shots are split into fixed blocks of 256, and large jobs spread the
        blocks over several threads (numba's thread count, see
        `_thread_count`). Each block draws from its own xoshiro256**
        generator, started from a state that depends on `seed` and the
        block's index alone (see `_BlockStream`), so a given seed gives the
        same samples whatever the number of threads.

        Targets and coefficients must be integers (Python or NumPy). Every
        target must be a detector or observable of the model, and
        coefficients are reduced mod q, whatever their size.

        A table mechanism fires with the total of its table, in the same
        bins. When it fires, one row of the table is drawn from the table's
        alias table (`PauliTable.alias_table`) and the mechanism adds that
        row's combination of its generators. This is the exact law of the
        channel. The alias table is built once per `PauliTable`, in time
        linear in its rows, and a firing costs two draws and the entries of
        the generators, whatever the number of rows. A model without a
        table mechanism draws the same samples for a seed as it did before
        tables existed.

        Every call checks and packs the whole model before it draws. To
        draw many small batches, use `compile_sampler`, which does that once.

        Every dtype gives the same residues mod q. A narrower dtype
        (np.uint8 holds every residue for q up to 256) stores them in less
        memory, which makes sampling and whatever reads the arrays faster.
        The sampler adds coefficients in int64 and reduces mod q before it
        stores, so no dtype overflows. NumPy arithmetic on unsigned arrays
        wraps around, though. In np.uint8, (0 - 1) % 3 is 255 % 3 = 0, not
        2, so convert to a signed dtype (np.int64, say) before subtracting.

        `postselect` keeps only the shots in which every detector of the
        mask is 0, as in `CompiledDemSampler.sample`: `shots` counts the
        attempted shots, the kept rows are the rows of the call without
        the mask with the discarded ones left out, in order, and the
        number of discarded shots comes last in the result.

        `bit_packed` returns the rows of a model at q = 2 bit-packed, as
        stim's `bit_packed=True` does, with the values of the call without
        it (see `CompiledDemSampler.sample`).

        `fast` draws with the fast walk of `sdim.dem_fast` instead: the same
        law from another random stream, so other rows than the default
        under the same seed, several times faster on large models (see
        `compile_sampler`).

        Args:
            shots (int): Number of samples. With `postselect`, the number
                of attempted shots.
            seed (int, sequence of ints or np.random.SeedSequence, optional):
                Seed for the sampler. Fresh entropy is used if None.
            dtype (optional): Integer dtype of the arrays (anything
                np.dtype reads as one, such as np.uint8, "int32" or int),
                which must hold q - 1, or "auto" for the narrowest of
                uint8, uint16 and uint32 that does. Defaults to np.int64.
            postselect (optional): The detectors that must be 0 in a kept
                shot, as a bool array of length num_detectors or a
                one-dimensional array (or sequence) of distinct detector
                indices. Defaults to None, which keeps every shot.
            bit_packed (bool, optional): Whether to return the rows
                bit-packed: n columns become uint8 rows of ceil(n / 8)
                bytes, with column c in bit c % 8 (least significant
                first) of byte c // 8 and the bits past the last column 0.
                For models at q = 2 only. dtype is still checked but not
                used. Defaults to False.
            fast (bool, optional): Whether to draw with the fast walk.
                Defaults to False.

        Returns:
            tuple[np.ndarray, np.ndarray]: Detector values with shape
                (shots, num_detectors) and observable values with shape
                (shots, num_observables), as residues mod q of the given
                dtype, or with `bit_packed` as uint8 arrays with shapes
                (shots, ceil(num_detectors / 8)) and
                (shots, ceil(num_observables / 8)). With `postselect`, the
                kept shots only, and a third item: the number of discarded
                shots, an int.

        Raises:
            ValueError: If shots is negative, the model is `approximate`
                (sample the model it approximates instead), dtype is not
                "auto" or an integer
                dtype in native byte order, or cannot hold q - 1, the
                dimension is not between 1 and 2**31 - 1, a mechanism probability is
                NaN, a target or coefficient is not an integer, or a
                generator refers to a target outside
                0 .. num_detectors + num_observables - 1, `bit_packed` is
                true and the dimension is not 2, or `postselect` is refused
                as in `CompiledDemSampler.sample`.
        """
        self._refuse_sampling("sample")
        if fast and not _CHAIN_STREAM:
            sampler = CompiledDemSampler(self, seed, dtype, fast=True)
            return sampler.sample(shots, postselect=postselect, bit_packed=bit_packed)
        dtype = _sample_dtype(dtype, self.dimension)
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        if _CHAIN_STREAM:
            if bit_packed:
                _check_bit_packed(self.dimension)
            from ._dem_chain_sampler import sample_model
            return sample_model(self, shots, seed, dtype, postselect, bit_packed)
        if bit_packed:
            _check_bit_packed(self.dimension)
            if postselect is not None:
                det, obs, discarded = self.sample(shots, seed, dtype, postselect=postselect)
                return _bit_packed_rows(det), _bit_packed_rows(obs), discarded
            nd = self.num_detectors
            det = _backend.output_zeros((shots, (nd + 7) // 8), np.uint8)
            obs = _backend.output_zeros((shots, (self.num_observables + 7) // 8), np.uint8)
            if self.mechanisms and shots:
                _draw_blocks(_sampler_arrays(self), _BlockStream(seed), 0, det, obs, bits=nd)
            return det, obs
        if postselect is not None:
            mask = _postselect_indices(postselect, self.num_detectors)
            # Arrays that own their data, so that the kept rows shrink them in place.
            with _backend._without_pool():
                result = self.sample(shots, seed, dtype)
            return _postselected(result, mask)
        nd = self.num_detectors
        det = _backend.output_zeros((shots, nd), dtype)
        obs = _backend.output_zeros((shots, self.num_observables), dtype)
        if not self.mechanisms or shots == 0:
            return det, obs
        _draw_blocks(_sampler_arrays(self), _BlockStream(seed), 0, det, obs)
        return det, obs

    def apply_fired(self, fired, dtype=np.int64):
        """
        Computes the detector and observable values of shots from the mechanisms that fired in them.

        This is the replay of `CompiledDemSampler.sample(shots,
        return_fired=True)` and of `sample_with_fault_count(k, shots,
        return_fired=True)`: for the lists a sampler returned and the
        model it was compiled from, the result is the sampler's rows,
        exactly. Each listed subgroup mechanism adds
        sum_j a_j * generators[j] with its listed coefficients, and each
        listed table mechanism adds
        sum_j table.coefficients[k, j] * generators[j] for its listed row
        k, in plain integer arithmetic mod q.

        The lists need not come from a sampler. Any mechanism of the model
        can be listed, whatever its probability, in any order, and a
        mechanism listed twice in a shot is added twice.

        The cost is one pass over the model, then the generator entries of
        the listed mechanisms, plus one row of num_detectors +
        num_observables values per shot for the result. It does not depend
        on the dimension. Every call reads the whole model again, so this
        form suits one large batch. To replay a few shots at a time, use
        `CompiledDemSampler.apply_fired`, which reads the model once and
        then costs only the entries of the listed mechanisms per call.

        Args:
            fired (FiredMechanisms): The lists, or any sequence (offsets,
                mechanism_index, coefficient_offsets, coefficients) of
                one-dimensional integer arrays in that layout.
            dtype (optional): Integer dtype of the result, or "auto", as
                for `sample`. Defaults to np.int64.

        Returns:
            tuple[np.ndarray, np.ndarray]: Detector values with shape
                (shots, num_detectors) and observable values with shape
                (shots, num_observables), as residues mod q, with shots =
                len(offsets) - 1.

        Raises:
            ValueError: If `fired` is not four one-dimensional integer
                arrays, an offsets array does not start at 0, decreases
                or does not end at the length of the array it indexes, a
                mechanism index is outside the model, a mechanism does
                not have one coefficient per generator (one row for a
                table mechanism), a coefficient is outside 0 .. q - 1 or
                a row is not a row of the table. Also as `sample` for a
                model that cannot be sampled or a bad dtype.
        """
        d = int(self.dimension)

        def load():
            if not 1 <= d <= _MAX_SAMPLE_DIMENSION:
                raise ValueError(f"apply_fired() needs a dimension between 1 and 2**31 - 1, not {d}")
            _, n_gens, sizes, ent_tgt, ent_val = self._flatten()
            tables = self._table_arrays()
            if tables is None:
                mech_table, tab_info, tab_coef = None, _NO_TABLES[0], _NO_TABLES[3]
            else:
                mech_table, tab_info, _, _, tab_coef = tables
            return _replay_arrays(n_gens, sizes, ent_tgt, ent_val, mech_table, tab_info, tab_coef, None)

        return _apply_fired(fired, _sample_dtype(dtype, self.dimension), d, self.num_detectors,
                            self.num_observables, len(self.mechanisms), load)

    def fault_count_distribution(self, *window: int, kmin: int | None = None, kmax: int | None = None):
        """
        The exact distribution of the number K of mechanisms that fire in a shot, on a window of counts.

        Call it as `fault_count_distribution(kmax)` for the counts 0 .. kmax
        or as `fault_count_distribution(kmin, kmax)` for kmin .. kmax, like
        `range`. The mean of K grows with the circuit (thousands for a large
        code), so a window around the mean is the useful form there.

        K counts the mechanisms with 0 < pi < 1 and at least one generator
        entry. A mechanism with pi >= 1 fires in every shot and is handled
        apart: it is not counted. Neither is one with pi <= 0 or without
        entries, which never changes a shot. A counted mechanism that fires
        may draw all its coefficients as 0 and change nothing; it still
        counts.

        The counted mechanisms are split into groups of exactly equal
        probability. A group of n mechanisms with probability p fires
        Binomial(n, p) times, and K is the sum over the groups, so the
        result is the convolution of the group binomials, cut at kmax. Each
        binomial is built from its mode by the ratio of neighbouring terms
        and kept where it is above 1e-300 of the mode. Only non-negative
        terms are added, and neither tail is found as one minus a sum, so
        the results are accurate to about 1e-12 relative, however many
        mechanisms there are and however close to 1 their probabilities.
        Values below about 1e-300 can come out as 0.

        With G groups the time is about G * (kmax + 1) * w, w being the
        width of a group's binomial (about 76 standard deviations, at most
        n + 1), and the memory about kmax. The running distribution is
        also only about 76 standard deviations wide, so the time is
        bounded by about 76**2 * G * (sum of the group variances), linear
        in the number of mechanisms at a fixed noise strength. Measured on
        surface codes the exponent in the number of mechanisms is 1.46 to
        1.84 from d = 21 to 51, where the windows still grow from 38 to 76
        standard deviations as the group means pass 1444, and 1.02 to 1.06
        from d = 101 to 201 on groups scaled to those sizes. A model built
        from a circuit has few distinct probabilities. In the worst case, a
        model whose mechanisms all have different probabilities, G is the
        number of mechanisms and w is 2, which is the cost of the plain
        recursion over the mechanisms.

        Args:
            *window (int): kmax, or kmin and kmax, by position.
            kmin (int, optional): Smallest fault count to report, by
                keyword and together with kmax.
            kmax (int, optional): Largest fault count to report, by keyword.

        Returns:
            FaultCountDistribution: A named tuple (probabilities, below,
                above): P(K = k) for k = kmin .. kmax as a float64 array
                (0 for k above the number of counted mechanisms),
                P(K < kmin) and P(K > kmax).

        Raises:
            TypeError: If kmax is missing, the bounds are given both by
                position and by keyword, or one is not an integer.
            ValueError: If a bound is negative, kmin is above kmax, kmin is
                given by keyword without kmax, or a mechanism probability
                is NaN.
        """
        from .fault_count import _model_distribution
        return _model_distribution(self, window, kmin, kmax)

    def compile_sampler(self, seed: int | Sequence[int] | np.random.SeedSequence | None = None,
                        dtype=np.int64, *, fast: bool = False) -> "CompiledDemSampler":
        """
        Checks and packs the model once, for a sampler that draws many batches from it.

        The sampler's `sample(shots)` returns what `sample` does, without the
        per-call work on the model. Its calls continue one random stream:
        the rows of consecutive calls, put together, are the rows that
        `sample(total, seed, dtype, fast=fast)` returns. The sampler keeps
        its own packed copy of the model, so later changes to the model do
        not reach it.

        With `fast`, the sampler draws with the fast walk of
        `sdim.dem_fast`: the same law, another random stream, so other rows
        than the default under the same seed. It visits each block of 256
        shots mechanism by mechanism, which keeps the rows of the block in
        cache, and is several times faster on large models. Such a sampler
        draws dense or bit-packed rows (`sample`, `iter_sample`, with or
        without `postselect`) and nothing else.

        Args:
            seed (int, sequence of ints or np.random.SeedSequence, optional):
                Seed of the sampler's stream, as for `sample`. Fresh entropy
                is used if None.
            dtype (optional): Integer dtype of the arrays the sampler
                returns, or "auto", as for `sample`. Defaults to np.int64.
            fast (bool, optional): Whether to draw with the fast walk.
                Defaults to False.

        Returns:
            CompiledDemSampler: The sampler.

        Raises:
            ValueError: If the model is `approximate`, dtype is not "auto"
                or an integer dtype in native byte order, or cannot hold
                q - 1, and as `sample` if the model has a mechanism and
                cannot be sampled.
        """
        self._refuse_sampling("compile_sampler")
        if (not fast or _CHAIN_STREAM) and type(seed) is int and 0 <= seed < 1 << 64:
            sampler = _native_compiled_sampler(self, seed, dtype)
            if sampler is not None:
                if fast:
                    sampler._fast = True
                return sampler
        return CompiledDemSampler(self, seed, dtype, fast=fast)

    # -------------------------------------------------------------------- io
    def __str__(self) -> str:
        """
        The model in the format `read_from_file` reads, without the header comments.

        Labels are written as JSON string literals (with every non-ASCII
        character escaped), so any label, including one with line breaks,
        '#' or leading and trailing spaces, reads back exactly. A source is a
        comment: line breaks in it are written as spaces.

        An approximate model (see `approximate`) has an `APPROXIMATE` line
        after the counts. A model that is not approximate has none, so its
        text is what it was before the line existed.

        Each distinct table is written once, as a `TABLE Tk n p:c_1,...,c_n ...`
        line before the first ERROR line, with one `p:c_1,...,c_n` item per
        row. A table mechanism is an `ERROR[Tk] g_1 | ... | g_n` line with
        one generator per coordinate, an empty one written as `0`
        (`read_from_file` also reads a blank between two `|` as empty).
        Probabilities are written by `repr`, so they read back exactly.

        Raises:
            ValueError: If a table mechanism is not consistent with its
                table (see `ErrorMechanism`), or a table fails
                `PauliTable.check`.
        """
        import json     # here, not at import: labels are written as JSON strings
        lines = [f"DIMENSION {self.dimension}",
                 f"DETECTORS {self.num_detectors}",
                 f"OBSERVABLES {self.num_observables}"]
        if self.approximate:
            lines.append("APPROXIMATE")
        for i, label in enumerate(self.detector_labels):
            if label:
                lines.append(f"DETECTOR D{i} {json.dumps(str(label))}")
        for i, label in enumerate(self.observable_labels):
            if label:
                lines.append(f"LOGICAL_OBSERVABLE L{i} {json.dumps(str(label))}")
        # Mechanisms added after the constructor may hold NumPy integers (a uint64 target minus
        # num_detectors is a float under NumPy 1.x).
        _normalize_generators(self.mechanisms)
        nd = _plain_int(self.num_detectors)
        tables, names = self._tables()
        for table in tables:
            rows = [f"{p!r}:{','.join(map(str, row))}"
                    for p, row in zip(table.probabilities.tolist(), table.coefficients.tolist())]
            lines.append(" ".join([f"TABLE {names[id(table)]} {table.num_coords}"] + rows))
        for m in self.mechanisms:
            tag = f" # {' '.join(str(m.source).splitlines())}" if m.source else ""
            if m.table is None:
                gens = " | ".join([" ".join([f"D{t}={v}" if t < nd else f"L{t - nd}={v}"
                                             for t, v in sorted(g.items())]) for g in m.generators])
                lines.append(f"ERROR({float(m.probability)!r}) {gens}{tag}")
            else:
                gens = " | ".join([" ".join([f"D{t}={v}" if t < nd else f"L{t - nd}={v}"
                                             for t, v in sorted(g.items())]) or "0" for g in m.generators])
                lines.append(f"ERROR[{names[id(m.table)]}] {gens}{tag}")
        return "\n".join(lines) + "\n"

    def write_to_file(self, path: str | Path, comment: str = "") -> None:
        """
        Writes the model to a UTF-8 text file with LF line endings, in the format of `str(self)` after a header.

        Args:
            path (str or Path): Output path.
            comment (str, optional): Extra text, written as `#` lines in the header.

        Raises:
            ValueError: If a label has a lone high surrogate right before a
                lone low surrogate (a Python str can hold them). A JSON
                string literal cannot tell them from the one character
                they encode in UTF-16, so the label would not read back.
                Also as `str(self)`, for a model with table mechanisms.
        """
        for label in itertools.chain(self.detector_labels, self.observable_labels):
            if label and _SURROGATE_PAIR.search(str(label)):
                raise ValueError(f"label {label!r} has a lone surrogate pair, which a JSON string literal reads "
                                 "back as one character; it cannot be written")
        header = [
            "# sdim compact qudit detector error model (format: qdem v2)",
            "# ERROR(pi) g_1 | g_2 | ... : with probability pi, add sum_j a_j g_j,",
            "#   a_j i.i.d. uniform on Z_d (identity included); mechanisms are independent.",
            "# Coefficients are residues mod DIMENSION.  Targets Dk are detectors, Lk observables.",
            "# Labels are JSON string literals.",
        ]
        if any(m.table is not None for m in self.mechanisms):
            header += [
                "# TABLE Tk n p:c_1,...,c_n ... : the disjoint alternatives of a general Pauli channel.",
                "# ERROR[Tk] g_1 | ... | g_n : with probability p of a row, add sum_j c_j g_j; a generator",
                "#   written 0 is empty.  With 1 minus the total of the table, add nothing.",
            ]
        if self.approximate:
            header += [
                "# APPROXIMATE : the model is an approximation of another one (lines from to_lines or",
                "#   to_generator_lines that replace table mechanisms or mechanisms of rank 2 or more).",
            ]
        if comment:
            header += ["# " + line for line in comment.splitlines()]
        Path(path).write_text("\n".join(header) + "\n#\n" + str(self), encoding="utf-8", newline="\n")

    @classmethod
    def read_from_file(cls, path: str | Path, check_dimension_prime: bool = True) -> "DetectorErrorModel":
        """
        Reads a model written by `write_to_file`. Numeric fields use ASCII digits.

        Labels are JSON string literals (format v2). A file whose first line
        is the header that format v1 wrote ("... (format: qdem v1)") has its
        labels read verbatim, as v1 wrote them, quotes and backslashes
        included. In any other file, a label that is not a valid JSON string
        literal is read verbatim as well.

        A `TABLE Tk n p:c_1,...,c_n ...` line gives a table with n = 2 or 4
        coordinates, and an `ERROR[Tk] g_1 | ... | g_n` line a mechanism on
        it with exactly n generators. An empty generator is written `0`,
        and a blank one (nothing between two `|`, or after the last) reads
        as empty as well. An `APPROXIMATE` line, with nothing after it,
        marks the model as `approximate`.

        Args:
            path (str or Path): Input path, a UTF-8 text file.
            check_dimension_prime (bool): Raise if DIMENSION is not prime.
                Defaults to True, since the compact model needs Z_q to be a
                field (see `from_circuit`).

        Returns:
            DetectorErrorModel: The model in the file.

        Raises:
            ValueError: If the file is not in the format, DIMENSION is not an
                integer of at least 2 (or not prime), a header line
                (APPROXIMATE included) is repeated, a line refers to a detector or observable outside
                the declared counts, a TABLE line comes after an ERROR line,
                repeats a name or holds a table that fails `PauliTable.check`,
                or an ERROR[Tk] line names an unknown table or does not have
                one generator per coordinate.
        """
        dem = None
        tables: dict = {}
        det_labels: dict = {}
        obs_labels: dict = {}
        mechanisms = []
        seen = set()
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        # Format v1 wrote labels verbatim; its files start with this header line.
        verbatim_labels = bool(lines) and lines[0].lstrip().startswith("#") and _V1_HEADER_TAG in lines[0]
        for number, raw in enumerate(lines, start=1):
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            head = stripped.split()[0]
            if head != "DIMENSION" and dem is None:
                raise ValueError(f"line {number}: DIMENSION must come first")
            if head in ("DETECTOR", "LOGICAL_OBSERVABLE"):
                # The label is the rest of the line, so it may contain '#'.
                parts = stripped.split(maxsplit=2)
                prefix, labels = ("D", det_labels) if head == "DETECTOR" else ("L", obs_labels)
                if (len(parts) < 2 or not parts[1].startswith(prefix) or not parts[1].isascii()
                        or not parts[1][1:].isdigit()):
                    raise ValueError(f"line {number}: expected {head} {prefix}<index> <label>")
                if len(parts) < 3:
                    label = ""
                else:
                    label = parts[2] if verbatim_labels else _read_label(parts[2])
                labels[int(parts[1][1:])] = label
                continue
            line, _, source = raw.partition("#")
            line, source = line.strip(), source.strip()
            if head in ("DIMENSION", "DETECTORS", "OBSERVABLES"):
                if head in seen:
                    raise ValueError(f"line {number}: {head} is given twice")
                seen.add(head)
                fields = line.split()
                value = int(fields[1]) if len(fields) == 2 and fields[1].isascii() and fields[1].isdigit() else None
                if head == "DIMENSION":
                    if value is None or value < 2:
                        raise ValueError(f"line {number}: DIMENSION must be an integer of at least 2, not "
                                         f"{' '.join(fields[1:])!r}")
                    if check_dimension_prime and not _is_prime(value):
                        raise ValueError(f"line {number}: DIMENSION {value} is not prime; compact qudit DEMs "
                                         "require a prime dimension (Z_d must be a field)")
                    dem = cls(value)
                elif value is None:
                    raise ValueError(f"line {number}: {head} must be a non-negative integer, not "
                                     f"{' '.join(fields[1:])!r}")
                elif head == "DETECTORS":
                    dem.num_detectors = value
                else:
                    dem.num_observables = value
            elif head == "APPROXIMATE":
                if line != "APPROXIMATE":
                    raise ValueError(f"line {number}: expected APPROXIMATE with nothing after it, not {line!r}")
                if head in seen:
                    raise ValueError(f"line {number}: {head} is given twice")
                seen.add(head)
                dem.approximate = True
            elif head == "TABLE":
                fields = line.split()
                if (len(fields) < 3 or fields[1][:1] != "T" or not fields[1][1:].isascii()
                        or not fields[1][1:].isdigit() or not fields[2].isascii() or not fields[2].isdigit()):
                    raise ValueError(f"line {number}: expected TABLE T<index> <coordinates> <probability>:"
                                     f"<c_1>,...,<c_n> ..., not {line!r}")
                if fields[1] in tables:
                    raise ValueError(f"line {number}: table {fields[1]} is given twice")
                if mechanisms:
                    raise ValueError(f"line {number}: TABLE lines must come before the first ERROR line")
                if fields[2] not in ("2", "4"):
                    raise ValueError(f"line {number}: table {fields[1]} has {fields[2][:20]} coordinates; a table "
                                     "has 2 (one qudit) or 4 (two qudits)")
                width = int(fields[2])
                rows, row_probs = [], []
                for item in fields[3:]:
                    prob_text, _, coeff_text = item.partition(":")
                    coeffs = coeff_text.split(",")
                    try:
                        row_probs.append(_read_probability(prob_text))
                    except ValueError:
                        coeffs = ()
                    if len(coeffs) != width or not all(c.isascii() and c.isdigit() for c in coeffs):
                        raise ValueError(f"line {number}: bad table row {item[:80]!r}; expected <probability>:"
                                         f"<c_1>,...,<c_{width}> with coefficients written as residues")
                    rows.append([int(c) for c in coeffs])
                try:
                    if rows and max(map(max, rows)) >= dem.dimension:
                        # Before NumPy sees it: a coefficient may not fit in int64.
                        raise ValueError(f"a coefficient is outside 0 .. {dem.dimension - 1}")
                    table = PauliTable(width, rows, row_probs)
                    table.check(dem.dimension)
                except ValueError as error:
                    raise ValueError(f"line {number}: table {fields[1]}: {error}") from None
                tables[fields[1]] = table
            elif head.startswith("ERROR(") or head.startswith("ERROR["):
                if head[5] == "(":
                    table = None
                    prob_text, closed, rest = line[len("ERROR("):].partition(")")
                    try:
                        probability = _read_probability(prob_text) if closed else None
                    except ValueError:
                        probability = None
                    if probability is None:
                        raise ValueError(f"line {number}: expected ERROR(<probability>), not {line!r}")
                    if not 0.0 <= probability <= 1.0:
                        raise ValueError(f"line {number}: probability {probability} is not in [0, 1]")
                    chunks = rest.split("|")
                else:
                    name, closed, rest = line[len("ERROR["):].partition("]")
                    table = tables.get(name) if closed else None
                    if table is None:
                        raise ValueError(f"line {number}: expected ERROR[<table>] with a table from an earlier "
                                         f"TABLE line, not {line!r}")
                    probability = table.probability
                    # One generator per coordinate, so the empty ones are kept. They are written 0.
                    chunks = ["" if chunk.strip() == "0" else chunk for chunk in rest.split("|")]
                    if len(chunks) != table.num_coords:
                        raise ValueError(f"line {number}: table {name} has {table.num_coords} coordinates, but "
                                         f"the line has {len(chunks)} generators")
                gens = []
                for chunk in chunks:
                    gen = {}
                    for item in chunk.split():
                        name, _, value = item.partition("=")
                        if (name[:1] not in ("D", "L") or not name[1:].isascii() or not name[1:].isdigit()
                                or not value.lstrip("-").isascii() or not value.lstrip("-").isdigit()):
                            raise ValueError(f"line {number}: bad target {item!r}")
                        idx = int(name[1:])
                        limit = dem.num_detectors if name[0] == "D" else dem.num_observables
                        if idx >= limit:
                            raise ValueError(f"line {number}: {name} is out of range")
                        t = idx if name[0] == "D" else dem.num_detectors + idx
                        gen[t] = (gen.get(t, 0) + int(value)) % dem.dimension
                    gen = {t: v for t, v in gen.items() if v}
                    if gen or table is not None:
                        gens.append(gen)
                mechanisms.append(ErrorMechanism(probability, gens, source, table))
            else:
                raise ValueError(f"line {number}: unrecognized DEM line: {raw}")
        if dem is None:
            raise ValueError("no DIMENSION line")
        for name, labels, count in (("D", det_labels, dem.num_detectors), ("L", obs_labels, dem.num_observables)):
            if labels and max(labels) >= count:
                raise ValueError(f"a label is given for {name}{max(labels)}, but the model has only {count} "
                                 + ("detectors" if name == "D" else "observables"))
        dem.mechanisms = [m for m in mechanisms if m.generators]
        dem.detector_labels = [det_labels.get(i, "") for i in range(dem.num_detectors)]
        dem.observable_labels = [obs_labels.get(i, "") for i in range(dem.num_observables)]
        return dem


class FiredMechanisms(NamedTuple):
    """
    The mechanisms that fired in each shot of a batch, and what each of them drew.

    This is a list of lists in compressed (CSR) form. The mechanisms of
    shot s are `mechanism_index[offsets[s]:offsets[s + 1]]`, indices into
    `DetectorErrorModel.mechanisms`. The samplers list them in increasing
    order, each at most once in a shot. Entry e of `mechanism_index` owns
    `coefficients[coefficient_offsets[e]:coefficient_offsets[e + 1]]`:

    - for a subgroup mechanism, the drawn coefficient a_j of every
      generator, in the order of `ErrorMechanism.generators`, zeros
      included, so it has `rank` numbers and added
      sum_j a_j * generators[j] to the shot.
    - for a table mechanism, one number: the row k of its `PauliTable`
      that was drawn, so it added
      sum_j table.coefficients[k, j] * generators[j].

    A mechanism that fired can still have changed nothing: all its
    coefficients can be 0, and a row of a table can combine to zero. A
    mechanism with probability 1 or more fires in every shot and is in
    every list. A mechanism without any generator entry never changes a
    shot, the samplers draw nothing for it, and it is in no list.

    The size is one number per shot, two per fired mechanism and one per
    drawn coefficient. It does not depend on the dimension or on the
    number of detectors. `DetectorErrorModel.apply_fired` turns the lists
    back into detector and observable values.

    Attributes:
        offsets (np.ndarray): int64 array of length shots + 1, starting at 0.
        mechanism_index (np.ndarray): int64 array, one entry per fired mechanism.
        coefficient_offsets (np.ndarray): int64 array of length
            len(mechanism_index) + 1, starting at 0.
        coefficients (np.ndarray): int64 array of the drawn coefficients
            and table rows.
    """

    offsets: np.ndarray
    mechanism_index: np.ndarray
    coefficient_offsets: np.ndarray
    coefficients: np.ndarray

    @property
    def num_shots(self) -> int:
        """Number of shots the lists cover."""
        return len(self.offsets) - 1


def _no_fired(shots: int) -> FiredMechanisms:
    """The fired lists of `shots` shots in which nothing fired."""
    return FiredMechanisms(np.zeros(shots + 1, dtype=np.int64), np.zeros(0, dtype=np.int64),
                           np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64))


def _fired_rows(fired: FiredMechanisms, lo: int, hi: int) -> FiredMechanisms:
    """The lists of shots lo .. hi - 1 of `fired`, as copies with offsets that start at 0."""
    a, b = int(fired.offsets[lo]), int(fired.offsets[hi])
    ca, cb = int(fired.coefficient_offsets[a]), int(fired.coefficient_offsets[b])
    return FiredMechanisms(fired.offsets[lo:hi + 1] - a, fired.mechanism_index[a:b].copy(),
                           fired.coefficient_offsets[a:b + 1] - ca, fired.coefficients[ca:cb].copy())


def _join_fired(parts: list) -> FiredMechanisms:
    """The lists of several batches of shots, one batch after the other."""
    if len(parts) == 1:
        return parts[0]
    if not parts:
        return _no_fired(0)
    n_fired = np.cumsum([0] + [len(f.mechanism_index) for f in parts])
    n_coef = np.cumsum([0] + [len(f.coefficients) for f in parts])
    offsets = np.concatenate([parts[0].offsets[:1]] + [f.offsets[1:] + n for f, n in zip(parts, n_fired)])
    coefficient_offsets = np.concatenate(
        [parts[0].coefficient_offsets[:1]] + [f.coefficient_offsets[1:] + n for f, n in zip(parts, n_coef)])
    return FiredMechanisms(offsets, np.concatenate([f.mechanism_index for f in parts]), coefficient_offsets,
                           np.concatenate([f.coefficients for f in parts]))


def _fired_from_counts(counts, mechanism_index, coefficients, num_coefficients) -> FiredMechanisms:
    """
    Fired lists from the number of fired mechanisms of each shot and the flat arrays behind them.

    num_coefficients[m] is how many numbers mechanism m draws (its rank,
    or 1 for a table mechanism), which gives the coefficient offsets.
    """
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    coefficient_offsets = np.zeros(len(mechanism_index) + 1, dtype=np.int64)
    np.cumsum(num_coefficients[mechanism_index], out=coefficient_offsets[1:])
    return FiredMechanisms(offsets, mechanism_index, coefficient_offsets, coefficients)


class SparseDetectors(NamedTuple):
    """
    The non-zero detector values of each shot of a batch, in compressed (CSR) form.

    The non-zero detectors of shot s are
    `detector_index[offsets[s]:offsets[s + 1]]`, in strictly increasing
    order, and `value[offsets[s]:offsets[s + 1]]` holds their values,
    residues in 1 .. q - 1. A detector that is not listed is 0 in that
    shot. `CompiledDemSampler.sample_sparse` returns this form, and its
    shots are the non-zero entries of the rows `CompiledDemSampler.sample`
    returns for the same stream. The size is one number per shot and two
    per non-zero detector, whatever the number of detectors.

    Attributes:
        offsets (np.ndarray): int64 array of length shots + 1, starting at 0.
        detector_index (np.ndarray): int64 array, one entry per non-zero
            detector of a shot.
        value (np.ndarray): The values of those detectors, in the dtype of
            the sampler that drew them.
    """

    offsets: np.ndarray
    detector_index: np.ndarray
    value: np.ndarray

    @property
    def num_shots(self) -> int:
        """Number of shots the rows cover."""
        return len(self.offsets) - 1

    def to_dense(self, num_detectors: int) -> np.ndarray:
        """
        The dense detector rows, as `CompiledDemSampler.sample` returns them.

        Args:
            num_detectors (int): Number of detectors, the width of a row.

        Returns:
            np.ndarray: Array of shape (num_shots, num_detectors) of the
                dtype of `value`, 0 where a detector is not listed.

        Raises:
            ValueError: If num_detectors is negative or a listed detector is
                not below it.
        """
        num_detectors = operator.index(num_detectors)
        if num_detectors < 0:
            raise ValueError(f"num_detectors must be non-negative, not {num_detectors}")
        if len(self.detector_index) and int(self.detector_index.max()) >= num_detectors:
            raise ValueError(f"detector {int(self.detector_index.max())} does not fit in rows of "
                             f"{num_detectors} detectors")
        det = np.zeros((self.num_shots, num_detectors), dtype=self.value.dtype)
        _densify(self, det)
        return det


def _no_sparse(shots: int, dtype) -> SparseDetectors:
    """The sparse rows of `shots` shots in which every detector is 0."""
    return SparseDetectors(np.zeros(shots + 1, dtype=np.int64), np.zeros(0, dtype=np.int64),
                           np.zeros(0, dtype=dtype))


def _sparse_from_counts(counts, detector_index, value) -> SparseDetectors:
    """Sparse rows from the number of non-zero detectors of each shot and the flat arrays behind them."""
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return SparseDetectors(offsets, detector_index, value)


def _sparse_rows(sparse: SparseDetectors, lo: int, hi: int) -> SparseDetectors:
    """The rows of shots lo .. hi - 1 of `sparse`, with offsets that start at 0 and views of its other arrays."""
    a, b = int(sparse.offsets[lo]), int(sparse.offsets[hi])
    return SparseDetectors(sparse.offsets[lo:hi + 1] - a, sparse.detector_index[a:b], sparse.value[a:b])


def _join_sparse(parts: list, dtype) -> SparseDetectors:
    """
    The rows of several batches of shots, one batch after the other, in new arrays.

    The parts may be views of the samplers' buffers, which hold room to
    spare. This is the one copy of the rows, and the result owns its data.
    """
    if not parts:
        return _no_sparse(0, dtype)
    n_entries = np.cumsum([0] + [len(p.detector_index) for p in parts])
    offsets = np.concatenate([parts[0].offsets[:1]] + [p.offsets[1:] + n for p, n in zip(parts, n_entries)])
    return SparseDetectors(offsets, np.concatenate([p.detector_index for p in parts]),
                           np.concatenate([p.value for p in parts]))


def _kept_sparse(sparse: SparseDetectors, keep) -> SparseDetectors:
    """The rows of the shots s with keep[s], in order."""
    counts = np.diff(sparse.offsets)
    entry_keep = np.repeat(keep, counts)
    offsets = np.zeros(int(np.count_nonzero(keep)) + 1, dtype=np.int64)
    np.cumsum(counts[keep], out=offsets[1:])
    return SparseDetectors(offsets, sparse.detector_index[entry_keep], sparse.value[entry_keep])


def _densify(sparse: SparseDetectors, det) -> None:
    """Writes the listed values of `sparse` into det, a zero array with one row per shot."""
    # Small leftover sampler blocks are cheaper to scatter with NumPy. Large batches avoid
    # allocating an int64 row number per entry, as well as arange and diff per shot.
    if sparse.num_shots >= 1024:
        from ._backend import _native
        native = _native()
        offsets, cols, values = sparse
        if (native is not None and type(det) is np.ndarray and det.dtype in (np.uint8, np.uint16, np.uint32, np.int64)
                and all(type(a) is np.ndarray and a.ndim == 1 for a in (offsets, cols, values))
                and offsets.dtype == cols.dtype == np.int64 and values.dtype == det.dtype
                and all(a.flags.c_contiguous and a.flags.aligned for a in (det, offsets, cols, values))
                and len(cols) == len(values) and offsets[0] == 0 and offsets[-1] == len(cols)):
            native.scatter_rows(offsets, cols, values, det)
            return
    rows = np.repeat(np.arange(sparse.num_shots, dtype=np.int64), np.diff(sparse.offsets))
    det[rows, sparse.detector_index] = sparse.value


def _sparsify(det) -> SparseDetectors:
    """The sparse rows of dense detector rows. This reads every entry of det."""
    rows, cols = np.nonzero(det)
    counts = np.bincount(rows, minlength=det.shape[0]).astype(np.int64)
    return _sparse_from_counts(counts, cols.astype(np.int64), det[rows, cols])


_BYTE_POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


@_kernel
def _packed_nonzeros(rows):
    """CSR offsets and columns of little-endian packed rows (their padding bits are zero)."""
    offsets = np.zeros(rows.shape[0] + 1, dtype=np.int64)
    for r in range(rows.shape[0]):
        count = 0
        for b in rows[r]:
            count += int(_BYTE_POPCOUNT[b])
        offsets[r + 1] = offsets[r] + count
    columns = np.empty(offsets[-1], dtype=np.int64)
    for r in range(rows.shape[0]):
        i = offsets[r]
        for j in range(rows.shape[1]):
            bits = int(rows[r, j])
            col = 8 * j
            while bits:
                if bits & 1:
                    columns[i] = col
                    i += 1
                bits >>= 1
                col += 1
    return offsets, columns


def _unpacked_rows(rows, n: int) -> np.ndarray:
    """The first n columns of bit-packed rows (see _bit_packed_rows), one uint8 per value."""
    return np.unpackbits(rows, axis=1, count=n, bitorder="little")



def _postselect_indices(postselect, num_detectors: int) -> np.ndarray:
    """
    Reads a post-selection mask as the sorted int64 indices of the detectors it names.

    An integer array is always read as detector indices, never as a mask
    of 0s and 1s, which must be a bool array.

    Args:
        postselect: A bool array of length num_detectors, True for every
            detector that must be 0 in a kept shot, or a one-dimensional
            array (or sequence) of distinct detector indices.
        num_detectors (int): Number of detectors of the model.

    Returns:
        np.ndarray: The detector indices, sorted, as int64.

    Raises:
        ValueError: If the mask is not one-dimensional, is neither bool nor
            integer, is a bool mask whose length is not num_detectors, or
            holds an index outside 0 .. num_detectors - 1 or an index twice.
    """
    mask = np.asarray(postselect)
    if mask.ndim != 1:
        raise ValueError(f"postselect must be a one-dimensional bool mask or array of detector indices, "
                         f"not an array of shape {mask.shape}")
    if mask.dtype == np.bool_:
        if len(mask) != num_detectors:
            raise ValueError(f"a bool postselect mask needs one entry per detector ({num_detectors}), "
                             f"not {len(mask)}")
        return np.flatnonzero(mask).astype(np.int64)
    if len(mask) == 0:
        return np.zeros(0, dtype=np.int64)
    if mask.dtype.kind not in "iu":
        raise ValueError(f"postselect must be a bool mask or an array of integer detector indices, "
                         f"not an array of dtype {mask.dtype}")
    bad = mask[(mask < 0) | (mask >= num_detectors)]
    if len(bad):
        raise ValueError(f"postselect index {int(bad[0])} is not a detector: the model has detectors "
                         f"0 .. {num_detectors - 1}")
    indices = np.unique(mask.astype(np.int64))
    if len(indices) != len(mask):
        counts = np.bincount(mask.astype(np.int64))
        hint = ""
        if len(mask) == num_detectors and len(indices) <= 2 and indices[-1] <= 1:
            hint = (". Integer postselect values are detector indices, so a mask of 0s and 1s must be "
                    "a bool array")
        raise ValueError(f"postselect index {int(np.argmax(counts))} appears more than once{hint}")
    return indices


# Above this many masked entries in a call (rows times masked detectors), the rows are checked on several threads.
_POSTSELECT_PARALLEL_READS = 1 << 21


@_kernel(nogil=True)
def _postselect_check(det, mask, lo, hi, keep):
    """
    Sets keep[s] for the rows s = lo .. hi - 1 of det: True when every detector in `mask` is 0.

    A row is read detector by detector and stops at the first non-zero
    one, so a discarded row costs the masked detectors up to that one.
    """
    for s in range(lo, hi):
        ok = True
        for j in range(mask.shape[0]):
            if det[s, mask[j]] != 0:
                ok = False
                break
        keep[s] = ok


@_kernel(nogil=True)
def _compact_rows(det, obs, keep) -> int:
    """
    Moves the rows s of det and obs with keep[s] to the front, in order, and returns how many there are.

    A kept row moves only after an earlier row was dropped, so the rows
    before the first dropped one are not touched.
    """
    kept = 0
    for s in range(det.shape[0]):
        if keep[s]:
            if kept != s:
                for j in range(det.shape[1]):
                    det[kept, j] = det[s, j]
                for j in range(obs.shape[1]):
                    obs[kept, j] = obs[s, j]
            kept += 1
    return kept


def _postselect(det, obs, mask) -> tuple:
    """
    Drops the rows of det and obs in which a detector of `mask` is non-zero, in place.

    This is the one place that decides which shots are kept. det and obs
    are fresh C-contiguous arrays of the caller's, which this function may
    overwrite. The check reads the masked detectors of each row and stops
    at the first non-zero one. A large call checks its rows on several
    threads (`_thread_count`). The kept rows then move to the front in one
    pass, and both arrays shrink in place to the kept rows
    (`np.ndarray.resize`), so the call never holds a second copy of them.
    An array that does not own its data cannot shrink: then the kept rows
    are copied out when fewer than half are kept, and otherwise returned
    as the first rows of the array.

    Returns:
        tuple: (det, obs, keep), with keep the bool array of the rows kept,
            or None if every row was kept.
    """
    shots = det.shape[0]
    if len(mask) == 0 or shots == 0:
        return det, obs, None
    keep = np.empty(shots, dtype=np.bool_)
    n_threads = _thread_count() if shots * len(mask) > _POSTSELECT_PARALLEL_READS else 1
    n_tasks = min(shots, n_threads * _SAMPLE_TASKS_PER_THREAD) if n_threads > 1 else 1
    bounds = [shots * i // n_tasks for i in range(n_tasks + 1)]

    def task(i):
        _postselect_check(det, mask, bounds[i], bounds[i + 1], keep)

    _run_tasks(task, n_tasks, n_threads)
    kept = _compact_rows(det, obs, keep)
    if kept == shots:
        return det, obs, None
    if det.flags.owndata and obs.flags.owndata and det.flags.c_contiguous and obs.flags.c_contiguous:
        # The samplers allocate both arrays for this call and no view of them exists yet, so they
        # can shrink in place. Only the trailing rows, which hold discarded or moved shots, are cut.
        det.resize((kept, det.shape[1]), refcheck=False)
        obs.resize((kept, obs.shape[1]), refcheck=False)
        return det, obs, keep
    if 2 * kept < shots:
        return det[:kept].copy(), obs[:kept].copy(), keep
    return det[:kept], obs[:kept], keep


def _kept_fired(fired: FiredMechanisms, keep) -> FiredMechanisms:
    """The fired lists of the shots s with keep[s], in order."""
    counts = np.diff(fired.offsets)
    entry_keep = np.repeat(keep, counts)
    num_coefficients = np.diff(fired.coefficient_offsets)
    offsets = np.zeros(int(np.count_nonzero(keep)) + 1, dtype=np.int64)
    np.cumsum(counts[keep], out=offsets[1:])
    kept_num_coefficients = num_coefficients[entry_keep]
    coefficient_offsets = np.zeros(len(kept_num_coefficients) + 1, dtype=np.int64)
    np.cumsum(kept_num_coefficients, out=coefficient_offsets[1:])
    return FiredMechanisms(offsets, fired.mechanism_index[entry_keep], coefficient_offsets,
                           fired.coefficients[np.repeat(entry_keep, num_coefficients)])


def _postselected(result: tuple, mask) -> tuple:
    """
    (det, obs, discarded), or (det, obs, fired, discarded), from the full result of a sampling call.

    `result` is (det, obs) or (det, obs, fired) for all the attempted
    shots. Only the kept shots stay, in order.
    """
    det, obs, keep = _postselect(result[0], result[1], mask)
    discarded = 0 if keep is None else len(keep) - det.shape[0]
    if len(result) == 2:
        return det, obs, discarded
    fired = result[2] if keep is None else _kept_fired(result[2], keep)
    return det, obs, fired, discarded


@_kernel(nogil=True)
def _postselect_sparse_check(offsets, detector_index, masked, keep):
    """
    Sets keep[s] for every shot s of sparse rows: True when no listed detector of the shot is masked.

    masked is a bool array indexed by detector. A shot reads its listed
    (non-zero) detectors in order and stops at the first masked one, so it
    costs at most its non-zero count, whatever the number of detectors.
    """
    for s in range(offsets.shape[0] - 1):
        ok = True
        for e in range(offsets[s], offsets[s + 1]):
            if masked[detector_index[e]]:
                ok = False
                break
        keep[s] = ok


def _postselected_sparse(result: tuple, masked) -> tuple:
    """
    (sparse, obs, discarded), or (sparse, obs, fired, discarded), from the full result of a sparse call.

    `result` is (sparse, obs) or (sparse, obs, fired) for all the attempted
    shots, and masked is a bool array indexed by detector, or None for an
    empty mask. Only the kept shots stay, in order.
    """
    sparse, obs = result[0], result[1]
    keep = None
    if masked is not None and sparse.num_shots:
        keep = np.empty(sparse.num_shots, dtype=np.bool_)
        _postselect_sparse_check(sparse.offsets, sparse.detector_index, masked, keep)
        if keep.all():
            keep = None
    if keep is None:
        return result + (0,)
    discarded = len(keep) - int(np.count_nonzero(keep))
    kept = (_kept_sparse(sparse, keep), obs[keep])
    if len(result) == 3:
        kept += (_kept_fired(result[2], keep),)
    return kept + (discarded,)


class _Undrawn(NamedTuple):
    """
    A block of which a sampler has returned the first `used` rows, drawn only up to them.

    `CompiledDemSampler._kept` draws the whole block again, the same rows, when a call needs more, and
    keeps it as the call that drew the first rows would have: bit-packed if `packed` (the number of
    detectors) is not None.
    """

    block: int
    used: int
    packed: int | None


# A `sample` call that ends within this many rows of a new block draws only those rows (`_Undrawn`).
_PARTIAL_ROWS = 32


class _Rest(NamedTuple):
    """
    The last block a sampler drew, while the calls have returned only its first `used` rows.

    The detector rows are kept in the form of the call that drew the
    block: dense rows (`det`) from `sample` and the fired calls, sparse
    rows (`sparse`) from `sample_sparse`, bit-packed rows of `det` and
    `obs` from `sample(..., bit_packed=True)`, with `packed` the number of
    detectors. A call of another kind converts the rows it takes: sparse to
    dense costs their non-zero entries, and dense to sparse, packing and
    unpacking read their dense rows, at most one block per call.
    """

    det: np.ndarray | None
    sparse: SparseDetectors | None
    obs: np.ndarray
    used: int
    packed: int | None = None

    @property
    def size(self) -> int:
        """The number of rows of the block."""
        return self.obs.shape[0]

    def advanced(self, n: int):
        """The rest after n more rows were returned, or None when the block is used up."""
        used = self.used + n
        return self._replace(used=used) if used < self.obs.shape[0] else None

    def take_dense(self, det, obs) -> None:
        """Writes the next len(det) rows into det and obs, arrays of that many rows."""
        lo, hi = self.used, self.used + det.shape[0]
        if self.packed is not None:
            obs[:] = _unpacked_rows(self.obs[lo:hi], obs.shape[1])
            det[:] = _unpacked_rows(self.det[lo:hi], det.shape[1])
            return
        obs[:] = self.obs[lo:hi]
        if self.det is not None:
            det[:] = self.det[lo:hi]
        else:
            det[:] = 0
            _densify(_sparse_rows(self.sparse, lo, hi), det)

    def take_bit_packed(self, det, obs) -> None:
        """Writes the next len(det) rows into det and obs, bit-packed zero arrays of that many rows."""
        lo, hi = self.used, self.used + det.shape[0]
        if self.packed is not None:
            obs[:] = self.obs[lo:hi]
            det[:] = self.det[lo:hi]
            return
        obs[:] = _bit_packed_rows(self.obs[lo:hi])
        if self.det is not None:
            det[:] = _bit_packed_rows(self.det[lo:hi])
        else:
            # Eight columns per byte of det cover the detectors, and the extra columns stay 0.
            dense = np.zeros((hi - lo, 8 * det.shape[1]), dtype=np.uint8)
            _densify(_sparse_rows(self.sparse, lo, hi), dense)
            det[:] = _bit_packed_rows(dense)

    def take_sparse(self, n: int, obs) -> SparseDetectors:
        """The next n rows as sparse rows, with their observables written into obs."""
        lo, hi = self.used, self.used + n
        if self.packed is not None:
            obs[:] = _unpacked_rows(self.obs[lo:hi], obs.shape[1])
            offsets, cols = _packed_nonzeros(self.det[lo:hi])
            return SparseDetectors(offsets, cols, np.ones(len(cols), dtype=obs.dtype))
        obs[:] = self.obs[lo:hi]
        if self.sparse is not None:
            return _sparse_rows(self.sparse, lo, hi)
        return _sparsify(self.det[lo:hi])


class _ScratchRows:
    """
    The scratch rows of `_sample_chunks_sparse`, one per thread that draws, reused from call to call.

    A row is (acc, marks, touched, spare, dirty): acc holds num_detectors
    entries in the narrowest dtype that holds q - 1 (1 to 4 bytes), marks
    is a uint64 bitmap of one bit per detector, touched and spare are
    int32 arrays of num_detectors + 1 entries (detector indices are below
    2**31), of which a shot uses only as many as it touches, and dirty is
    one int64. So a row is 8 bytes and 1 bit per detector plus acc.
    A task takes a row for the time it runs and gives it back, so there are
    never more rows than threads that drew at once.
    """

    def __init__(self, num_detectors: int, dimension):
        self._num_detectors = num_detectors
        self._acc_dtype = _sample_dtype("auto", dimension)
        self._free = []
        self._lock = threading.Lock()
        self.count = 0
        # Non-zero detectors per shot in the last draw, which sizes the buffers of the next one.
        self.nonzero_rate = 0.0

    def take(self) -> tuple:
        with self._lock:
            if self._free:
                return self._free.pop()
            self.count += 1
        n = self._num_detectors
        # touched has one entry more than there are detectors: an addition writes its detector
        # one past the end of the list before the list grows, also when every detector is listed.
        return (np.zeros(n, dtype=self._acc_dtype), np.zeros((n + 63) // 64, dtype=np.uint64),
                np.zeros(n + 1, dtype=np.int32), np.zeros(n + 1, dtype=np.int32), np.zeros(1, dtype=np.int64))

    def give(self, row: tuple) -> None:
        with self._lock:
            self._free.append(row)

    @property
    def nbytes(self) -> int:
        """Bytes held by the scratch rows made so far."""
        n = self._num_detectors
        return self.count * ((8 + self._acc_dtype.itemsize) * n + 8 * ((n + 63) // 64) + 16)


def _chunk_arguments(shots, chunk_size) -> tuple:
    """Checks the shots and chunk size of an iterator form of a sampling call."""
    shots = operator.index(shots)
    chunk_size = operator.index(chunk_size)
    if shots < 0:
        raise ValueError(f"cannot draw {shots} shots")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, not {chunk_size}")
    return shots, chunk_size


def _chunks(draw, shots: int, chunk_size: int):
    """Yields draw(n) for consecutive chunks of n = min(chunk_size, shots left) shots."""
    for lo in range(0, shots, chunk_size):
        yield draw(min(chunk_size, shots - lo))


class CompiledDemSampler:
    """
    Draws batches of detector and observable values from a `DetectorErrorModel`.

    Made by `DetectorErrorModel.compile_sampler`, which checks the model and
    packs it into the sampler's arrays once, so each `sample` call only
    draws. The arrays are a copy: later changes to the model do not reach
    the sampler.

    The shots come in blocks of 256, block c drawn from a xoshiro256**
    state that depends on the seed and c alone (see `_BlockStream`), so
    consecutive calls continue one stream: their rows, put together, are
    the rows of `DetectorErrorModel.sample(total, seed)`, however the shots
    are split between the calls and whatever the number of threads. No two
    of the first 2**62 blocks (2**70 shots) start from the same state, so
    the stream does not repeat. Samplers with different seeds share no
    block state unless the gammas that `_stream_key` takes from their
    seeds' SeedSequence pools agree: about one pair of seeds in 2**63,
    besides seeds that SeedSequence does not tell apart, such as 5 and
    [5, 0], or child i of `np.random.SeedSequence(5).spawn` and
    [5, 0, 0, 0, i]. A call that raises leaves the stream where it was,
    or, if an interrupt (Ctrl-C) comes just as it returns, skips the
    call's rows: no row is ever returned twice.

    A call that ends inside a block draws the whole block and keeps the
    rows it does not return for the next call, so between calls a sampler
    holds up to one block: 256 rows of the model's detectors and
    observables. A `sample` call that ends within the first 32 rows of a
    new block draws only those rows, and the next call that needs the
    block draws it whole again (the same rows). Calls from several threads take turns. A sampler cannot
    be copied or pickled (copy.copy, copy.deepcopy and pickle raise
    TypeError), since a copy would return the same rows as the original.
    To sample in several threads or processes at once, compile one sampler
    for each, with its own seed; `np.random.SeedSequence(seed).spawn(n)`
    gives n seeds.

    Args:
        dem (DetectorErrorModel): The model to sample.
        seed (int, sequence of ints or np.random.SeedSequence, optional):
            Seed of the stream, as for `DetectorErrorModel.sample`. Fresh
            entropy is used if None.
        dtype (optional): Integer dtype of the arrays `sample` returns, or
            "auto", as for `DetectorErrorModel.sample`. Defaults to np.int64.

    Attributes:
        num_detectors (int): Number of detectors of the model (read-only).
        num_observables (int): Number of logical observables of the model (read-only).
        dtype (np.dtype): Dtype of the arrays `sample` returns (read-only).

    Raises:
        ValueError: As `DetectorErrorModel.compile_sampler`.
    """

    # Whether the class draws with the chain walk (`sdim._dem_chain_sampler.ChainDemSampler` does).
    _on_chain = False

    def __init__(self, dem: DetectorErrorModel, seed: int | Sequence[int] | np.random.SeedSequence | None = None,
                 dtype=np.int64, *, fast: bool = False):
        if _CHAIN_STREAM and type(self) is CompiledDemSampler:
            from ._dem_chain_sampler import ChainDemSampler
            self.__class__ = ChainDemSampler
            self.__init__(dem, seed, dtype, fast=fast)
            return
        self._dtype = _sample_dtype(dtype, dem.dimension)
        # The packed targets are fixed, so the widths of the arrays the kernel writes into must be too.
        self._num_detectors = dem.num_detectors
        self._num_observables = dem.num_observables
        # The model packed for the fast walk (sdim.dem_fast), or None for the default walk.
        self._fast = None
        # The sampler's packed model: sdim._native's DemSamplerCore, which keeps the arrays of
        # `_sampler_arrays` with its walk plan and makes them as Python arrays only when asked (see
        # `_arrays`), or None, the arrays then being made here, in `_arrays_made`, and the items
        # `_sampler_arrays` appends to `flat` in `_flat_made`.
        self._core = None
        self._arrays_made = None
        self._flat_made = None
        # Whether the sampler draws anything: the fast walk, or a model with mechanisms.
        self._live = bool(fast or dem.mechanisms)
        if fast:
            from .dem_fast import FastWalk
            self._fast = FastWalk(dem)
        elif dem.mechanisms:
            self._core = _native_sampler_core(dem, seed, self._on_chain)
            if self._core is None:
                flat = self._flat_made = []
                self._arrays_made = _sampler_arrays(dem, flat)
        else:
            self._flat_made = []
        # The DemWalkPlan of `_arrays` (False where dem_walk does not take them), made on the first draw.
        self._walk = [None]
        # An int seed gives the same SeedSequence whenever it is made: the stream takes its key from
        # sdim._native and the fault-count draws make it on first use. Any other seed is made into one
        # SeedSequence for both streams now, so that with seed=None they come from the same fresh entropy.
        core = self._core
        key = core.key if core is not None else None
        if key is None and type(seed) is int and 0 <= seed < 1 << 64:
            native = _backend._native()
            key = native.seed_stream_key(seed) if native is not None else None
        if key is None:
            seed = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
            self._stream = _BlockStream(seed, ahead=64)
            if core is not None:
                core.set_key(*self._stream._key)
        else:
            self._stream = _BlockStream._keyed(key, 64)
        # The arguments of the fault-count draws (`_fault_count`), made on first use with the items of `_flat`.
        self._fault_count_args = None if fast else (
            dem.dimension, dem.num_detectors, dem.num_observables, seed, self._dtype)
        self._fault_count_made = None
        # What `apply_fired` reads on its first call, which builds `_replay` from `_loose`, `_fired_arrays`
        # and the packed model.
        self._dimension = dem.dimension
        self._replay = None
        self._next_block = 0
        # The last block drawn, while the calls have returned only its first rows (a `_Rest`).
        self._rest = None
        # (block, its fired lists) for the block of `_rest`, when a call with return_fired drew or needed it.
        self._rest_fired = None
        # The scratch rows of `sample_sparse` (`_scratch`), made on its first call.
        self._scratch_made = None
        self._lock = threading.Lock()
        # Guards the making of `_fault_count` and `_scratch`, which may happen with `_lock` held.
        self._made_lock = threading.Lock()

    @property
    def _fault_count(self):
        """The `_FaultCountDraws` of the sampler (None with fast=True), made on first use."""
        draws = self._fault_count_made
        if draws is None:
            with self._made_lock:
                draws = self._fault_count_made
                args = self._fault_count_args
                if draws is None and args is not None:
                    from .fault_count import _FaultCountDraws
                    dimension, num_detectors, num_observables, seed, dtype = args
                    items = self._flat()
                    flat, coefficients = (items[0], items[1][2]) if items else (None, None)
                    if not isinstance(seed, np.random.SeedSequence):
                        seed = np.random.SeedSequence(seed)
                    draws = _FaultCountDraws(dimension, num_detectors, num_observables, flat, seed, dtype,
                                             coefficients)
                    # Published whole: a thread that reads it without the lock sees None or this. The
                    # arguments go only after it, and are read only under the lock.
                    self._fault_count_made = draws
                    self._fault_count_args = None
                    made = self._flat_made
                    if made:
                        # Only the draws need the first item from now on: the sampler lets it go.
                        self._flat_made = [None, *made[1:]]
        return draws

    def _flat(self):
        """The items `_sampler_arrays` appends to its `flat` list for the sampler's model: [] without mechanisms, None with fast=True."""
        core = self._core
        return core.flat() if core is not None else self._flat_made

    @property
    def _arrays(self):
        """What `_sampler_arrays` returns for the sampler's model, or None with fast=True or no mechanisms."""
        core = self._core
        return core.arrays() if core is not None else self._arrays_made

    @property
    def _fired_arrays(self):
        """What the fired lists need: the mechanism of every packed block and how many numbers it draws."""
        items = self._flat()
        return items[1] if items else None

    @property
    def _loose(self):
        """The mechanisms without a block in the packed model (see `_sampler_arrays`), for `apply_fired`."""
        items = self._flat()
        return items[2] if items else None

    @property
    def _scratch(self):
        """The `_ScratchRows` of `sample_sparse`, made on first use."""
        scratch = self._scratch_made
        if scratch is None:
            with self._made_lock:
                scratch = self._scratch_made
                if scratch is None:
                    scratch = _ScratchRows(self._num_detectors, self._dimension)
                    self._scratch_made = scratch
        return scratch

    def __reduce_ex__(self, protocol):
        # copy.copy, copy.deepcopy and pickle all end up here, since the class has no __copy__ or __deepcopy__.
        raise TypeError("a CompiledDemSampler cannot be copied or pickled, since the copy would return the same "
                        "rows as the original; compile one sampler per consumer, each with its own seed")

    @property
    def num_detectors(self) -> int:
        """Number of detectors of the model."""
        return self._num_detectors

    @property
    def num_observables(self) -> int:
        """Number of logical observables of the model."""
        return self._num_observables

    @property
    def dtype(self) -> np.dtype:
        """Dtype of the arrays `sample` returns."""
        return self._dtype

    @property
    def fast(self) -> bool:
        """Whether the sampler draws with the fast walk (see `DetectorErrorModel.compile_sampler`)."""
        return self._fast is not None

    def _refuse_fast(self, what: str) -> None:
        """Raises ValueError if the sampler draws with the fast walk, which does not offer `what`."""
        if self._fast is not None:
            raise ValueError(f"a sampler with fast=True draws dense or bit-packed rows only, not {what}. "
                             f"Compile a sampler with fast=False for that")

    def _kept(self):
        """The `_Rest` of the last block (drawn whole now if it is `_Undrawn`), or None. Call with the lock."""
        rest = self._rest
        if type(rest) is not _Undrawn:
            return rest
        if rest.packed is not None:
            det = np.zeros((_SAMPLE_CHUNK, (self._num_detectors + 7) // 8), dtype=np.uint8)
            obs = np.zeros((_SAMPLE_CHUNK, (self._num_observables + 7) // 8), dtype=np.uint8)
        else:
            det = np.zeros((_SAMPLE_CHUNK, self._num_detectors), dtype=self._dtype)
            obs = np.zeros((_SAMPLE_CHUNK, self._num_observables), dtype=self._dtype)
        self._draw(rest.block, det, obs, rest.packed)
        return _Rest(det, None, obs, rest.used, rest.packed)

    def _draw(self, block: int, det, obs, packed) -> int:
        """Fills det and obs from blocks block, block + 1, ... of the stream (see `_draw_blocks`), with this sampler's walk."""
        if self._fast is not None:
            return self._fast.draw(self._stream, block, det, obs, packed is not None)
        core = self._core
        if core is not None:
            return _draw_blocks(None, self._stream, block, det, obs, bits=packed, walk=self._walk, core=core)
        return _draw_blocks(self._arrays, self._stream, block, det, obs, bits=packed, walk=self._walk)

    def sample(self, shots: int, return_fired: bool = False, *, postselect=None, bit_packed: bool = False):
        """
        Draws the next `shots` samples of the stream.

        With `return_fired` the call also returns, for each shot, the
        mechanisms that fired and what each drew, as a `FiredMechanisms`.
        The rows are the same with and without it, and calls of both
        kinds continue one stream, so the lists of several calls, put
        together, are the lists of one call for all the shots.
        `DetectorErrorModel.apply_fired` computes the rows back from the
        lists.

        The lists cost one index per fired mechanism and one number per
        drawn coefficient, in time and in memory, plus a sort of each
        shot's k fired mechanisms by index (k log k), whatever the
        dimension and the number of detectors. A call without
        `return_fired` pays nothing for them. When a call without it
        ended inside a block of 256 shots and the next call asks for the
        lists, that one block is drawn a second time to get them.

        With `postselect` the call keeps only the shots in which every
        detector of the mask is 0 and also returns how many it discarded.
        `shots` counts the attempted shots: the kept rows are the rows of
        `sample(shots)` on the same stream, without the discarded ones and
        in the same order, and the stream moves on by `shots`, as in a
        call without the mask. So a seed gives the same kept rows however
        the shots are split between calls of any kind. With `return_fired`
        the lists cover the kept shots only. An empty mask keeps every
        shot. The check reads the masked detectors of a shot in increasing
        order and stops at the first non-zero one. The kept rows move up
        in place and the arrays then shrink to them, so the call needs no
        memory beyond the rows of `shots` shots.

        With `bit_packed`, a model at q = 2 returns its rows bit-packed, as
        stim's `bit_packed=True` does. The values, and the stream, are those
        of the call without it, so calls with and without it continue one
        stream. Without `return_fired` and `postselect` the walk writes the
        packed rows itself, an eighth of the bytes of uint8 rows; with
        either, the rows are drawn dense and packed afterwards.

        Args:
            shots (int): Number of samples, a Python or NumPy integer.
                With `postselect`, the number of attempted shots.
            return_fired (bool): Whether to return the fired mechanisms as
                well. Defaults to False.
            postselect (optional): The detectors that must be 0 in a kept
                shot, as a bool array of length num_detectors or a
                one-dimensional array (or sequence) of distinct detector
                indices. An integer array is always read as indices, so a
                mask of 0s and 1s must be a bool array. Defaults to None,
                which keeps every shot and returns no discard count.
            bit_packed (bool): Whether to return the rows bit-packed: n
                columns become uint8 rows of ceil(n / 8) bytes, with
                column c in bit c % 8 (least significant first) of byte
                c // 8 and the bits past the last column 0. For models at
                q = 2 only. Defaults to False.

        Returns:
            tuple[np.ndarray, np.ndarray]: Detector values with shape
                (shots, num_detectors) and observable values with shape
                (shots, num_observables), as residues mod q of the
                sampler's dtype, or with `bit_packed` as uint8 arrays with
                shapes (shots, ceil(num_detectors / 8)) and
                (shots, ceil(num_observables / 8)). With `return_fired`, a third item: the
                `FiredMechanisms` of the shots, with int64 arrays. With
                `postselect`, the arrays and lists hold the kept shots
                only, and a last item follows: the number of discarded
                shots, an int.

        Raises:
            TypeError: If shots is not an integer.
            ValueError: If shots is negative, `bit_packed` is true for a
                model whose dimension is not 2, or `postselect` is not
                one-dimensional, is neither bool nor integer, is a bool
                mask whose length is not num_detectors, or holds an index
                outside 0 .. num_detectors - 1 or an index twice.
        """
        shots = operator.index(shots)
        if (0 < shots <= _PARTIAL_ROWS and not (bit_packed or return_fired) and postselect is None
                and self._rest is None and self._fast is None and self._live):
            # The steps below for a few dense rows with no rows kept: the rows of a new block, drawn
            # only up to them (`_Undrawn`).
            core = self._core
            if core is not None:
                isa = _backend.native_isa()
                with self._lock:
                    if self._rest is None:
                        block = self._next_block
                        rows = core.sample_small(shots, self._dtype, block, isa)
                        if rows is not None:
                            self._next_block, self._rest = block + 1, _Undrawn(block, shots, None)
                            return rows
            det = _backend.output_zeros((shots, self._num_detectors), self._dtype)
            obs = _backend.output_zeros((shots, self._num_observables), self._dtype)
            with self._lock:
                if self._rest is None:
                    block = self._next_block
                    after = _draw_blocks(self._arrays, self._stream, block, det, obs, walk=self._walk)
                    self._next_block, self._rest = after, _Undrawn(block, shots, None)
                    return det, obs
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        if bit_packed:
            _check_bit_packed(self._dimension)
            if postselect is not None or return_fired:
                result = self.sample(shots, return_fired, postselect=postselect)
                return (_bit_packed_rows(result[0]), _bit_packed_rows(result[1])) + tuple(result[2:])
        if return_fired:
            self._refuse_fast("fired lists (return_fired)")
        if postselect is not None:
            mask = _postselect_indices(postselect, self._num_detectors)
            # Arrays that own their data, so that the kept rows shrink them in place.
            with _backend._without_pool():
                result = self.sample(shots, return_fired)
            return _postselected(result, mask)
        if return_fired:
            return self._sample_fired(shots)
        # With bit_packed, the rows are bit-packed and `packed` is the number of detectors.
        packed = self._num_detectors if bit_packed else None
        dtype = np.dtype(np.uint8) if bit_packed else self._dtype
        nd = (self._num_detectors + 7) // 8 if bit_packed else self._num_detectors
        no = (self._num_observables + 7) // 8 if bit_packed else self._num_observables
        det = _backend.output_zeros((shots, nd), dtype)
        obs = _backend.output_zeros((shots, no), dtype)
        self._sample_rows(det, obs, packed)
        return det, obs

    def sample_into(self, detectors: np.ndarray, observables: np.ndarray) -> None:
        """Overwrite two reusable dense arrays with the next shots, as in `sample`.

        The arrays must be writable, aligned, C-contiguous NumPy arrays of
        the sampler's dtype, with shapes (shots, num_detectors) and
        (shots, num_observables). They must not overlap. Invalid buffers
        raise ValueError before either array or the stream changes.

        Use multiples of 256 shots to avoid buffering a partial block.
        Consume the rows before reusing the arrays. Do not share them
        with another running call.
        """
        for name, a, width in (("detectors", detectors, self._num_detectors),
                               ("observables", observables, self._num_observables)):
            if type(a) is not np.ndarray or a.ndim != 2 or a.shape[1] != width or a.dtype != self._dtype:
                raise ValueError(f"{name} must be a NumPy array of shape (shots, {width}) and dtype {self._dtype}")
            if not (a.flags.c_contiguous and a.flags.aligned and a.flags.writeable):
                raise ValueError(f"{name} must be C-contiguous, aligned and writable")
        if len(detectors) != len(observables):
            raise ValueError("detectors and observables must have the same number of shots")
        if np.shares_memory(detectors, observables):
            raise ValueError("detectors and observables must not overlap")
        detectors.fill(0)
        observables.fill(0)
        self._sample_rows(detectors, observables, None)

    def _sample_rows(self, det, obs, packed) -> None:
        """Fill zeroed output rows, keeping only the unused part of the last block."""
        shots = len(det)
        if not self._live or shots == 0:
            return
        with self._lock:
            block, rest = self._next_block, self._kept()
            done = 0
            if rest is not None:
                done = min(shots, _SAMPLE_CHUNK - rest.used)
                (rest.take_bit_packed if packed is not None else rest.take_dense)(det[:done], obs[:done])
                rest = rest.advanced(done)
            whole = (shots - done) // _SAMPLE_CHUNK * _SAMPLE_CHUNK
            if whole:
                block = self._draw(block, det[done:done + whole], obs[done:done + whole], packed)
                done += whole
            if done < shots and shots - done <= _PARTIAL_ROWS and self._fast is None:
                # The walk draws a block's rows one shot after the other, so these are its first rows.
                rest = _Undrawn(block, shots - done, packed)
                block = self._draw(block, det[done:], obs[done:], packed)
            elif done < shots:
                rest_det = np.zeros((_SAMPLE_CHUNK, det.shape[1]), dtype=det.dtype)
                rest_obs = np.zeros((_SAMPLE_CHUNK, obs.shape[1]), dtype=obs.dtype)
                block = self._draw(block, rest_det, rest_obs, packed)
                det[done:] = rest_det[:shots - done]
                obs[done:] = rest_obs[:shots - done]
                rest = _Rest(rest_det, None, rest_obs, shots - done, packed)
            # The stream moves on only here, so a call that raised above (an interrupt, say) left it as it was.
            self._next_block, self._rest = block, rest

    def _sample_fired(self, shots: int) -> tuple:
        """
        `sample` with the fired lists: (det, obs, fired) for the next `shots` samples of the stream.

        The steps are those of `sample`. The rows kept from the last block
        need their lists too. They are kept with the block they belong
        to, so lists left by an earlier call are used only while that
        block is still the one in `_rest`. Otherwise the block is drawn
        again from its state, which gives the same rows and their lists.
        """
        det = _backend.output_zeros((shots, self._num_detectors), self._dtype)
        obs = _backend.output_zeros((shots, self._num_observables), self._dtype)
        if self._arrays is None or shots == 0:
            return det, obs, _no_fired(shots)
        arrays, fired_arrays = self._arrays, self._fired_arrays
        parts = []
        with self._lock:
            block, rest, rest_fired = self._next_block, self._kept(), self._rest_fired
            done = 0
            if rest is not None:
                used = rest.used
                if rest_fired is None or rest_fired[0] != block - 1:
                    again_det = np.zeros((_SAMPLE_CHUNK, self._num_detectors), dtype=self._dtype)
                    again_obs = np.zeros((_SAMPLE_CHUNK, self._num_observables), dtype=self._dtype)
                    rest_fired = (block - 1, _draw_blocks_fired(arrays, fired_arrays, self._stream, block - 1,
                                                                again_det, again_obs)[1])
                done = min(shots, _SAMPLE_CHUNK - used)
                rest.take_dense(det[:done], obs[:done])
                parts.append(_fired_rows(rest_fired[1], used, used + done))
                rest = rest.advanced(done)
            whole = (shots - done) // _SAMPLE_CHUNK * _SAMPLE_CHUNK
            if whole:
                block, fired = _draw_blocks_fired(arrays, fired_arrays, self._stream, block, det[done:done + whole],
                                                  obs[done:done + whole])
                parts.append(fired)
                done += whole
            if done < shots:
                rest_det = np.zeros((_SAMPLE_CHUNK, self._num_detectors), dtype=self._dtype)
                rest_obs = np.zeros((_SAMPLE_CHUNK, self._num_observables), dtype=self._dtype)
                block, fired = _draw_blocks_fired(arrays, fired_arrays, self._stream, block, rest_det, rest_obs)
                rest_fired = (block - 1, fired)
                det[done:] = rest_det[:shots - done]
                obs[done:] = rest_obs[:shots - done]
                parts.append(_fired_rows(fired, 0, shots - done))
                rest = _Rest(rest_det, None, rest_obs, shots - done)
            # As in `sample`, the stream moves on only after everything above went through.
            self._next_block, self._rest, self._rest_fired = block, rest, rest_fired if rest is not None else None
        return det, obs, _join_fired(parts)

    def sample_sparse(self, shots: int, return_fired: bool = False, *, postselect=None):
        """
        Draws the next `shots` samples of the stream, with the detectors as sparse rows.

        This is `sample` with the detector rows in CSR form
        (`SparseDetectors`): shot s lists its non-zero detectors in
        increasing order with their values. The shots are those of
        `sample`, since both read the same random numbers in the same
        order, and calls of either kind (and with or without
        `return_fired` or `postselect`) continue one stream. So for a seed
        the sparse rows are the non-zero entries of the rows `sample`
        returns, however the shots are split between calls of any kind.
        The observables are few and stay dense.

        A shot costs its fired mechanisms and their entries, plus a sort
        of the t detectors they touched: a radix sort of about t + 256
        steps per byte of the largest detector index, or, when that is
        dearer, a walk over a bitmap of one bit per detector, which reads
        one word per 64 detectors. The shot never reads or writes all the
        detector values of the model. The detectors of a shot add up in a scratch
        row of the drawing thread, made once per thread that draws and
        kept by the sampler: 8 bytes and 1 bit per detector, plus one
        entry of the narrowest dtype that holds q - 1. The kernel leaves
        the row cleared after every shot. Only a call that follows an
        interrupted one (possible only without the JIT) clears the whole
        row first. The output is one number per shot and two per non-zero
        detector, and the rows are copied once from the kernels' buffers.

        Dense output with dtype uint8 (`compile_sampler(dtype="auto")` up
        to q = 256) is faster when speed alone matters: both forms draw
        the same random numbers, and the dense kernel writes a narrow row
        that stays in the cache. Use the sparse form for its memory, which
        follows the non-zero count, and for decoders that take sparse
        syndromes.
        Taking rows that a dense call left in the sampler's last block
        reads those dense rows (at most 255 of them, once).

        With `return_fired` the call also returns the `FiredMechanisms`
        of the shots, as `sample` does. With `postselect` the call keeps
        only the shots in which no detector of the mask is non-zero and
        returns how many it discarded, as `sample` does. The check reads
        the listed detectors of a shot and stops at the first one in the
        mask, so a shot costs at most its non-zero count, plus one bool
        per detector per call for the mask.

        Args:
            shots (int): Number of samples, a Python or NumPy integer.
                With `postselect`, the number of attempted shots.
            return_fired (bool): Whether to return the fired mechanisms as
                well. Defaults to False.
            postselect (optional): The detectors that must be 0 in a kept
                shot, as for `sample`. Defaults to None, which keeps every
                shot and returns no discard count.

        Returns:
            tuple: (sparse, obs): the `SparseDetectors` of the shots, with
                values of the sampler's dtype and int64 offsets and
                indices, and the observable values, a dense array of shape
                (shots, num_observables) of the sampler's dtype. With
                `return_fired`, a third item: the `FiredMechanisms` of the
                shots. With `postselect`, the rows and lists hold the kept
                shots only, and a last item follows: the number of
                discarded shots, an int.

        Raises:
            TypeError: If shots is not an integer.
            ValueError: If shots is negative, or `postselect` is not a
                valid mask, as for `sample`.
        """
        self._refuse_fast("sparse rows (sample_sparse)")
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        if postselect is None:
            return self._sample_sparse(shots, return_fired)
        return _postselected_sparse(self._sample_sparse(shots, return_fired), self._masked(postselect))

    def _masked(self, postselect):
        """A post-selection mask as a bool array indexed by detector, or None for an empty mask."""
        mask = _postselect_indices(postselect, self._num_detectors)
        if len(mask) == 0:
            return None
        masked = np.zeros(self._num_detectors, dtype=np.bool_)
        masked[mask] = True
        return masked

    def _sample_sparse(self, shots: int, return_fired: bool) -> tuple:
        """
        `sample_sparse` without the mask: (sparse, obs), or (sparse, obs, fired), for the next `shots` samples.

        The steps are those of `_sample_fired`: rows left in the last
        block, then whole blocks, then one more block whose unused rows
        stay in the sampler, as sparse rows. The fired lists of rows left
        by a call that did not record them come from drawing that block
        again.
        """
        obs = _backend.output_zeros((shots, self._num_observables), self._dtype)
        if self._arrays is None or shots == 0:
            sparse = _no_sparse(shots, self._dtype)
            return (sparse, obs, _no_fired(shots)) if return_fired else (sparse, obs)
        arrays, fired_arrays = self._arrays, self._fired_arrays
        dtype, scratch = self._dtype, self._scratch
        parts = []
        fired_parts = []
        with self._lock:
            block, rest, rest_fired = self._next_block, self._kept(), self._rest_fired
            done = 0
            if rest is not None:
                used = rest.used
                if return_fired and (rest_fired is None or rest_fired[0] != block - 1):
                    again_obs = np.zeros((_SAMPLE_CHUNK, self._num_observables), dtype=dtype)
                    rest_fired = (block - 1, _draw_blocks_sparse(arrays, fired_arrays, self._stream, block - 1,
                                                                 again_obs, scratch, True)[2])
                done = min(shots, _SAMPLE_CHUNK - used)
                parts.append(rest.take_sparse(done, obs[:done]))
                if return_fired:
                    fired_parts.append(_fired_rows(rest_fired[1], used, used + done))
                rest = rest.advanced(done)
            whole = (shots - done) // _SAMPLE_CHUNK * _SAMPLE_CHUNK
            if whole:
                block, rows, fired = _draw_blocks_sparse(arrays, fired_arrays, self._stream, block,
                                                         obs[done:done + whole], scratch, return_fired)
                parts.extend(rows)
                fired_parts.append(fired)
                done += whole
            if done < shots:
                rest_obs = np.zeros((_SAMPLE_CHUNK, self._num_observables), dtype=dtype)
                block, (sparse,), fired = _draw_blocks_sparse(arrays, fired_arrays, self._stream, block, rest_obs,
                                                              scratch, return_fired)
                parts.append(_sparse_rows(sparse, 0, shots - done))
                obs[done:] = rest_obs[:shots - done]
                if return_fired:
                    rest_fired = (block - 1, fired)
                    fired_parts.append(_fired_rows(fired, 0, shots - done))
                rest = _Rest(None, sparse, rest_obs, shots - done)
            # As in `sample`, the stream moves on only after everything above went through.
            self._next_block, self._rest = block, rest
            if return_fired:
                self._rest_fired = rest_fired if rest is not None else None
        sparse = _join_sparse(parts, dtype)
        return (sparse, obs, _join_fired(fired_parts)) if return_fired else (sparse, obs)

    def iter_sample(self, shots: int, chunk_size: int = 4096, return_fired: bool = False, *, postselect=None):
        """
        Draws the next `shots` samples of the stream as an iterator of chunks of `sample` results.

        Each item is what `sample(n, return_fired, postselect=postselect)`
        returns for the next n = min(chunk_size, shots left) attempted
        shots, so the chunks put together are the result of one `sample`
        call for all the shots, and the memory in use is that of one
        chunk. The arguments are checked when this is called. The chunks
        are drawn as the iterator is read, so a call on the same sampler
        between two chunks takes the shots that follow the earlier chunk.

        Args:
            shots (int): Number of samples (attempted shots with
                `postselect`).
            chunk_size (int): Attempted shots per chunk, at least 1.
                Defaults to 4096.
            return_fired (bool): As for `sample`. Defaults to False.
            postselect (optional): As for `sample`. Defaults to None.

        Returns:
            Iterator[tuple]: The results of the `sample` calls, in order.

        Raises:
            TypeError: If shots or chunk_size is not an integer.
            ValueError: If shots is negative, chunk_size is below 1, or
                `postselect` is not a valid mask, as for `sample`.
        """
        if return_fired:
            self._refuse_fast("fired lists (return_fired)")
        shots, chunk_size = _chunk_arguments(shots, chunk_size)
        mask = None if postselect is None else _postselect_indices(postselect, self._num_detectors)
        return _chunks(lambda n: self.sample(n, return_fired, postselect=mask), shots, chunk_size)

    def iter_sample_sparse(self, shots: int, chunk_size: int = 4096, return_fired: bool = False, *,
                           postselect=None):
        """
        Draws the next `shots` samples of the stream as an iterator of chunks of `sample_sparse` results.

        This is `iter_sample` for `sample_sparse`: the chunks put together
        are the result of one `sample_sparse` call for all the shots, and
        the memory in use is that of one chunk. The mask is read once,
        when this is called.

        Args:
            shots (int): Number of samples (attempted shots with
                `postselect`).
            chunk_size (int): Attempted shots per chunk, at least 1.
                Defaults to 4096.
            return_fired (bool): As for `sample_sparse`. Defaults to False.
            postselect (optional): As for `sample_sparse`. Defaults to None.

        Returns:
            Iterator[tuple]: The results of the `sample_sparse` calls, in
                order.

        Raises:
            TypeError: If shots or chunk_size is not an integer.
            ValueError: If shots is negative, chunk_size is below 1, or
                `postselect` is not a valid mask, as for `sample`.
        """
        self._refuse_fast("sparse rows (iter_sample_sparse)")
        shots, chunk_size = _chunk_arguments(shots, chunk_size)
        if postselect is None:
            return _chunks(lambda n: self._sample_sparse(n, return_fired), shots, chunk_size)
        masked = self._masked(postselect)
        return _chunks(lambda n: _postselected_sparse(self._sample_sparse(n, return_fired), masked), shots,
                       chunk_size)

    def fault_count_distribution(self, *window: int, kmin: int | None = None, kmax: int | None = None):
        """
        The exact distribution of the number K of mechanisms that fire in a shot, on a window of counts.

        This is `DetectorErrorModel.fault_count_distribution` for the model
        as it was when the sampler was compiled, called the same way:
        `fault_count_distribution(kmax)` or
        `fault_count_distribution(kmin, kmax)`.

        Args:
            *window (int): kmax, or kmin and kmax, by position.
            kmin (int, optional): Smallest fault count to report, by
                keyword and together with kmax.
            kmax (int, optional): Largest fault count to report, by keyword.

        Returns:
            FaultCountDistribution: A named tuple (probabilities, below,
                above): P(K = k) for k = kmin .. kmax, P(K < kmin) and
                P(K > kmax).

        Raises:
            TypeError: If kmax is missing, the bounds are given both by
                position and by keyword, or one is not an integer.
            ValueError: If a bound is negative, kmin is above kmax, or kmin
                is given by keyword without kmax.
        """
        self._refuse_fast("the fault-count distribution")
        return self._fault_count.distribution(window, kmin, kmax)

    def sample_with_fault_count(self, k: int, shots: int, return_fired: bool = False, *, postselect=None):
        """
        Draws shots in which exactly k mechanisms fire, from the exact law of a shot given K = k.

        K counts the mechanisms with 0 < pi < 1 and at least one generator
        entry (see `DetectorErrorModel.fault_count_distribution`). In each
        shot exactly k of them fire, and the set S that fires has
        probability proportional to the product over S of the odds
        pi_i / (1 - pi_i). The mechanisms with pi >= 1 fire as well, as in
        every shot, and are not part of k. A subgroup mechanism that fires
        draws its coefficients as in `sample`, each uniform on Z_q, so it
        may add nothing. A table mechanism counts once in K. When it fires
        it draws row k of its table with probability p_k / P, P being the
        total of the table, as in `sample`, and adds that row's
        combination of its generators, which can be zero.

        The set is drawn in one of three ways that give the same law, and
        the sampler takes the one it estimates to be cheapest for this k
        (see `sdim.fault_count`). Rejection: k independent draws from an
        alias table of the odds, started again when two coincide, accepted
        with probability about exp(-k**2 / (2 n)) for n similar
        mechanisms. Group counts: the counted mechanisms are split into G
        groups of exactly equal probability, the sampler draws how many of
        each group fire from the exact law of the group counts given their
        sum k, and then that many of the group uniformly without
        replacement. Poisson rejection: every mechanism fires
        independently at probabilities tilted to k firings on average, and
        the try is kept when exactly k fired, which takes about
        sqrt(2 pi k) tries at most. A block of shots that has taken 1000
        times the expected tries on one shot is drawn again by the next
        way, so no call loops without bound.

        Cost. Choosing the k mechanisms of a shot takes about k draws and
        a sort of k indices for the group counts (plus a few steps per
        group), k / acceptance draws for rejection, and about
        sqrt(2 pi k) * k draws for Poisson rejection. It does not grow
        with the number of mechanisms or with q. Firing them costs their
        generator entries. Each shot also fills one row of
        num_detectors + num_observables values, which is the larger
        part for a big circuit, so draw a large model in several calls.
        The first call for a new k builds its tables: time about G * k * w
        (w the width of a group's binomial, at most its size + 1) and
        G * (k + 1) numbers for the group counts, or one pass over the
        mechanisms for Poisson rejection. A later call costs its shots
        only: what the sampler needs per mechanism is kept between calls.
        A model whose mechanisms all have different probabilities has one
        group per mechanism. It is still exact: the group table is then
        not used above 2**26 entries, and rejection or Poisson rejection
        draws instead.

        These shots come from a stream of their own, derived from the
        sampler's seed. `sample` returns the same rows whether or not this
        method is called between its calls. Each call here starts at a
        new block of 256 shots of that stream, so for a fixed seed the
        same sequence of calls returns the same rows, whatever the number
        of threads, and a call for fewer shots returns the first rows of
        a call for more. A call that raises leaves the stream where it was.

        With `return_fired` the call also returns the mechanisms that
        fired in each shot and what each drew, as a `FiredMechanisms`:
        the k counted mechanisms and the always-on ones, in increasing
        order, with the coefficient of every generator of a subgroup
        mechanism and the row of a table mechanism. The rows and the
        stream are the same with and without it, and
        `DetectorErrorModel.apply_fired` computes the rows back from the
        lists. The lists take one index per fired mechanism and one
        number per drawn coefficient.

        `postselect` keeps only the shots in which every detector of the
        mask is 0, as in `sample`: `shots` counts the attempted shots,
        the kept rows are the rows of the call without the mask with the
        discarded ones left out, the stream moves on as without the mask,
        and the number of discarded shots comes last in the result.

        Args:
            k (int): Number of counted mechanisms that fire in each shot.
            shots (int): Number of samples. With `postselect`, the number
                of attempted shots.
            return_fired (bool): Whether to return the fired mechanisms as
                well. Defaults to False.
            postselect (optional): The detectors that must be 0 in a kept
                shot, as for `sample`. Defaults to None.

        Returns:
            tuple[np.ndarray, np.ndarray]: Detector values with shape
                (shots, num_detectors) and observable values with shape
                (shots, num_observables), as residues mod q in the
                sampler's dtype (the `dtype` of `compile_sampler`, int64
                by default). Every dtype gives the same residues. With
                `return_fired`, a third item: the `FiredMechanisms` of
                the shots, with int64 arrays. With `postselect`, the kept
                shots only and, last, the number of discarded shots.

        Raises:
            TypeError: If k or shots is not an integer.
            ValueError: If shots is negative, k is negative or above the
                number of counted mechanisms, or `postselect` is refused
                as in `sample`.
        """
        self._refuse_fast("shots with a given fault count")
        if postselect is not None:
            mask = _postselect_indices(postselect, self._num_detectors)
            return _postselected(self._fault_count.draw(self._arrays, k, shots, return_fired=bool(return_fired)),
                                 mask)
        return self._fault_count.draw(self._arrays, k, shots, return_fired=bool(return_fired))

    def apply_fired(self, fired, dtype=None):
        """
        Computes the detector and observable values of shots from the mechanisms that fired in them.

        This is `DetectorErrorModel.apply_fired` for the model as it was
        when the sampler was compiled, with the same result and the same
        checks, made for repeated calls on a few shots each (a decoder
        that is told the true errors, or a look at the shots that
        failed). The first call reads the sampler's packed model once and
        keeps a copy of its generator entries in the layout of the replay,
        about 16 bytes per entry. Before that, a sampler keeps for the
        replay only the indices of the mechanisms it has no packed block
        for (probability 0 or less, or no generator entry), usually none.
        Later calls cost only the generator entries of the
        listed mechanisms, plus one row of num_detectors + num_observables
        values per shot for the result. Nothing depends on the dimension.

        A sampler keeps only the mechanisms it can fire, so a mechanism
        with probability 0 or less that has a generator entry cannot be
        replayed here. `DetectorErrorModel.apply_fired` replays any
        mechanism of the model.

        Args:
            fired (FiredMechanisms): The lists, or any sequence (offsets,
                mechanism_index, coefficient_offsets, coefficients) of
                one-dimensional integer arrays in that layout.
            dtype (optional): Integer dtype of the result, or "auto", as
                for `DetectorErrorModel.sample`. Defaults to the sampler's
                dtype, so the result matches the rows `sample` returned.

        Returns:
            tuple[np.ndarray, np.ndarray]: Detector values with shape
                (shots, num_detectors) and observable values with shape
                (shots, num_observables), as residues mod q, with shots =
                len(offsets) - 1.

        Raises:
            ValueError: As `DetectorErrorModel.apply_fired`, or if a
                listed mechanism has probability 0 or less and a
                generator entry.
        """
        self._refuse_fast("fired lists (apply_fired)")
        dtype = self._dtype if dtype is None else _sample_dtype(dtype, self._dimension)
        n_mech = 0 if self._arrays is None else len(self._fired_arrays[2])

        def load():
            replay = self._replay
            if replay is None:
                replay = self._replay = _sampler_replay_arrays(self._arrays, self._fired_arrays, self._loose)
            return replay

        # d is read only once a mechanism is listed, and then the packed model holds it as a checked int.
        d = 0 if self._arrays is None else self._arrays[1][7]
        return _apply_fired(fired, dtype, d, self._num_detectors, self._num_observables, n_mech, load)


def _replay_arrays(n_gens, sizes, ent_tgt, ent_val, mech_table, tab_info, tab_coef, kept) -> tuple:
    """
    Packs a model for `_apply_fired` from the arrays of `DetectorErrorModel._flatten` and `_table_arrays`.

    mech_table is None for a model without a table mechanism. kept is None,
    or a bool array that is False for the mechanisms whose entries are not
    known (a sampler's mechanisms that never fire).

    Returns:
        tuple: (width, gen_ptr, ent_ptr, ent_tgt, ent_val, mech_table,
            tab_info, tab_coef, kept). width[m] is how many numbers
            mechanism m lists when it fires, gen_ptr and ent_ptr are the
            cumulative counts of generators and entries, and mech_table is
            an int64 array (-1 for a subgroup mechanism).
    """
    n_mech = len(n_gens)
    gen_ptr = np.zeros(n_mech + 1, dtype=np.int64)
    np.cumsum(n_gens, out=gen_ptr[1:])
    ent_ptr = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=ent_ptr[1:])
    if mech_table is None:
        mech_table = np.full(n_mech, -1, dtype=np.int64)
        width = np.asarray(n_gens, dtype=np.int64)
    else:
        width = np.where(mech_table >= 0, 1, n_gens).astype(np.int64)
    return width, gen_ptr, ent_ptr, ent_tgt, ent_val, mech_table, tab_info, tab_coef, kept


def _sampler_replay_arrays(arrays: tuple, fired_arrays: tuple, loose: tuple) -> tuple:
    """
    Packs a compiled sampler's model for `_apply_fired`, reading it back from the sampler's `pack`.

    `arrays` is what `_sampler_arrays` returns, and `fired_arrays` and
    `loose` are the (info_mech, always_mech, num_coefficients) and (never,
    loose_mech, loose_table) it appends to `flat`. The block of a packed
    mechanism gives its table (a first word -(t + 1)), the number of
    entries of each generator and the entries, in the layout of
    `_sample_plan`. A value of odd q is turned back from Montgomery form
    with 2**-32 mod q. A subgroup mechanism has num_coefficients
    generators and a table mechanism one per coordinate of its table. A
    mechanism without a block has no entry here, and the mechanisms in
    `never` are marked as not kept. The cost is linear in the mechanisms,
    generators and entries, and does not depend on q.

    Returns:
        tuple: As `_replay_arrays`.
    """
    _, (_, _, _, info, _, always_off, pack, d, _, _, tab_info, _, _, tab_coef) = arrays
    info_mech, always_mech, num_coefficients = fired_arrays
    never, loose_mech, loose_table = loose
    n_mech = len(num_coefficients)
    order = np.concatenate((info_mech, always_mech)).astype(np.int64)
    block_start = np.concatenate((info[:, 0], always_off)).astype(np.int64)
    mech_table = np.full(n_mech, -1, dtype=np.int64)
    head = pack[block_start].astype(np.int64)
    tabled = head < 0
    mech_table[order[tabled]] = -head[tabled] - 1
    mech_table[loose_mech] = loose_table
    n_gens = np.array(num_coefficients, dtype=np.int64)
    is_table = mech_table >= 0
    n_gens[is_table] = tab_info[mech_table[is_table], 3]
    gen_ptr = np.zeros(n_mech + 1, dtype=np.int64)
    np.cumsum(n_gens, out=gen_ptr[1:])
    sizes = np.zeros(int(gen_ptr[-1]), dtype=np.int64)
    _pack_sizes(pack, block_start, np.ascontiguousarray(gen_ptr[order]), np.ascontiguousarray(n_gens[order]), sizes)
    ent_ptr = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=ent_ptr[1:])
    gens = _segments(gen_ptr[order], n_gens[order])
    gen_mech = np.repeat(order, n_gens[order])
    gen_off = np.repeat(block_start, n_gens[order])
    gen_pos = gen_off + 1 + (gens - gen_ptr[gen_mech]) + 2 * (ent_ptr[gens] - ent_ptr[gen_ptr[gen_mech]])
    ents = _segments(ent_ptr[gens], sizes[gens])
    ent_pos = np.repeat(gen_pos + 1 - 2 * ent_ptr[gens], sizes[gens]) + 2 * ents
    # The blocks are in bin order, so the entries go back to their places in mechanism order.
    ent_tgt = np.zeros(len(ents), dtype=np.int64)
    ent_val = np.zeros(len(ents), dtype=np.int64)
    ent_tgt[ents] = pack[ent_pos]
    values = pack[ent_pos + 1].astype(np.int64)
    if d % 2 == 1:
        # v * 2**32 mod q back to v. Both factors are below 2**31, so the product fits an int64.
        values = values * np.int64(pow(1 << 32, -1, d)) % d
    ent_val[ents] = values
    kept = None
    if len(never):
        kept = np.ones(n_mech, dtype=bool)
        kept[never] = False
    return _replay_arrays(n_gens, sizes, ent_tgt, ent_val, mech_table if is_table.any() else None, tab_info,
                          tab_coef, kept)


@_kernel(nogil=True)
def _pack_sizes(pack, block_start, first_gen, n_gens, sizes):
    """
    Reads the number of entries of every generator of the packed mechanisms from the blocks of `pack`.

    Block k starts at block_start[k] and holds n_gens[k] generators, whose
    counts go to sizes[first_gen[k]] onwards. Each generator is its count
    followed by that many (target, value) pairs (`_sample_plan`).
    """
    for k in range(block_start.shape[0]):
        pos = block_start[k] + 1
        g = first_gen[k]
        for j in range(n_gens[k]):
            n = np.int64(pack[pos])
            sizes[g + j] = n
            pos += 1 + 2 * n


def _fired_lists(fired) -> tuple:
    """
    Checks the layout of the lists of a `FiredMechanisms`, for `_apply_fired`, and returns them as int64 arrays.

    An array with no entries is read as an empty int64 array, whatever its
    dtype, so empty Python lists are accepted.

    Raises:
        ValueError: As `DetectorErrorModel.apply_fired`, for the layout.
    """
    try:
        offsets, mechanism_index, coefficient_offsets, coefficients = fired
    except (TypeError, ValueError):
        raise ValueError("fired must be a FiredMechanisms or four arrays (offsets, mechanism_index, "
                         "coefficient_offsets, coefficients)") from None
    arrays = []
    for name, values in (("offsets", offsets), ("mechanism_index", mechanism_index),
                         ("coefficient_offsets", coefficient_offsets), ("coefficients", coefficients)):
        values = np.asarray(values)
        if values.ndim == 1 and values.size == 0:
            values = np.zeros(0, dtype=np.int64)
        if values.ndim != 1 or values.dtype.kind not in "iu":
            raise ValueError(f"{name} must be a one-dimensional integer array, not an array of dtype "
                             f"{values.dtype} and shape {values.shape}")
        if values.dtype == np.uint64 and len(values) and int(values.max()) > np.iinfo(np.int64).max:
            raise ValueError(f"{name} has an entry above 2**63 - 1")
        arrays.append(np.ascontiguousarray(values, dtype=np.int64))
    offsets, mechanism_index, coefficient_offsets, coefficients = arrays
    for name, ptr, what, size in (("offsets", offsets, "mechanism_index", len(mechanism_index)),
                                  ("coefficient_offsets", coefficient_offsets, "coefficients",
                                   len(coefficients))):
        if not len(ptr) or ptr[0] != 0 or ptr[-1] != size or (np.diff(ptr) < 0).any():
            raise ValueError(f"{name} must start at 0, never decrease and end at the length of {what}, "
                             f"which is {size}")
    if len(coefficient_offsets) != len(mechanism_index) + 1:
        raise ValueError(f"coefficient_offsets needs one entry per fired mechanism and one more, "
                         f"{len(mechanism_index) + 1} in all, not {len(coefficient_offsets)}")
    return offsets, mechanism_index, coefficient_offsets, coefficients


def _apply_fired(fired, dtype, d: int, num_detectors: int, num_observables: int, n_mech: int, load) -> tuple:
    """
    Checks the lists of a `FiredMechanisms` against a model and replays them with `_replay_fired`.

    Shared by `DetectorErrorModel.apply_fired` and
    `CompiledDemSampler.apply_fired`. load() returns the model as
    `_replay_arrays` packs it, and is called only when a mechanism is
    listed. The cost past load() is linear in the length of the lists, the
    generator entries of the listed mechanisms and the rows of the result.

    Raises:
        ValueError: As `DetectorErrorModel.apply_fired` and
            `CompiledDemSampler.apply_fired`.
    """
    offsets, mechanism_index, coefficient_offsets, coefficients = _fired_lists(fired)
    shots = len(offsets) - 1
    det = np.zeros((shots, num_detectors), dtype=dtype)
    obs = np.zeros((shots, num_observables), dtype=dtype)
    bad = np.flatnonzero((mechanism_index < 0) | (mechanism_index >= n_mech))
    if len(bad):
        raise ValueError(f"fired mechanism {int(bad[0])} has index {int(mechanism_index[bad[0]])}, and the "
                         f"model has mechanisms 0 .. {n_mech - 1}")
    if not len(mechanism_index):
        return det, obs
    width, gen_ptr, ent_ptr, ent_tgt, ent_val, mech_table, tab_info, tab_coef, kept = load()
    table_of = mech_table[mechanism_index]
    width = width[mechanism_index]
    given = np.diff(coefficient_offsets)
    bad = np.flatnonzero(given != width)
    if len(bad):
        e = int(bad[0])
        index = int(mechanism_index[e])
        needs = ("1 number, the row of its table" if table_of[e] >= 0
                 else f"{int(width[e])} coefficients, one per generator")
        raise ValueError(f"fired mechanism {e} is mechanism {index}, which needs {needs}, and "
                         f"coefficient_offsets gives it {int(given[e])}")
    if kept is not None:
        bad = np.flatnonzero(~kept[mechanism_index])
        if len(bad):
            e = int(bad[0])
            raise ValueError(f"fired mechanism {e} is mechanism {int(mechanism_index[e])}, which has a generator "
                             "entry and probability 0 or less, so the sampler never fires it and keeps none of "
                             "its entries; DetectorErrorModel.apply_fired replays any mechanism of the model")
    limit = np.repeat(np.where(table_of >= 0, tab_info[np.maximum(table_of, 0), 1] if len(tab_info) else 0, d),
                      width)
    bad = np.flatnonzero((coefficients < 0) | (coefficients >= limit))
    if len(bad):
        c = int(bad[0])
        e = int(np.searchsorted(coefficient_offsets, c, side="right")) - 1
        index = int(mechanism_index[e])
        if table_of[e] >= 0:
            raise ValueError(f"fired mechanism {e} is table mechanism {index} with row "
                             f"{int(coefficients[c])}, and its table has rows 0 .. "
                             f"{int(tab_info[table_of[e], 1]) - 1}")
        raise ValueError(f"fired mechanism {e} (mechanism {index}) has coefficient {int(coefficients[c])}, "
                         f"outside 0 .. {d - 1}")
    _replay_fired(det, obs, d, offsets, mechanism_index, coefficient_offsets, coefficients, gen_ptr, ent_ptr,
                  ent_tgt, ent_val, mech_table, tab_info, tab_coef)
    return det, obs


def _sample_dtype(dtype, d) -> np.dtype:
    """
    The dtype of arrays of sampled residues mod q: checks a given dtype, or picks one for "auto".

    This is the one dtype rule of every sampler that returns residues mod q.
    A dtype must be an integer dtype in native byte order whose largest value
    is at least q - 1. "auto" gives the narrowest of uint8, uint16 and uint32
    that holds q - 1: uint8 up to q = 256, uint16 up to 65536 and uint32
    above, which covers every dimension up to 2**31 - 1.

    The check applies to the dimensions the sampler draws from, 1 to
    2**31 - 1, after int(d), the conversion `_sampler_arrays` makes. A model
    of another dimension, or of one that int() rejects (None, NaN, "x"),
    either has no mechanism, so every value is 0, or fails in
    `_sampler_arrays`. So any integer dtype passes here, and "auto" gives
    int64, the default, when int() rejects q or q - 1 does not fit uint32.

    Args:
        dtype: "auto", or anything np.dtype reads as an integer dtype (np.uint8,
            "int32", int, ...).
        d: The dimension of the model, as it is stored.

    Returns:
        np.dtype: The dtype.

    Raises:
        ValueError: If dtype is not "auto" or an integer dtype in native byte
            order (bool, float, complex, object, str, a structured dtype or a
            value NumPy does not read as a dtype, None included), or if it
            cannot hold q - 1.
    """
    return _cached_sample_dtype(dtype, d, _SAMPLE_DTYPES)


# The table arguments of `_sample_chunks` for a model without a table mechanism.
_NO_TABLES = (np.zeros((0, 5), dtype=np.int64), np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int64),
              np.zeros(0, dtype=np.uint64))


def _sampler_dimension(dem: DetectorErrorModel) -> int:
    d = int(dem.dimension)
    if not 1 <= d <= _MAX_SAMPLE_DIMENSION:
        raise ValueError(f"sample() needs a dimension between 1 and 2**31 - 1, not {d}")
    return d


def _sampler_arrays(dem: DetectorErrorModel, flat: list | None = None) -> tuple:
    """
    Checks a model that has mechanisms and packs it for `_sample_chunks`.

    Returns (cost, args): the estimated work per shot, and the arguments of
    `_sample_chunks` after `states`, which are the same for every block.
    A list given as `flat` gets three items appended: (mech_prob, n_gens,
    sizes) of `DetectorErrorModel._flatten`, for fault-count sampling, or
    (mech_prob, has_entries) when the native plan (`_native_sampler_plan`)
    packed the model, (info_mech, always_mech, num_coefficients) for the fired lists, and
    (never, loose_mech, loose_table) for `CompiledDemSampler.apply_fired`.
    never holds the mechanisms with a generator entry that have no block
    in `pack` (probability 0 or less), and loose_table[i] is the table of
    table mechanism loose_mech[i], which has no block either. Both are
    usually empty, and the replay reads everything else from `pack`.
    info_mech[k] and always_mech[i] are the indices into `dem.mechanisms`
    of the k-th binned and the i-th always-on mechanism of `_sample_plan`,
    and num_coefficients[m] is how many numbers mechanism m draws when it
    fires: its rank, or 1 (the row) for a table mechanism.

    Raises:
        ValueError: As `DetectorErrorModel.sample`.
    """
    d = _sampler_dimension(dem)
    native = _native_sampler_plan(dem, d, flat)
    if native is not None:
        return native
    return _python_sampler_arrays(dem, d, flat)


def _python_sampler_arrays(dem: DetectorErrorModel, d: int, flat: list | None) -> tuple:
    """Pack after a native miss without reading the mechanisms through the native reader again."""
    mech_prob, n_gens, sizes, ent_tgt, ent_val = dem._flatten()
    tables = dem._table_arrays()
    if flat is not None:
        flat.append((mech_prob, n_gens, sizes))
    n_targets = dem.num_detectors + dem.num_observables
    montgomery = d % 2 == 1
    # int32 pack entries halve the sampler's memory traffic; they hold targets below n_targets and
    # residues below q.
    pack_dtype = np.int32 if n_targets <= np.iinfo(np.int32).max else np.int64
    pack, info, always_off, bin_ptr, bin_pmax, bin_log_keep, cost, order = _shared_sample_plan(
        mech_prob, n_gens, sizes, ent_tgt, ent_val, d, montgomery, pack_dtype,
        None if tables is None else tables[0])
    if flat is not None:
        num_coefficients = n_gens if tables is None else np.where(tables[0] >= 0, 1, n_gens)
        flat.append((np.ascontiguousarray(order[:len(info)]), np.ascontiguousarray(order[len(info):]),
                     np.ascontiguousarray(num_coefficients, dtype=np.int64)))
        # The mechanisms without a block in `pack`: those that have an entry, and the tables of the others.
        packed = np.zeros(len(n_gens), dtype=bool)
        packed[order] = True
        loose = np.flatnonzero(~packed)
        gen_ptr = np.zeros(len(n_gens) + 1, dtype=np.int64)
        np.cumsum(n_gens, out=gen_ptr[1:])
        ent_ptr = np.zeros(len(sizes) + 1, dtype=np.int64)
        np.cumsum(sizes, out=ent_ptr[1:])
        never = loose[ent_ptr[gen_ptr[loose + 1]] > ent_ptr[gen_ptr[loose]]]
        loose_table = loose[tables[0][loose] >= 0] if tables is not None else np.zeros(0, dtype=np.int64)
        flat.append((never, loose_table, tables[0][loose_table] if tables is not None else loose_table))
    # Every block draws one skip per bin, and each shot scans a bitmap of the bins.
    cost += len(bin_pmax) / _SAMPLE_CHUNK
    # -q^-1 mod 2**32 for Montgomery multiplication (odd q); 0 selects plain % for even q.
    nprime = np.uint64((-pow(d, -1, 1 << 32)) % (1 << 32) if montgomery else 0)
    thresh = np.uint64((1 << 32) % d)
    args = (bin_ptr, bin_pmax, bin_log_keep, info, info.view(np.float64), always_off, pack, d, thresh, nprime)
    return cost, args + (_NO_TABLES if tables is None else tables[1:])


_NO_LOOSE = np.zeros(0, dtype=np.int64)


def _native_sampler_plan(dem: DetectorErrorModel, d: int, flat: list | None = None, direct=None):
    """
    `_sampler_arrays` of a model from sdim._native's `dem_sampler_setup`, or None: the same arrays,
    value for value and dtype for dtype, and the same items appended to `flat`. For a direct
    walk with matching detector and observable counts, return the core instead of its arrays.

    None when there is no native module or the model is one that `_sampler_arrays` raises on or
    packs otherwise (tables, probabilities or entries that are not Python floats and ints, a
    target out of range, a NaN), which then goes through its own steps.
    """
    mechs = dem.mechanisms
    n_targets = dem.num_detectors + dem.num_observables
    if type(mechs) is not list or type(n_targets) is not int or not 0 <= n_targets < 1 << 62:
        return None
    native = _backend._native()
    if native is None:
        return None
    constants = _MONTGOMERY.get(d) or _montgomery(d)
    if direct is not None and hasattr(native, "dem_sampler_direct"):
        nd, no, prepare_walk = direct
        if nd >= 0 and no >= 0 and nd + no == n_targets:
            return native.dem_sampler_direct(mechs, ErrorMechanism, d, nd, no, n_targets <= _INT32_MAX,
                                             _LOG_KEEP_CACHE, _log_keep, _SAMPLE_CHUNK, constants,
                                             _NO_TABLES, _NO_LOOSE, prepare_walk)
    # (thresh, nprime) as above, the bins' _cached_log_keep and the cost of the bins added.
    return native.dem_sampler_setup(mechs, ErrorMechanism, d, n_targets, n_targets <= _INT32_MAX, _LOG_KEEP_CACHE,
                                    _log_keep, _SAMPLE_CHUNK, constants, _NO_TABLES, _NO_LOOSE, flat)


_INT32_MAX = int(np.iinfo(np.int32).max)


def _native_sampler_core(dem: DetectorErrorModel, seed, chain: bool = False):
    """
    The DemSamplerCore of sdim._native for a model with mechanisms, or None.

    The core holds what `_native_sampler_plan` returns and appends to `flat` (made as Python arrays
    by its `arrays` and `flat` on demand, the same arrays), the DemWalkPlan of those arrays, and the
    stream key of `seed` when it is an int in [0, 2**64) (else the caller sets it). With `chain`, the
    plan is that of the chain walk (`sdim.dem_chain`) instead. None where `_native_sampler_plan` is,
    and where the dimension is one `_sampler_arrays` raises on or the native walk is missing; the
    caller then takes `_sampler_arrays`' steps.
    """
    mechs = dem.mechanisms
    num_detectors, num_observables = dem.num_detectors, dem.num_observables
    d = dem.dimension
    if (type(mechs) is not list or type(num_detectors) is not int or type(num_observables) is not int
            or type(d) is not int or not 1 <= d <= _MAX_SAMPLE_DIMENSION
            or not 0 <= num_detectors + num_observables < 1 << 62 or num_detectors < 0 or num_observables < 0):
        return None
    native = _backend._native()
    if native is None or _native_walk() is None:
        return None
    constants = _MONTGOMERY.get(d) or _montgomery(d)
    return native.dem_sampler_core(mechs, ErrorMechanism, d, num_detectors, num_observables,
                                   num_detectors + num_observables <= _INT32_MAX, _LOG_KEEP_CACHE, _log_keep,
                                   _SAMPLE_CHUNK, constants, _NO_TABLES, _NO_LOOSE, seed, chain)


# (thresh, nprime) of _sampler_arrays by dimension.
_MONTGOMERY: dict = {}


def _montgomery(d: int) -> tuple:
    """(thresh, nprime) of `_sampler_arrays` for dimension q, kept in `_MONTGOMERY`."""
    montgomery = d % 2 == 1
    nprime = np.uint64((-pow(d, -1, 1 << 32)) % (1 << 32) if montgomery else 0)
    thresh = np.uint64((1 << 32) % d)
    if len(_MONTGOMERY) >= 256:
        _MONTGOMERY.clear()
    constants = _MONTGOMERY[d] = (thresh, nprime)
    return constants


# The attributes CompiledDemSampler.__init__ sets, in its order, which `dem_sampler_new` sets too.
_SAMPLER_FIELDS = ("_dtype", "_num_detectors", "_num_observables", "_fast", "_core", "_arrays_made", "_flat_made",
                   "_live", "_walk", "_stream", "_fault_count_args", "_fault_count_made", "_dimension", "_replay",
                   "_next_block", "_rest", "_rest_fired", "_scratch_made", "_lock", "_made_lock")
# The tuple `ctx` of sdim._native's dem_sampler_new, made on first use.
_NATIVE_SAMPLER_CONTEXT = None
# The same for the class of the chain walk.
_NATIVE_CHAIN_CONTEXT = None


def _native_compiled_sampler(dem: DetectorErrorModel, seed: int, dtype):
    """
    CompiledDemSampler(dem, seed, dtype) made by sdim._native in one call, for an int seed in [0, 2**64), or None.

    The sampler is the one __init__ makes, attribute for attribute. None where `_native_sampler_core`
    is, and for a model without mechanisms; the caller then makes it with __init__. Raises what
    `_sample_dtype`, the first step of __init__, raises.
    """
    global _NATIVE_SAMPLER_CONTEXT, _NATIVE_CHAIN_CONTEXT
    d = dem.dimension
    dt = _sample_dtype(dtype, d)
    mechs = dem.mechanisms
    num_detectors, num_observables = dem.num_detectors, dem.num_observables
    if (type(mechs) is not list or not mechs or type(num_detectors) is not int or type(num_observables) is not int
            or type(d) is not int or not 1 <= d <= _MAX_SAMPLE_DIMENSION
            or not 0 <= num_detectors + num_observables < 1 << 62 or num_detectors < 0 or num_observables < 0):
        return None
    native = _backend._native()
    if native is None or _native_walk() is None:
        return None
    chain = _CHAIN_STREAM
    ctx = _NATIVE_CHAIN_CONTEXT if chain else _NATIVE_SAMPLER_CONTEXT
    if ctx is None:
        sampler_type = CompiledDemSampler
        if chain:
            from ._dem_chain_sampler import ChainDemSampler as sampler_type
        # Made whole, then published in one step.
        ctx = (sampler_type, _BlockStream, (0, _NO_STATES), ErrorMechanism, _LOG_KEEP_CACHE, _log_keep,
               _SAMPLE_CHUNK, _NO_TABLES, _NO_LOOSE, threading.Lock, _SAMPLER_FIELDS, ("_key", "_ahead", "_kept"), 64)
        if chain:
            _NATIVE_CHAIN_CONTEXT = ctx
        else:
            _NATIVE_SAMPLER_CONTEXT = ctx
    return native.dem_sampler_new(ctx, mechs, d, num_detectors, num_observables,
                                  num_detectors + num_observables <= _INT32_MAX, _MONTGOMERY.get(d) or _montgomery(d),
                                  seed, dt, chain)


_native_walk_module = None
# The DemWalkPlan of each sampler's `pack` array, by id, while the array lives.
_native_walk_plans: dict = {}


def _native_walk():
    """
    sdim._native with the tables of `sdim._geometric` handed over, for its `dem_walk`, or None.

    `dem_walk` is `_sample_chunks` and `_sample_chunks_bits` in C++: the same random numbers in
    the same order and the same binary64 operations, so the same rows byte for byte. It returns
    False, having written nothing, for arrays it does not take, and the numba kernel runs then.
    """
    global _native_walk_module
    if _native_walk_module is None:
        from ._backend import _native
        from . import _geometric
        from .dem_fast import _INV_C, _LN2, _LN_C
        native = _native()
        if native is None or not hasattr(native, "dem_walk"):
            _native_walk_module = False
        else:
            native.dem_walk_tables(_LN_C, _geometric._LN_C_LO, _INV_C, _geometric._INV_K_HI, _geometric._INV_K_LO,
                                   float(_LN2), float(_geometric._LN2_LO))
            _native_walk_module = native
    return _native_walk_module or None


def _native_walk_plan(native, info, pack, tab_info, always_off, bin_ptr, d, keep: bool = True):
    """
    The `DemWalkPlan` of a sampler's arrays, or None when `dem_walk` does not take them.

    With `keep`, a plan is made once per `pack` array and kept until the array is freed: its
    per-mechanism records cost a pass over the mechanisms.  A compiled sampler keeps its own.
    """
    if not keep:
        return native.dem_walk_plan(info, pack, tab_info, always_off, bin_ptr, int(d))
    key = id(pack)
    entry = _native_walk_plans.get(key)
    if entry is not None and entry[0]() is pack:
        return entry[1]
    plan = native.dem_walk_plan(info, pack, tab_info, always_off, bin_ptr, int(d))
    ref = weakref.ref(pack, lambda _, key=key: _native_walk_plans.pop(key, None))
    _native_walk_plans[key] = (ref, plan)
    return plan


def _native_magic_walk(axes, pack, d, tab_info):
    if (d == 2 and not len(tab_info) and pack.dtype == np.int32 and axes[0] <= 128
            and axes[-1] <= 64 and len(axes[3]) <= 256 and hasattr(_backend._native(), "magic_walk")):
        return _native_walk()
    return None


def _small_table_shifts(info, always_off, pack, d, tab_info, tab_coef, width, dtype):
    """Precompute a single table's effects or the sum of fixed effects, bounding both work and storage."""
    if not 0 < len(pack) <= 4096 or width > 4096:
        return None
    if len(info) and (len(info) != 1 or len(always_off)):
        return None
    starts = info[:, 0] if len(info) else always_off
    tables = -1 - pack[starts].astype(np.int64)
    if (tables < 0).any():
        return None
    tb = int(tables[0])
    rows = int(tab_info[tb, 1])
    if len(starts) > 1 and (tab_info[tables, 1] != 1).any():
        return None
    if rows * max(width, len(pack)) > 4096:
        return None
    # Odd dimensions store v * 2**32 mod d. Use Python integers for the products and sums.
    scale = pow(1 << 32, -1, d) if d % 2 else 1
    shifts = np.zeros((rows, width), dtype=dtype)
    words = pack.tolist()
    for start, table in zip(starts.tolist(), tables.tolist()):
        base, rank = map(int, tab_info[table, 2:4])
        for r in range(rows):
            pos = start + 1
            for g in range(rank):
                a = int(tab_coef[base + r * rank + g]) * scale % d
                size = words[pos]
                pos += 1
                for _ in range(size):
                    t = words[pos]
                    shifts[r, t] = (int(shifts[r, t]) + a * words[pos + 1]) % d
                    pos += 2
    return tb, shifts


@_kernel(nogil=True)
def _sample_table_chunks(c_lo, c_hi, states, lk, tb, tab_info, tab_keep, tab_alias, shifts, det, obs):
    """The dense legacy walk with one mechanism, no thinning and precomputed shifts."""
    nd = det.shape[1]
    for c in range(c_lo, c_hi):
        s0, s1, s2, s3 = states[c, 0], states[c, 1], states[c, 2], states[c, 3]
        lo = c * _SAMPLE_CHUNK
        end = min(lo + _SAMPLE_CHUNK, len(det))
        # A bin draws an initial skip, then the *next* skip before each alias draw.
        # Always-on mechanisms (lk == 0) draw no skips.
        shot = lo - 1
        while shot < end:
            following = shot + 1
            if lk != 0.0:
                r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                remaining = end - following
                skip = _skip_unit(_open_unit(r), lk, remaining)
                following = following + np.int64(skip) if skip < remaining else end
            if shot >= lo:
                row, s0, s1, s2, s3 = _table_row(tab_info, tab_keep, tab_alias, tb, s0, s1, s2, s3)
                for j in range(nd):
                    det[shot, j] = shifts[row, j]
                for j in range(obs.shape[1]):
                    obs[shot, j] = shifts[row, nd + j]
            shot = following


def _draw_blocks(arrays: tuple, stream: _BlockStream, first: int, det, obs, axes: tuple | None = None,
                 bits: int | None = None, walk: list | None = None, core=None) -> int:
    """
    Fills det and obs, zero arrays with one row per shot, from blocks first, first + 1, ... of a stream.

    `arrays` is what `_sampler_arrays` returns, and `stream` gives the
    blocks' random states. A last block of k < 256 rows gets the first k
    rows of the whole block, since the kernel finishes each shot before the
    next and draws nothing for the shots past its end. With `axes`, the
    live axes of a magic model (`sdim.magic.MagicSampler`), the blocks are
    drawn by `magic_walk` for supported qubit models and by `_sample_chunks_magic`
    otherwise. With `bits`, the number of detectors of a model at q = 2,
    det and obs are bit-packed uint8 rows (see `_bit_packed_rows`). The native
    walk can write them directly. Without `axes`, the packed fallback is
    `_sample_chunks_bits`. Otherwise the plain dense blocks are
    drawn by `_sample_chunks`. `walk`, a one-item list kept with `arrays`,
    keeps their DemWalkPlan for the next calls. With `core`, the sampler's
    sdim._native DemSamplerCore, `arrays` is None: the core draws the blocks
    in the single call of dem_walk below when it makes one, and gives the
    arrays otherwise.

    Returns:
        int: The block after the last one used.
    """
    if core is not None:
        shots = det.shape[0]
        n_chunks = -(-shots // _SAMPLE_CHUNK)
        if n_chunks <= 1 or shots * core.cost <= _SAMPLE_PARALLEL_WORK or _thread_count() <= 1:
            if core.draw(det, obs, stream.states(first, n_chunks), n_chunks, -1 if bits is None else bits,
                         _backend.native_isa()):
                return first + n_chunks
        arrays = core.arrays()
    cost, (bin_ptr, bin_pmax, bin_log_keep, info, info_p, always_off, pack, d, thresh, nprime, tab_info, tab_keep,
           tab_alias, tab_coef) = arrays
    shots = det.shape[0]
    n_chunks = -(-shots // _SAMPLE_CHUNK)
    states = stream.states(first, n_chunks)
    n_threads = _sample_threads(n_chunks, shots, cost)
    n_tasks = min(n_chunks, n_threads * _SAMPLE_TASKS_PER_THREAD) if n_threads > 1 else 1
    native = _native_walk() if axes is None else _native_magic_walk(axes, pack, d, tab_info)
    plan = None
    if native is not None:
        plan = None if walk is None else walk[0]
        if plan is None:
            plan = _native_walk_plan(native, info, pack, tab_info, always_off, bin_ptr, d, walk is None)
            if walk is not None:
                # Made whole before it is kept, so another thread sees None or the plan.
                walk[0] = False if plan is None else plan
        elif plan is False:
            plan = None
        isa = _backend.native_isa()
        if axes is None and n_tasks == 1 and plan is not None and native.dem_walk(
                plan, 0, n_chunks, det, obs, _SAMPLE_CHUNK, states, bin_ptr, bin_pmax, bin_log_keep, always_off, pack,
                d, int(thresh), int(nprime), tab_info, tab_keep, tab_alias, tab_coef, -1 if bits is None else bits,
                isa):
            return first + n_chunks
    bounds = [n_chunks * i // n_tasks for i in range(n_tasks + 1)]
    if native is None and axes is None and bits is None and len(tab_info):
        nd = det.shape[1]
        table = _small_table_shifts(info, always_off, pack, d, tab_info, tab_coef, nd + obs.shape[1], det.dtype)
        if table is not None:
            tb, shifts = table
            if len(always_off) and len(shifts) == 1:
                det[:] = shifts[0, :nd]
                obs[:] = shifts[0, nd:]
            else:
                lk = bin_log_keep[0] if len(info) else 0.0

                def draw_table(i):
                    _sample_table_chunks(bounds[i], bounds[i + 1], states, lk, tb, tab_info, tab_keep, tab_alias,
                                         shifts, det, obs)

                _run_tasks(draw_table, n_tasks, n_threads)
            return first + n_chunks
    if bits is not None and axes is None:
        kernel, extra = _sample_chunks_bits, (np.int64(bits),)
    else:
        kernel, extra = (_sample_chunks, ()) if axes is None else (_sample_chunks_magic, axes)

    def task(i):
        if axes is not None and plan is not None and native.magic_walk(
                plan, bounds[i], bounds[i + 1], det, obs, _SAMPLE_CHUNK, states, bin_ptr, bin_pmax, bin_log_keep,
                always_off, pack, axes, isa, -1 if bits is None else bits):
            return
        if axes is not None and bits is not None:
            # Declined spans still need rotations and their own block states.
            start, stop = bounds[i], bounds[i + 1]
            lo, hi = start * _SAMPLE_CHUNK, min(shots, stop * _SAMPLE_CHUNK)
            dense_det = np.zeros((hi - lo, bits), dtype=np.uint8)
            dense_obs = np.zeros((hi - lo, axes[0] - bits), dtype=np.uint8)
            kernel(0, stop - start, dense_det, dense_obs, _SAMPLE_CHUNK, states[start:stop], bin_ptr, bin_pmax,
                   bin_log_keep, info, info_p, always_off, pack, d, thresh, nprime, tab_info, tab_keep, tab_alias,
                   tab_coef, *extra)
            det[lo:hi] = _bit_packed_rows(dense_det)
            obs[lo:hi] = _bit_packed_rows(dense_obs)
            return
        if axes is None and plan is not None and native.dem_walk(
                plan, bounds[i], bounds[i + 1], det, obs, _SAMPLE_CHUNK, states, bin_ptr, bin_pmax, bin_log_keep,
                always_off, pack, d, int(thresh), int(nprime), tab_info, tab_keep, tab_alias, tab_coef,
                -1 if bits is None else bits, isa):
            return
        kernel(bounds[i], bounds[i + 1], det, obs, _SAMPLE_CHUNK, states, bin_ptr, bin_pmax, bin_log_keep, info,
               info_p, always_off, pack, d, thresh, nprime, tab_info, tab_keep, tab_alias, tab_coef, *extra)

    _run_tasks(task, n_tasks, n_threads)
    return first + n_chunks


def _draw_blocks_fired(arrays: tuple, fired_arrays: tuple, stream: _BlockStream, first: int, det, obs) -> tuple:
    """
    `_draw_blocks` that also lists the mechanisms that fired.

    `fired_arrays` is (info_mech, always_mech, num_coefficients) of
    `_sampler_arrays`. The rows are the rows of `_draw_blocks` for the same
    arguments: `_sample_chunks_fired` draws the same stream as
    `_sample_chunks`. Each task returns the lists of its own blocks, sorted
    by mechanism index within a shot, and the tasks' lists are joined in
    block order, so the result does not depend on the number of threads.

    Returns:
        tuple[int, FiredMechanisms]: The block after the last one used, and
            the fired lists of the rows of det.
    """
    cost, args = arrays
    info_mech, always_mech, num_coefficients = fired_arrays
    shots = det.shape[0]
    n_chunks = -(-shots // _SAMPLE_CHUNK)
    states = stream.states(first, n_chunks)
    n_threads = _sample_threads(n_chunks, shots, cost)
    n_tasks = min(n_chunks, n_threads * _SAMPLE_TASKS_PER_THREAD) if n_threads > 1 else 1
    bounds = [n_chunks * i // n_tasks for i in range(n_tasks + 1)]
    parts = [None] * n_tasks

    def task(i):
        counts, mechanism_index, coefficients = _sample_chunks_fired(
            bounds[i], bounds[i + 1], det, obs, _SAMPLE_CHUNK, states, *args, info_mech, always_mech)
        _fired_in_index_order(counts, mechanism_index, coefficients, num_coefficients)
        parts[i] = (counts, mechanism_index, coefficients)

    _run_tasks(task, n_tasks, n_threads)
    if n_tasks > 1:
        parts = [tuple(np.concatenate(column) for column in zip(*parts))]
    return first + n_chunks, _fired_from_counts(*parts[0], num_coefficients)


def _draw_blocks_sparse(arrays: tuple, fired_arrays: tuple, stream: _BlockStream, first: int, obs,
                        scratch: _ScratchRows, record: bool) -> tuple:
    """
    `_draw_blocks` with sparse detector rows, and the fired lists when `record` is True.

    obs is a zero array with one row per shot, which receives the
    observables. The shots are those of `_draw_blocks` for the same
    blocks: `_sample_chunks_sparse` draws the same stream as
    `_sample_chunks`. Each task uses one scratch row of `scratch` while it
    runs and returns the rows of its own blocks, and the tasks' rows are
    joined in block order, so the result does not depend on the number of
    threads. A task's buffers start at the non-zero count per shot of the
    previous call (`scratch.nonzero_rate`) times its shots, with 10% to
    spare, so they rarely grow, and the caller's `_join_sparse` is the one
    copy of the rows.

    Returns:
        tuple[int, list[SparseDetectors], FiredMechanisms | None]: The block
            after the last one used, the sparse rows of each task in block
            order, as views of the kernels' buffers that `_join_sparse`
            copies once, and the fired lists (None without `record`).
    """
    cost, args = arrays
    info_mech, always_mech, num_coefficients = fired_arrays
    shots = obs.shape[0]
    n_chunks = -(-shots // _SAMPLE_CHUNK)
    states = stream.states(first, n_chunks)
    n_threads = _sample_threads(n_chunks, shots, cost)
    n_tasks = min(n_chunks, n_threads * _SAMPLE_TASKS_PER_THREAD) if n_threads > 1 else 1
    bounds = [n_chunks * i // n_tasks for i in range(n_tasks + 1)]
    parts = [None] * n_tasks

    rate = scratch.nonzero_rate

    kernel = _sample_chunks_sparse_fired if record else _sample_chunks_sparse

    def task(i):
        row = scratch.take()
        rows = min(shots, bounds[i + 1] * _SAMPLE_CHUNK) - bounds[i] * _SAMPLE_CHUNK
        try:
            # Numba 0.57 loses the prefix of a tuple's type fingerprint when it grows past
            # 40 bytes. Keep the four detector buffers separate from the small *extra tuple
            # so models with different accumulator dtypes always dispatch to the right code.
            out = kernel(bounds[i], bounds[i + 1], row[:4], obs, _SAMPLE_CHUNK, states, *args, info_mech, always_mech,
                         row[4], int(1.1 * rate * rows))
        finally:
            scratch.give(row)
        if record:
            _fired_in_index_order(out[3], out[4], out[5], num_coefficients)
        parts[i] = out

    _run_tasks(task, n_tasks, n_threads)
    rows = [_sparse_from_counts(*part[:3]) for part in parts]
    scratch.nonzero_rate = sum(len(part.value) for part in rows) / shots
    fired = None
    if record:
        fired_parts = [part[3:] for part in parts]
        if n_tasks > 1:
            fired_parts = [tuple(np.concatenate(column) for column in zip(*fired_parts))]
        fired = _fired_from_counts(*fired_parts[0], num_coefficients)
    return first + n_chunks, rows, fired


# ---------------------------------------------------------------------------
# Unit-response compilation


@dataclass
class NoiseLocation:
    """
    One N1 or N2 gate and the detector responses of its unit faults.

    Attributes:
        ir_index (int): Position of the gate in the program IR.
        gate_id (int): 17 for N1, 18 for N2.
        qudits (tuple): Qudits the gate acts on (a negative index as the qudit it counts back to).
        channel (str): "d", "f" or "p" for N1, and "d2" for N2. A gate with a
            general Pauli channel (`pauli_probs`, or `prob_dist` on N2) has
            "table" for N1 and "table2" for N2. A gate with class keys has one
            entry per subgroup of its split, and its channel is the class key
            of the subgroup's coordinates, such as "X*Z*" or "Z*,Z*".
        probability (float): The gate's `prob` parameter. For a table gate,
            the total of its table, and for a subgroup of a gate with class
            keys, its pi_T.
        subgroup_probability (float): Probability of the equivalent subgroup
            mechanism. For a table gate, the total of its table again, and for
            a subgroup of a gate with class keys, its pi_T again.
        responses (list[dict[int, int]]): Sparse response of each unit fault. The
            order is X then Z on each qudit, with only X for "f" and only Z for "p",
            and only the coordinates of the subgroup for a gate with class keys.
            Each dict lists its targets in increasing order.
        source (str): Name of the gate as written in DEM files.
        table (PauliTable, optional): The table of a table gate, whose
            coordinates are in the order of `responses`. None for the others.
    """
    ir_index: int
    gate_id: int
    qudits: tuple
    channel: str
    probability: float
    subgroup_probability: float
    responses: list
    source: str
    table: PauliTable | None = None


@dataclass
class CompiledResponses:
    """
    Output of `compile_unit_responses`.

    Attributes:
        num_detectors (int): Number of detectors.
        num_observables (int): Number of logical observables.
        detector_labels (list[str]): Label of each detector.
        observable_labels (list[str]): Label of each logical observable.
        locations (list[NoiseLocation]): One entry per N1/N2 gate, in circuit order,
            except that a gate with class keys has one entry per subgroup of its split.
    """
    num_detectors: int
    num_observables: int
    detector_labels: list
    observable_labels: list
    locations: list


# A product of two polynomials is only expanded when their numbers of terms multiply to at most
# this, counted after Fermat reduction and merging like terms; a larger one stops the symbolic call
# (see `_symbolic_coefficients`). This bounds the work for products and powers of long sums.
_MAX_PRODUCT_TERMS = 4096


class _TooManyTerms(TypeError):
    """A product that `_Polynomial` refuses to expand, see `_MAX_PRODUCT_TERMS`."""


@functools.lru_cache(maxsize=64)
def _fermat_period(d: int) -> int:
    """q - 1 if q is prime, else 0. For prime q, x ** e = x ** ((e - 1) % (q - 1) + 1) on Z_q for every e >= 1."""
    return d - 1 if _is_prime(d) else 0


def _powers(m) -> tuple:
    """A monomial of `_Polynomial.c` as its tuple of (position, exponent) pairs."""
    return ((m, 1),) if type(m) is int else m


def _monomial_product(a: tuple, b: tuple, period: int):
    """
    The `_Polynomial.c` key of the product of two monomials given as (position, exponent) pairs.

    With period = q - 1 (prime q) exponents are reduced to 1 .. q - 1, which keeps the function
    on Z_q the same, since x ** q = x there.
    """
    powers = dict(a)
    for j, e in b:
        e += powers.get(j, 0)
        powers[j] = (e - 1) % period + 1 if period else e
    m = tuple(sorted(powers.items()))
    return m[0][0] if len(m) == 1 and m[0][1] == 1 else m


class _Polynomial:
    """
    A polynomial k + s * (sum of c[m] * m over monomials m in the records), coefficients mod q.

    `_detector_coefficients` calls a compiled detector expression once, on a
    `_Records` sequence of these. The operations below are the only ones
    defined, and each one turns values congruent mod q to its operands into a
    value congruent mod q to its result: + and -, *, ** by a non-negative
    integer constant, and % by a non-zero multiple of q. So when the call
    succeeds, the expression is congruent mod q to the returned polynomial for
    every integer input. Any other operation raises TypeError, and the caller
    falls back to evaluating the expression on numbers.

    c is a sparse dict {monomial: non-zero coefficient}. The monomial rec[j - 1]
    is the int j (1 .. n), and one of degree 2 or more is the sorted tuple of
    its (j, exponent) pairs. For prime q every exponent stays in 1 .. q - 1
    (x ** q = x on Z_q), and two such polynomials with the same values on
    Z_q^n are the same polynomial, so the expression is affine on Z_q^n exactly
    when no monomial of degree 2 or more is left. The scale s is a unit mod q.

    In the expressions this is used on (straight-line arithmetic, see
    `_is_straight_line_arithmetic`) every value is used exactly once, and
    `_Records` hands out a new polynomial for every rec[j], so an operation may
    reuse its operands: a sum adds the smaller dict into the larger one, and
    negation and multiplication by a constant only change k and s. An
    expression over many records (an observable that reads every round, say)
    thus costs time about linear in its length, where dense coefficient tuples
    cost its length times the number of records. Products and powers of
    polynomials with records in both factors are expanded into new ones.
    """

    __slots__ = ("k", "s", "c", "n", "d")

    def __init__(self, k: int, s: int, c: dict, n: int, d: int):
        self.k = k
        self.s = s
        self.c = c
        self.n = n
        self.d = d

    def coefficients(self):
        """
        The dense tuple (c_0, c_1, ..., c_n) mod q, c_0 being the constant term, or None if a
        monomial of degree 2 or more is left.
        """
        out = [0] * (self.n + 1)
        out[0] = self.k
        s, d = self.s, self.d
        for m, v in self.c.items():
            if type(m) is not int:
                return None
            out[m] = v * s % d
        return tuple(out)

    def _form(self, other):
        if type(other) is _Polynomial and other.n == self.n:
            return other
        if type(other) is int:
            return _Polynomial(other % self.d, 1, {}, self.n, self.d)
        raise TypeError("not a polynomial operation")

    def _scaled(self, m: int):
        """The polynomial times the constant m, in place."""
        d = self.d
        self.k = self.k * m % d
        s = self.s * m % d
        if s == 0:
            self.c, self.s = {}, 1
        elif math.gcd(s, d) != 1:
            # Composite q only: a non-unit scale could turn entries into zeros, so apply it now.
            self.c = {j: v * s % d for j, v in self.c.items() if v * s % d}
            self.s = 1
        else:
            self.s = s
        return self

    def _product(self, other):
        """The product with another polynomial, expanded into a new one; neither factor changes."""
        if len(self.c) * len(other.c) > _MAX_PRODUCT_TERMS:
            raise _TooManyTerms("too many terms to expand")
        d = self.d
        period = _fermat_period(d)
        # (k1 + A)(k2 + B) = k1 k2 + k2 A + k1 B + A B
        c = {}
        for poly, k in ((self, other.k), (other, self.k)):
            if k:
                for m, v in poly.c.items():
                    c[m] = (c.get(m, 0) + v * poly.s * k) % d
        b = [(_powers(m), v * other.s % d) for m, v in other.c.items()]
        for m, v in self.c.items():
            a, v = _powers(m), v * self.s % d
            for bm, w in b:
                key = _monomial_product(a, bm, period)
                c[key] = (c.get(key, 0) + v * w) % d
        return _Polynomial(self.k * other.k % d, 1, {m: v for m, v in c.items() if v}, self.n, d)

    def __add__(self, other):
        other = self._form(other)
        if other is self:
            return self._scaled(2)
        big, small = (self, other) if len(self.c) >= len(other.c) else (other, self)
        d = self.d
        big.k = (big.k + small.k) % d
        if small.c:
            # small's entries in big's scale; m is a unit, so every term it adds is non-zero.
            m = small.s * pow(big.s, -1, d) % d
            c = big.c
            for j, v in small.c.items():
                x = (c.get(j, 0) + v * m) % d
                if x:
                    c[j] = x
                else:
                    del c[j]
        return big

    __radd__ = __add__

    def __sub__(self, other):
        other = self._form(other)
        if other is self:
            return self._scaled(0)
        return self + other._scaled(-1)

    def __rsub__(self, other):
        return self._scaled(-1) + other

    def __neg__(self):
        return self._scaled(-1)

    def __pos__(self):
        return self

    def __mul__(self, other):
        if type(other) is int:
            return self._scaled(other)
        if type(other) is _Polynomial and other.n == self.n:
            if not other.c:
                return self._scaled(other.k)
            if not self.c:
                return other._scaled(self.k)
            return self._product(other)
        raise TypeError("not a polynomial operation")

    __rmul__ = __mul__

    def __pow__(self, e, mod=None):
        if type(e) is not int or e < 0 or mod is not None:
            raise TypeError("not a polynomial operation")
        d = self.d
        if e == 0 or not self.c:
            return _Polynomial(pow(self.k, e, d), 1, {}, self.n, d)
        period = _fermat_period(d)
        if period:
            # Every function f on Z_q^n has f ** q = f (Fermat), so only e mod q - 1 matters.
            e = (e - 1) % period + 1
        result, power = None, self
        while True:
            if e & 1:
                result = power if result is None else result._product(power)
            e >>= 1
            if not e:
                return result
            power = power._product(power)

    def __mod__(self, other):
        if type(other) is int and other != 0 and other % self.d == 0:
            return self
        raise TypeError("not a polynomial operation")

    # Anything that could branch on a value or turn it into something else is refused.
    def _refuse(self, *args):
        raise TypeError("not a polynomial operation")

    __bool__ = __index__ = __int__ = __float__ = __str__ = __format__ = _refuse
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _refuse
    __hash__ = None


class _Records:
    """The `rec` argument of the symbolic call: each rec[j] is a new polynomial 1 * rec[j], as a list would index."""

    __slots__ = ("n", "d")

    def __init__(self, n: int, d: int):
        self.n = n
        self.d = d

    def __len__(self):
        return self.n

    def __getitem__(self, j):
        if type(j) is not int:
            raise TypeError("not a polynomial operation")
        if j < 0:
            j += self.n
        if not 0 <= j < self.n:
            raise IndexError("record index out of range")
        return _Polynomial(0, 1, {j + 1: 1} if self.d > 1 else {}, self.n, self.d)


# Bytecode a detector expression may contain for the single symbolic evaluation: loading the
# record list and integer constants, indexing, unary minus, and the binary operators +, -, *, **
# and %. Anything else (calls, names, branches, comparisons, ...) takes the numeric path.
_ARITHMETIC_OPNAMES = frozenset({
    "RESUME", "NOP", "CACHE", "EXTENDED_ARG", "RETURN_VALUE",
    "LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW",
    "LOAD_FAST_BORROW_LOAD_FAST_BORROW", "LOAD_CONST", "LOAD_SMALL_INT", "LOAD_COMMON_CONSTANT",
    "BINARY_SUBSCR", "UNARY_NEGATIVE", "BINARY_OP",
    "BINARY_ADD", "BINARY_SUBTRACT", "BINARY_MULTIPLY", "BINARY_MODULO",
})
_ARITHMETIC_BINARY_OPS = frozenset({"+", "-", "*", "**", "%", "[]"})


_CALL_OPNAMES = frozenset({"LOAD_GLOBAL", "PUSH_NULL", "PRECALL", "CALL"})


def _opcodes(names) -> bytes:
    """The opcodes this Python has for these instruction names, as the bytes `bytes.translate` deletes."""
    return bytes(sorted({dis.opmap[name] for name in names if name in dis.opmap}))


# `_is_straight_line_arithmetic` reads co_code itself: an opcode byte and an argument byte per
# instruction, with the inline caches after some instructions as zero bytes (CACHE). Opcodes
# differ between Python versions, so they are looked up by name, and the BINARY_OP arguments of
# the operators above are read off this Python's own bytecode for them.
_ARITHMETIC_OPCODES = _opcodes(_ARITHMETIC_OPNAMES)
_CALL_OR_ARITHMETIC_OPCODES = _opcodes(_ARITHMETIC_OPNAMES | _CALL_OPNAMES)
_BINARY_OP = dis.opmap.get("BINARY_OP")
_LOAD_CONST = dis.opmap["LOAD_CONST"]
_EXTENDED_ARG = dis.opmap["EXTENDED_ARG"]
# Python 3.15 loads some constants, -1 among them, with LOAD_COMMON_CONSTANT, whose argument
# indexes the table that dis reads its values from. Without that table the opcode is refused
# and such expressions take the numeric path.
_LOAD_COMMON_CONSTANT = dis.opmap.get("LOAD_COMMON_CONSTANT")
_INT_COMMON_CONSTANTS = frozenset(
    i for i, value in enumerate(getattr(opcode, "_common_constants", ())) if type(value) is int)
_ARGUMENT_OPCODES = frozenset({_BINARY_OP, _LOAD_CONST, _EXTENDED_ARG, _LOAD_COMMON_CONSTANT})
_ARITHMETIC_BINARY_OP_ARGS = frozenset(
    ins.arg for ins in dis.get_instructions(compile("a + a, a - a, a * a, a ** a, a % a, a[a]", "<ops>", "eval"))
    if ins.opname == "BINARY_OP" and ins.argrepr in _ARITHMETIC_BINARY_OPS)


def _is_straight_line_arithmetic(fn) -> bool:
    """True if `fn` is a one-argument function whose bytecode only uses `_ARITHMETIC_OPNAMES`.

    sdim.program compiles detectors as `lambda rec : _detector_mod((expr), d)`, and
    `_detector_mod(x, d)` is `x % d` for anything but int64 arrays. Calls to that one helper are
    allowed too, when the name really refers to sdim's own function.

    The scan walks co_code directly; `dis.get_instructions` takes microseconds per instruction,
    which made it most of the work of reading a long observable.
    """
    if type(fn) is not types.FunctionType or fn.__defaults__ or fn.__kwdefaults__ or fn.__closure__:
        return False
    code = fn.__code__
    wraps_mod = (code.co_names == ("_detector_mod",)
                 and fn.__globals__.get("_detector_mod") is _detector_mod)
    if (code.co_argcount != 1 or code.co_kwonlyargcount or (code.co_names and not wraps_mod) or code.co_freevars
            or code.co_cellvars or code.co_flags & (0x04 | 0x08)):   # *args, **kwargs
        return False
    # With calls allowed, co_names is ("_detector_mod",), the only name LOAD_GLOBAL can load.
    ops, args = code.co_code[::2], code.co_code[1::2]
    if ops.translate(None, _CALL_OR_ARITHMETIC_OPCODES if wraps_mod else _ARITHMETIC_OPCODES):
        return False
    # The arguments that matter: the operator of each BINARY_OP and the constant each LOAD_CONST
    # or LOAD_COMMON_CONSTANT loads. EXTENDED_ARG holds the high bits of the next instruction's
    # argument.
    consts = code.co_consts
    arg = 0
    for op, low in zip(ops, args):
        if op in _ARGUMENT_OPCODES:
            arg |= low
            if op == _EXTENDED_ARG:
                arg <<= 8
                continue
            if (op == _BINARY_OP and arg not in _ARITHMETIC_BINARY_OP_ARGS
                    or op == _LOAD_CONST and type(consts[arg]) is not int
                    or op == _LOAD_COMMON_CONSTANT and arg not in _INT_COMMON_CONSTANTS):
                return False
        arg = 0
    return True


def _symbolic_coefficients(fn, n: int, dimension: int, cache: dict, name: str | None = None):
    """
    Coefficients (c_0, c_1, ..., c_n) mod q of a detector function, from one symbolic call.

    Returns None when the function is not plain straight-line arithmetic or uses an operation
    that `_Polynomial` refuses; the caller then decides it numerically (`_numeric_coefficients`).
    The call gives the function as a polynomial mod q. For prime q that settles exactly whether
    it is affine on Z_q^n: if not, this raises the ValueError the numeric path raises, naming
    `name`, or without a name returns None. For composite q a polynomial of degree 2 or more can
    still be affine (2 x**2 = 2 x mod 4), so it gives None.

    For prime q, plain arithmetic whose expansion stops at `_MAX_PRODUCT_TERMS` also raises
    (see `_too_large_to_check`), unless Z_q^n is small enough for the numeric path to evaluate
    everywhere: random probes would rarely see a product of many records. The result depends
    only on the code object and n, so it is cached on them.
    """
    result = _symbolic_result(fn, n, dimension, cache)
    if type(result) is str:
        if name is None:
            return None
        raise ValueError(f"{name} {result}")
    return result


def _symbolic_result(fn, n: int, dimension: int, cache: dict):
    """What `_symbolic_coefficients` decides: the coefficients, None, or the reason it is not affine."""
    key = (fn.__code__, n) if type(fn) is types.FunctionType else None
    if key is not None and key in cache:
        result = cache[key]
    else:
        result = None
        if _is_straight_line_arithmetic(fn):
            try:
                value = fn(_Records(n, dimension))
            except _TooManyTerms:
                value = None
                if _fermat_period(dimension) and not _can_evaluate_everywhere(n, dimension):
                    result = _too_large_to_check(fn, n, dimension)
            except Exception:
                value = None
            if type(value) is _Polynomial:
                result = value.coefficients()
                if result is None and _fermat_period(dimension):
                    # Not affine: the numeric path's error, which checks the constant term first.
                    result = "has a non-zero constant term" if value.k else "is not linear in its records"
            elif type(value) is int:
                result = (value % dimension,) + (0,) * n
        if key is not None:
            cache[key] = result
    return result


class _ZeroRecords(_Records):
    """The `rec` argument for reading off the constant term: each rec[j] is a new zero polynomial."""

    __slots__ = ()

    def __getitem__(self, j):
        zero = super().__getitem__(j)
        zero.c = {}
        return zero


def _too_large_to_check(fn, n: int, dimension: int):
    """
    The error for plain arithmetic whose symbolic call stopped at `_MAX_PRODUCT_TERMS`, or None.

    The constant term comes first, as on the other paths. It is read off one more call on zero
    polynomials, which never expands a product. If that call meets an operation `_Polynomial`
    refuses, the expression is not plain arithmetic after all, and None leaves it to the probes.
    """
    try:
        constant = fn(_ZeroRecords(n, dimension))
    except Exception:
        return None
    if type(constant) is _Polynomial:
        constant = constant.k
    elif type(constant) is not int:
        return None
    if constant % dimension:
        return "has a non-zero constant term"
    return (f"is too large to check for linearity: one of its products multiplies out more than "
            f"{_MAX_PRODUCT_TERMS} pairs of terms. Use fewer records in each product, or write it as a sum "
            f"of multiples of records")


# The numeric path evaluates a detector function on all of Z_q^n when that has at most this many
# points, which decides exactly whether it is affine. Each point costs about a microsecond, and a
# repeated expression is only decided once (see `_numeric_coefficients`).
_MAX_EXHAUSTIVE_POINTS = 2 ** 12
# Random inputs that the numeric probes try at q = 2. There a polynomial of degree k that is not
# affine differs from the affine function read off the unit vectors on at least a share 2**-k of
# the inputs (1 - k/q at prime q > k), so larger q get fewer: 128 / log2(q), but at least 16.
_RANDOM_PROBES = 128


def _can_evaluate_everywhere(n: int, dimension: int) -> bool:
    """Whether Z_q^n has at most `_MAX_EXHAUSTIVE_POINTS` points (n is small then, since q >= 2)."""
    return n < _MAX_EXHAUSTIVE_POINTS.bit_length() and dimension ** n <= _MAX_EXHAUSTIVE_POINTS


def _exhaustive_coefficients(fn, n: int, dimension: int):
    """
    Coefficients (c_0, c_1, ..., c_n) mod q of a detector function, from its value at every point of Z_q^n.

    c_0 is the value at 0 and c_j the value at the unit vector e_j, and the function is affine on
    Z_q^n exactly when every value is c_0 + sum c_j x_j, at any q. If not, this returns the reason,
    as `_probed_coefficients` does: "has a non-zero constant term", which is checked first, or
    "is not linear in its records".
    """
    d = dimension
    if int(fn([0] * n)) % d:
        return "has a non-zero constant term"
    points = itertools.product(range(d), repeat=n)
    next(points)                        # 0, just evaluated
    values = [0]
    values += [int(fn(list(x))) % d for x in points]
    # Point x has index sum x_j q**(n - 1 - j) in this order, so e_j is at q**(n - 1 - j).
    coeffs = [values[d ** (n - 1 - j)] for j in range(n)]
    affine = [0]
    for c in coeffs:
        affine = [(a + c * x) % d for a in affine for x in range(d)]
    if values != affine:
        return "is not linear in its records"
    return (0, *coeffs)


def _probed_coefficients(fn, n: int, dimension: int):
    """
    Coefficients (c_0, c_1, ..., c_n) mod q of a detector function, read by evaluating it on probes.

    Evaluating on the zero vector gives the constant term and on unit vectors the coefficients,
    and further probes look for an input where the function is not affine. Unlike the symbolic
    call and `_exhaustive_coefficients`, this misses a function that agrees with an affine one on
    every probe, such as the product of many records at q = 2. The probes depend only on n and q,
    so the verdict does not depend on where the detector sits. If a probe shows the function is
    not affine, this returns the reason, as `_exhaustive_coefficients` does.
    """
    base = int(fn([0] * n)) % dimension
    if base != 0:
        return "has a non-zero constant term"

    def at(values):
        return int(fn(list(values))) % dimension

    position_coeffs = []
    for j in range(n):
        unit = [0] * n
        unit[j] = 1
        position_coeffs.append(at(unit))

    def linear(values):
        return sum(c * v for c, v in zip(position_coeffs, values)) % dimension

    # Linearity checks: every pair of positions (catches products of two records), doubled
    # unit vectors (catches squares), and random inputs (anything of higher degree).
    probes = []
    if n <= 40:
        for i in range(n):
            for j in range(i + 1, n):
                v = [0] * n
                v[i] = v[j] = 1
                probes.append(v)
    for j in range(n):
        v = [0] * n
        v[j] = 2 % dimension
        probes.append(v)
    rng = np.random.default_rng(1234)
    count = max(16, math.ceil(_RANDOM_PROBES / math.log2(dimension)))
    probes += rng.integers(0, dimension, size=(count, n)).tolist()
    for v in probes:
        if at(v) != linear(v):
            return "is not linear in its records"
    return (0, *position_coeffs)


def _numeric_coefficients(fn, n: int, dimension: int, cache: dict):
    """
    Coefficients (c_0, c_1, ..., c_n) mod q of a detector function that `_symbolic_coefficients`
    leaves undecided, or the reason it is not affine.

    With at most `_MAX_EXHAUSTIVE_POINTS` points in Z_q^n the function is evaluated on all of
    them, which decides exactly; otherwise it is probed, which can miss a function that is not
    affine. The verdict is cached on the code object and n when nothing else can change it: no
    defaults or closure, and the globals sdim compiles detectors with.
    """
    key = None
    if (type(fn) is types.FunctionType and not (fn.__defaults__ or fn.__kwdefaults__ or fn.__closure__)
            and fn.__globals__ is _detector_mod.__globals__):
        key = (fn.__code__, n)
        result = cache.get(key)
        if result is not None:
            return result
    if _can_evaluate_everywhere(n, dimension):
        result = _exhaustive_coefficients(fn, n, dimension)
    else:
        result = _probed_coefficients(fn, n, dimension)
    if key is not None:
        cache[key] = result
    return result


# Per (code, number of records, q) of a detector function sdim compiled: its coefficients, or why
# it is not affine (see _decide_form).  Cleared when it grows past _MAX_KNOWN_FORMS.
_KNOWN_FORMS: dict = {}
_MAX_KNOWN_FORMS = 1 << 14
# Per (expression, q): the key of its verdict in _KNOWN_FORMS and what _store_coefficients makes of
# it, used while that verdict is known.  The template and function of an expression never change.
_STORE_TERMS: dict = {}


def _compiled_by_sdim(fn) -> bool:
    """Whether fn is a plain function with sdim's detector globals: its code then decides what it computes."""
    return (type(fn) is types.FunctionType and not (fn.__defaults__ or fn.__kwdefaults__ or fn.__closure__)
            and fn.__globals__ is _detector_mod.__globals__)


def _decide_form(fn, n: int, dimension: int, cache: dict, numeric_cache: dict):
    """
    The coefficients (0, c_1, ..., c_n) of a detector function for `_detector_coefficients`, or the
    reason it gives in its error, as the symbolic and then the numeric path decide it.
    """
    form = _symbolic_result(fn, n, dimension, cache)
    if type(form) is str:
        return form
    if form is None:
        return _numeric_coefficients(fn, n, dimension, numeric_cache)
    if form[0] != 0:
        # The same checks, in the same order, as the numeric path; every probe would agree.
        return "has a non-zero constant term"
    return form


def _detector_coefficients(detector_info, dimension: int):
    """
    Reads the linear coefficients of each detector and logical observable.

    sdim compiles each DETECTOR / LOGICAL_OBSERVABLE expression into a
    function of the values of the records it reads (`rec[0]`, `rec[1]`, ...
    are the records listed in its arguments, in order), wrapped in
    `sdim.program._detector_mod` (normally). Whether such a function of n
    records is affine on Z_q^n is decided by the first of these that applies:

    - Plain straight-line arithmetic (record lookups by constant index,
      integer constants, unary minus, binary +, - and *, ** by a non-negative
      integer constant, % by a non-zero multiple of q) whose products stay
      within `_MAX_PRODUCT_TERMS`: one call on symbolic `_Polynomial` records
      gives it exactly as a polynomial mod q. Degree at most 1 proves it
      affine, with its coefficients, and for prime q a higher degree proves
      it is not.
    - Z_q^n has at most `_MAX_EXHAUSTIVE_POINTS` points: the function is
      evaluated on all of them, which decides exactly at any q.
    - Prime q and plain arithmetic whose expansion stops at
      `_MAX_PRODUCT_TERMS`: it is rejected for its constant term, if it has
      one, or else as too large to check.
    - Anything else (calls such as abs, //, comparisons, unary +, % by other
      numbers, ** by a negative number or a record, or a polynomial of degree
      2 or more at composite q): it is evaluated on the zero vector (the
      constant term) and unit vectors (the coefficients), then checked for
      linearity on doubled unit vectors, random inputs and, for at most 40
      records, every pair of unit vectors. A function that is not affine but
      agrees with an affine one on all of these is missed.

    Each verdict is cached on the expression, so a repeated detector is
    decided once.

    Args:
        detector_info: The DetectorData returned by `Program._build_ir`.
        dimension (int): Qudit dimension q.

    Returns:
        tuple: (dets, obs, det_labels, obs_labels). dets and obs hold, for each
            detector and each observable in order, a dict {absolute measurement
            record index: coefficient mod q}, with the coefficients of a record
            read twice added up and zero coefficients left out. The labels are
            the DETECTOR / LOGICAL_OBSERVABLE labels, "" for none.

    Raises:
        ValueError: If an expression has a non-zero constant term, is found
            not to be linear in its records, cannot be evaluated (1/0), or is
            plain arithmetic too large to check. The message names the detector
            (Dk) or observable (Lk) by index, and by label if it has one.
    """
    dets, obs, det_labels, obs_labels = [], [], [], []
    cache: dict = {}
    numeric_cache: dict = {}
    functions = detector_info.detector_functions
    known = _KNOWN_FORMS
    if len(known) > _MAX_KNOWN_FORMS:
        known.clear()
    forms = {}
    for unique_index, label, arguments, is_logical in detector_info.detector_data:
        n = len(arguments)
        form = forms.get((unique_index, n))
        if form is None:
            fn = functions[unique_index]
            # The verdict of a function sdim compiled depends only on its code, n and q.
            key = (fn.__code__, n, dimension) if _compiled_by_sdim(fn) else None
            form = None if key is None else known.get(key)
            if form is None:
                try:
                    form = _decide_form(fn, n, dimension, cache, numeric_cache)
                except (ArithmeticError, LookupError, TypeError) as error:
                    if key is None:
                        raise
                    # An expression such as 1/0 or [1][3]: the error names the detector.
                    form = f"cannot be evaluated: {type(error).__name__}: {error}"
                if key is not None:
                    known[key] = form
            if key is not None:
                forms[unique_index, n] = form
        if type(form) is str:
            if is_logical:
                name = f"logical observable L{len(obs)}"
            else:
                name = f"detector D{len(dets)}"
            if label:
                name += f" ({label!r})"
            raise ValueError(f"{name} {form}")
        position_coeffs = form[1:]

        coeffs = {}
        for rec, c in zip(arguments, position_coeffs):
            if c:
                coeffs[int(rec)] = (coeffs.get(int(rec), 0) + c) % dimension
        coeffs = {r: c for r, c in coeffs.items() if c}
        (obs if is_logical else dets).append(coeffs)
        (obs_labels if is_logical else det_labels).append(label or "")
    return dets, obs, det_labels, obs_labels


def _plain_noise_gate(instr) -> bool:
    """
    True if `_compile` can leave this N1 / N2 gate out of the circuit it hands to `Program._build_ir`.

    That holds for a gate `_build_ir` handles without raising, since such a
    gate only adds to the IR's noise samples, which the DEM does not use. It
    also holds for a gate with pauli_probs or prob_dist: `_compile` checks
    those tables itself when it turns them into a `PauliTable`.
    """
    try:
        params = instr.params
        if params.get("pauli_probs") is not None:
            return True
        if instr.gate_id == _N1:
            if params.get("noise_channel", params.get("channel", "d")) not in ("d", "f", "p"):
                return False
            float(params["prob"])
        else:
            if params.get("prob_dist", None) is not None:
                return True
            float(params.get("prob", 0.0))
    except Exception:
        return False
    return True


def _frame_qudits(gid, qa, qb, n_qudits: int):
    """
    Checks the qudits of the ops that can change a frame, and of the Paulis.

    qa and qb are the IR's qudit indices: `Program._build_ir` has counted negative indices from
    -n_qudits on back from the end, left the others as they were, and written -1 for no qudit.

    Returns (qb, frame_ops, two_ops): qb is a copy with -1 for every single-qudit frame op, so
    the kernels take their one-qudit branch, and frame_ops / two_ops are the frame ops and the
    two-qudit frame ops.

    Raises:
        IndexError: If a frame op or a Pauli acts on a qudit outside the circuit.
        ValueError: If a two-qudit frame op acts on one qudit twice (it has no frame rule).
    """
    frame_mask = _member(gid, _FRAME_GATE_TABLE)
    # Any other negative target is outside the circuit, and the range check below reports it.
    two_mask = frame_mask & _member(gid, _TWO_QUDIT_GATE_TABLE) & (qb != -1)
    qb = np.where(frame_mask & ~two_mask, -1, qb)
    frame_ops = np.flatnonzero(frame_mask)
    two_ops = np.flatnonzero(two_mask)
    # A Pauli leaves every frame as it is, but the simulators reject one outside the circuit too.
    pauli_ops = np.flatnonzero((gid >= _X) & (gid <= _Z_INV))
    ent_q = np.concatenate((qa[frame_ops], qb[two_ops], qa[pauli_ops]))
    if len(ent_q) and (ent_q.min() < 0 or ent_q.max() >= n_qudits):
        bad = int(ent_q.min() if ent_q.min() < 0 else ent_q.max())
        raise IndexError(f"a gate acts on qudit {bad}, but the circuit has {n_qudits} qudits")
    same = two_ops[qa[two_ops] == qb[two_ops]]
    if len(same):
        i = int(same[0])
        raise ValueError(f"IR op {i} (gate id {int(gid[i])}) acts on qudit {int(qa[i])} twice; "
                         "a two-qudit gate needs two different qudits")
    return np.ascontiguousarray(qb, dtype=np.int64), frame_ops, two_ops


def _qudit_op_lists(gid, qa, qb, frame_ops, two_ops, n_qudits: int):
    """
    For each qudit, the IR ops that can change its frame, in circuit order (for the forward kernel).

    qb, frame_ops and two_ops are what `_frame_qudits` returns. Returns (qptr, qops, posa, posb).
    Qudit q's ops are qops[qptr[q]:qptr[q + 1]], so the probe kernel only visits ops on qudits a
    fault has reached. posa / posb hold an op's position in qops within the list of its first /
    second qudit.
    """
    n_ops = len(gid)
    ent_q = np.concatenate((qa[frame_ops], qb[two_ops]))
    ent_op = np.concatenate((frame_ops, two_ops))
    # An op's first-qudit entry comes before its second-qudit entry, which matters only if they coincide.
    ent_second = np.concatenate((np.zeros(len(frame_ops), dtype=np.int64), np.ones(len(two_ops), dtype=np.int64)))
    order = np.lexsort((ent_second, ent_op, ent_q))
    qops = ent_op[order].astype(np.int64)
    qptr = np.zeros(n_qudits + 1, dtype=np.int64)
    qptr[1:] = np.cumsum(np.bincount(ent_q, minlength=n_qudits))
    where = np.empty(len(order), dtype=np.int64)
    where[order] = np.arange(len(order), dtype=np.int64)
    posa = np.full(n_ops, -1, dtype=np.int64)
    posb = np.full(n_ops, -1, dtype=np.int64)
    posa[frame_ops] = where[:len(frame_ops)]
    posb[two_ops] = where[len(frame_ops):]
    return qptr, qops, posa, posb


# Unit faults of each noise-gate code: 0 = N1 'd', 1 = N1 'f', 2 = N1 'p', 3 = N2, 4 = N1 with a
# table, 5 = N2 with a table. Probe j of a gate is a fault of kind _PROBE_KIND (0 = X, 1 = Z) on its
# first (_PROBE_QUDIT = 0) or second qudit. A table gate probes X and Z on every qudit, as codes 0
# and 3 do, so its probes are the coordinates of its table, in order.
#
# A gate with class keys becomes one row per subgroup G_T of its split (see `_class_split`): T is a
# non-empty set of coordinates, as a mask with bit j for coordinate j of (x1, z1, x2, z2). Its code
# is _N1_CLASS_BASE + mask (6 to 8) for N1 and _N2_CLASS_BASE + mask (9 to 23) for N2, and its
# probes are the coordinates of T, in order.
_N1_CODES = {"d": 0, "f": 1, "p": 2}
_N1_TABLE, _N2_TABLE = 4, 5
_N1_CLASS_BASE, _N2_CLASS_BASE = 5, 8


def _probe_tables() -> tuple:
    """_PROBE_COUNT, _PROBE_QUDIT and _PROBE_KIND for codes 0 to 23, and the class key of each class code."""
    count = [2, 1, 1, 4, 2, 4]
    qudit = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 1, 1]]
    kind = [[0, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 1], [0, 1, 0, 0], [0, 1, 0, 1]]
    names = {}
    for width, base in ((2, _N1_CLASS_BASE), (4, _N2_CLASS_BASE)):
        for mask in range(1, 1 << width):
            bits = [j for j in range(width) if mask >> j & 1]
            pad = [0] * (4 - len(bits))
            count.append(len(bits))
            qudit.append([j // 2 for j in bits] + pad)
            kind.append([j % 2 for j in bits] + pad)
            names[base + mask] = format_pauli_key(tuple(STAR if mask >> j & 1 else 0 for j in range(width)))
    return (np.array(count, dtype=np.int64), np.array(qudit, dtype=np.int64), np.array(kind, dtype=np.int64),
            names)


_PROBE_COUNT, _PROBE_QUDIT, _PROBE_KIND, _CLASS_CODE_NAMES = _probe_tables()
# The class key of each code, None for the codes that are not class codes (sdim._native reads this).
_CLASS_NAME_LIST = [_CLASS_CODE_NAMES.get(code) for code in range(len(_PROBE_COUNT))]
# Whether a code is a two-qudit gate (N2), and whether it is a table gate.
_CODE_TWO_QUDIT = np.array([False, False, False, True, False, True] + [False] * 3 + [True] * 15)
_CODE_TABLE = np.array([False] * 4 + [True] * 2 + [False] * 18)
# The tables above as dem_core.cpp reads them.
_PROBE_QUDIT_FLAT = np.ascontiguousarray(_PROBE_QUDIT.ravel())
_PROBE_KIND_FLAT = np.ascontiguousarray(_PROBE_KIND.ravel())
_CODE_TWO_QUDIT_INT = _CODE_TWO_QUDIT.astype(np.int64)

# The split of a channel of class keys treats a rate lambda_T with |lambda_T| at most this times
# the largest |log F(U)| as rounding (see `_class_split`).
CLASS_SPLIT_TOLERANCE = 2.0 ** -44


def _class_split(entries: dict, d: int, num_qudits: int, name: str) -> tuple:
    """
    The exact split of a channel of class keys into independent subgroup mechanisms.

    The channel gives each class S (a non-empty set of coordinates of (x1, z1, x2, z2), the
    starred ones of its key) a total probability p_S, spread uniformly over the (q - 1)**|S|
    Paulis whose non-zero exponents are exactly S, and gives the identity 1 - sum p_S. Its Fourier
    transform at a character depends only on the support U of the character:

        F(U) = sum_S p_S (-1/(q - 1))**|S and U|    (S = {} included, with p = 1 - sum p_S),

    since the sum of a non-trivial character over the q - 1 non-zero values of one coordinate is
    -1. A subgroup mechanism on G_T, the Paulis supported on T, that fires with probability pi_T
    multiplies F(U) by 1 - pi_T when T and U meet and by 1 otherwise. So the channel is the
    product of independent subgroup mechanisms with 1 - pi_T = exp(-lambda_T) exactly when

        log F(U) = -sum over T meeting U of lambda_T    for every U,

    and the lambda_T follow from a Moebius inversion over the subsets (as xtim's
    dem_solve_channel does at q = 2 with a Walsh-Hadamard transform):

        lambda_T = sum over V within T of (-1)**|T - V| log F(full - V).

    The split exists, and is unique, when every lambda_T is at least 0. At q = 2 it gives the
    independent mechanisms of stim's DEM for PAULI_CHANNEL_1 and PAULI_CHANNEL_2.

    Rounding. x_U = F(U) - 1 = sum over S != {} of p_S ((-1/(q - 1))**|S and U| - 1) is computed
    exactly, from the float probabilities. Then log F(U) is log1p(float(x_U)) when x_U > -1/2
    and log(float(1 + x_U)) otherwise, each call correctly rounded. Near full mixing F(U) is
    close to 0, and a rounded x_U would lose about 2**-53 / F(U). 1 / (q - 1) is tiny at large q,
    and the exact sum keeps it at q = 2147483629. Each lambda_T is an exact sum (math.fsum) of
    its 2**|T| terms, so every rate is within a few units in the last place of the largest
    |log F(U)|, call it L. A rate far below L keeps its absolute precision, about 2**-50 L, not its relative
    precision. A rate with |lambda_T| <= CLASS_SPLIT_TOLERANCE * L (2**-44 L) is rounding and
    becomes 0. Dropping such rates moves no log F(U) by more than 15 * 2**-44 L, below 1e-12 L.
    A rate below -CLASS_SPLIT_TOLERANCE * L is a negative rate, and the split is refused. Then
    pi_T is the float nearest to 1 - exp(-lambda_T).

    The logarithms and exponentials use certified bounds (see `_class_math`), not the C library's
    log1p, log and expm1. Those differ between platforms, and between processor features on one
    machine, by a unit in the last place of a logarithm. The alternating sums turn that into tens
    to thousands of units in a rate. A rate within rounding of the tolerance could then be kept on one platform and
    dropped on another, and change which mechanisms exist.

    The cost is (2**k)**2 terms for k = 2 * num_qudits coordinates (256 for N2), and
    2**k - 1 logarithms and at most as many exponentials per distinct table.

    Args:
        entries (dict): The stored table of class keys (tuples of 0 and '*') to probabilities.
        d (int): Qudit dimension, at least 2.
        num_qudits (int): 1 for N1, 2 for N2.
        name (str): The gate's name in DEM files, for error messages.

    Returns:
        tuple: (mask, pi_T) for every subgroup with pi_T > 0, in increasing mask order. The bit j
            of mask is coordinate j of (x1, z1, x2, z2).

    Raises:
        ValueError: Naming the gate, if some lambda_T is negative beyond the tolerance (the
            channel has no split into independent subgroup mechanisms), or if some F(U) <= 0
            (the channel is fully mixing on a subgroup, or beyond). For the most negative
            lambda_T, the message gives the weight of class T and the weight that the other
            rates, as independent mechanisms, already put on it (see `_negative_rate_message`).
    """
    from . import _class_math

    width = 2 * num_qudits
    full = (1 << width) - 1
    classes = [(sum(1 << j for j in range(width) if key[j] == STAR), *float(p).as_integer_ratio())
               for key, p in entries.items()]
    if not classes:
        return ()
    # All p denominators divide the largest (they are powers of two), and
    # all denominators of the shrink factors c**m - 1 divide (q-1)**width.
    scale = max(den for _, _, den in classes)
    weights = [(mask, n * (scale // den)) for mask, n, den in classes]
    d = int(d)
    q_scale = (d - 1) ** width
    shrink = [(-1) ** m * (d - 1) ** (width - m) - q_scale for m in range(width + 1)]
    denominator = scale * q_scale
    popcount = [m.bit_count() for m in range(full + 1)]
    log_f = [0.0] * (full + 1)
    for u in range(1, full + 1):
        x = sum(w * shrink[popcount[mask & u]] for mask, w in weights)
        if x <= -denominator:
            raise ValueError(f"{name} pauli_probs: this channel of class keys is fully mixing on a subgroup, or "
                             "beyond, so it has no split into independent subgroup mechanisms. List its Paulis "
                             "in a pauli_probs table, which compiles to an exact table mechanism at small d.")
        if 2 * x > -denominator:
            log_f[u] = _class_math.log1p(x / denominator)
        else:
            log_f[u] = _class_math.log((denominator + x) / denominator)
    tolerance = CLASS_SPLIT_TOLERANCE * max(-value for value in log_f)
    rates = {}
    for t in range(1, full + 1):
        # The subsets v of t, each with the sign (-1)**|t - v|.
        terms = []
        v = t
        while True:
            terms.append(log_f[full ^ v] if (popcount[t] - popcount[v]) % 2 == 0 else -log_f[full ^ v])
            if v == 0:
                break
            v = (v - 1) & t
        rates[t] = math.fsum(terms)
    worst = min(rates, key=rates.get)
    if rates[worst] < -tolerance:
        given = math.fsum(n / den for mask, n, den in classes if mask == worst)
        raise ValueError(_negative_rate_message(name, worst, given, rates, tolerance, d, width))
    return tuple((t, _class_math.one_minus_exp(rate)) for t, rate in rates.items() if rate > tolerance)


def _class_name(mask: int, width: int) -> str:
    """The class key of the coordinates in mask, such as 'X*Z*' or 'Z*,I'."""
    return format_pauli_key(tuple(STAR if mask >> j & 1 else 0 for j in range(width)))


def _implied_weight(t: int, rates: dict, tolerance: float, d: int, width: int) -> float:
    """
    The weight of class t in the channel of the positive rates other than t's.

    That channel has F'(U) = exp(-sum over T' meeting U of lambda_T'). Its class weights follow
    from F' by the inverse of F(U) = sum_S p_S c**|S and U| (c = -1/(q - 1)), one coordinate at a
    time: (F0, F1) = (p0 + p1, p0 + c p1) gives p0 = (c F0 - F1) / (c - 1) and p1 = (F1 - F0) / (c - 1).
    The transform is applied exactly to G = F' - 1 = expm1(...), whose inverse is p' less the
    identity's weight, so a small weight keeps the absolute precision of G. The cost is 2**k x 2**k
    terms for k coordinates, with no dependence on q beyond the 31 bits of q - 1.
    """
    from . import _class_math

    full = (1 << width) - 1
    others = [(mask, rate) for mask, rate in rates.items() if mask != t and rate > tolerance]
    values = [0.0] + [-_class_math.one_minus_exp(math.fsum(rate for mask, rate in others if mask & u))
                      for u in range(1, full + 1)]
    ratios = [v.as_integer_ratio() for v in values]
    denominator = max(den for _, den in ratios)
    weights = [n * (denominator // den) for n, den in ratios]
    d = int(d)
    # Substituting c = -1/(q-1) leaves integer numerators and introduces
    # just one common factor q in the denominator at each inverse step.
    for j in range(width):
        bit = 1 << j
        for s in range(full + 1):
            if not s & bit:
                f0, f1 = weights[s], weights[s | bit]
                weights[s], weights[s | bit] = f0 + (d - 1) * f1, (d - 1) * (f0 - f1)
    return weights[t] / (denominator * d ** width)


def _negative_rate_message(name: str, t: int, given: float, rates: dict, tolerance: float, d: int,
                           width: int) -> str:
    """
    The refusal of a class split whose most negative rate is on the subgroup t.

    It names the gate and the class t, gives the class's weight in the channel and the weight that
    the channel's other parts, as independent mechanisms, already put on it (`_implied_weight`), and
    points to the listed form. To first order in the weights lambda_T is the weight of the class T,
    and the next order takes away what the other parts put there: about p(X*) p(Z*) for X*Z*, and
    about p / (q - 1) on a single letter from a class of weight p with one more letter.
    """
    key = _class_name(t, width)
    implied = _implied_weight(t, rates, tolerance, d, width)
    bits = [j for j in range(width) if t >> j & 1]
    if len(bits) == 2:
        hint = f" (about p({_class_name(1 << bits[0], width)}) p({_class_name(1 << bits[1], width)}))"
    elif len(bits) == 1:
        hint = f" (about p / (d - 1) from each class of weight p with the letters of {key} and one more)"
    else:
        hint = ""
    given_text = f"{given:.2e}" if given else "0"
    return (f"{name} pauli_probs: this channel of class keys has no exact split into independent subgroup "
            f"mechanisms. It gives {key} the probability {given_text}, but its other parts, as independent "
            f"mechanisms, already put {implied:.2e} there{hint}, and an independent {key} part can only add to "
            f"that. Give {key} at least about {implied:.2e}, or at small d list every Pauli in a pauli_probs "
            "table, which compiles to an exact table mechanism.")


def _table_of_pauli_probs(pauli_probs, d: int, num_qudits: int, name: str) -> PauliTable:
    """
    The table of a gate's `pauli_probs`, after checking it again.

    `Circuit.add_gate` keeps a table that is already in the stored form
    without a copy, so it can have changed since. `canonical_pauli_probs`
    checks every key and the exact sum, in time linear in the entries.

    Args:
        pauli_probs: The gate's params["pauli_probs"].
        d (int): Qudit dimension.
        num_qudits (int): 1 for N1, 2 for N2.
        name (str): The gate's name in DEM files, for error messages.

    Returns:
        PauliTable or tuple: For a table of Pauli keys, a PauliTable with one row per entry, in the
            sorted order of the stored form. For a table of class keys, the rows of its split,
            (code, pi_T) for each subgroup with pi_T > 0 (see `_class_split`).

    Raises:
        ValueError: Naming the gate, if the table is not valid, or if it holds class keys and
            has no split into independent subgroup mechanisms.
    """
    entries = canonical_pauli_probs(pauli_probs, d, num_qudits, f"{name} pauli_probs")
    if is_class_table(entries):
        base = _N1_CLASS_BASE if num_qudits == 1 else _N2_CLASS_BASE
        return tuple((base + mask, pi) for mask, pi in _class_split(entries, d, num_qudits, name))
    try:
        return PauliTable(2 * num_qudits, list(entries), list(entries.values()))
    except ValueError as error:
        raise ValueError(f"{name} pauli_probs: {error}") from None


def _table_of_prob_dist(distribution, d: int, name: str) -> PauliTable:
    """
    The table of an N2 `prob_dist`: its non-zero entries other than the identity.

    Entry i of the distribution is the probability of the i-th tuple
    (x1, z1, x2, z2) in lexicographic order, so the rows come out sorted, as
    the rows of a `pauli_probs` table are. The simulators draw from the
    distribution divided by its sum (NumPy accepts a sum within about 1e-8
    of 1), so the rows are divided by that sum too. The divisor is raised by
    a few units in the last place when that is needed to keep the exact sum
    of the rows at most 1.

    Reading the q**4 entries costs q**4 steps, whatever the number of
    non-zero ones, so a distribution of more than `_MAX_PROB_DIST_ENTRIES`
    entries is refused.

    Args:
        distribution: The gate's params["prob_dist"], q**4 probabilities.
        d (int): Qudit dimension.
        name (str): The gate's name in DEM files, for error messages.

    Returns:
        PauliTable: A table with four coordinates, one row per non-zero
            entry other than the identity.

    Raises:
        ValueError: Naming the gate, if the distribution does not have q**4
            entries, has more than `_MAX_PROB_DIST_ENTRIES`, or fails the
            checks of the simulators (`sdim.program._prob_dist_cdf`).
    """
    try:
        dist = np.asarray(distribution, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: prob_dist must be an array of d**4 probabilities.") from None
    if dist.ndim != 1 or dist.shape[0] != d ** 4:
        raise ValueError(f"{name}: N2 prob_dist has length {dist.size} instead of the required {d ** 4}.")
    if dist.shape[0] > _MAX_PROB_DIST_ENTRIES:
        raise ValueError(f"{name}: a prob_dist lists all {d}**4 = {d ** 4} two-qudit Paulis, and from_circuit "
                         f"reads at most {_MAX_PROB_DIST_ENTRIES} entries. Use pauli_probs, which lists only "
                         "the Paulis with a non-zero probability and works at any d.")
    try:
        _prob_dist_cdf(dist, d)
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from None
    index = np.flatnonzero(dist[1:] > 0.0) + 1
    values = dist[index]
    divisor = total = math.fsum(itertools.chain(values.tolist(), (float(dist[0]),)))
    step = 2.0 ** -52
    while True:
        probabilities = values if divisor == 1.0 else values / divisor
        if math.fsum(itertools.chain(probabilities.tolist(), (-1.0,))) <= 0.0:
            break
        divisor = total * (1.0 + step)
        step *= 2.0
    coefficients = np.empty((len(index), 4), dtype=np.int64)
    for column in (3, 2, 1, 0):
        coefficients[:, column] = index % d
        index = index // d
    return PauliTable(4, coefficients, probabilities)


def _merge_groups(group, probs, sources, ct, cv, cp) -> list:
    """
    Merges lines with the same canonical form, as `DetectorErrorModel.merge_lines` does.

    Line j has group number group[j] (numbered in order of first appearance), probability
    probs[j], source sources[j] and canonical entries cp[j]:cp[j + 1] of ct / cv. Each group
    becomes one mechanism, in group order, whose probability merges its lines' in order and
    whose source joins theirs with "+".
    """
    merged = []        # [probability, first line, member sources or None]
    for j, g in enumerate(group):
        if g == len(merged):
            merged.append([probs[j], j, None])
        else:
            entry = merged[g]
            entry[0] = _merge_pair(entry[0], probs[j])
            if entry[2] is None:
                entry[2] = [sources[entry[1]]]
            entry[2].append(sources[j])
    return [ErrorMechanism(probability, [dict(zip(ct[cp[j]:cp[j + 1]], cv[cp[j]:cp[j + 1]]))],
                           sources[j] if parts is None else "+".join(parts))
            for probability, j, parts in merged]


_LINE_BATCH = 32_768


def _pack_line_batches(group, line_mech, ptr, tgt, val):
    """Keep the first canonical vector and the ordered input mechanisms of each merged line."""
    order = np.argsort(group, kind="stable")
    starts = np.empty(int(group.max()) + 2, dtype=np.int64)
    starts[0] = 0
    np.cumsum(np.bincount(group), out=starts[1:])
    batches = []
    for lo in range(0, len(starts) - 1, _LINE_BATCH):
        offsets = starts[lo:lo + _LINE_BATCH + 1]
        first = order[offsets[:-1]]
        counts = ptr[first + 1] - ptr[first]
        entries = _segments(ptr[first], counts)
        batches.append((offsets - offsets[0], line_mech[order[offsets[0]:offsets[-1]]],
                        counts, tgt[entries], val[entries]))
    return batches


def _unpack_line_batches(batches, mechs, pls):
    """Build the public mutable objects a batch at a time, freeing the flat input as we go."""
    lines = []
    batches.reverse()
    while batches:
        offsets, ids, counts, targets, values = (a.tolist() for a in batches.pop())
        merged = {}
        start = 0
        for i, count in enumerate(counts):
            a, b = offsets[i], offsets[i + 1]
            m = ids[a]
            if b == a + 1:
                p, source = pls[m], mechs[m].source
            else:
                # Many directions of the same plane share their ordered list of noise locations.
                key = tuple(ids[a:b])
                if key not in merged:
                    p = pls[m]
                    for j in key[1:]:
                        p = _merge_pair(p, pls[j])
                    merged[key] = p, "+".join(mechs[j].source for j in key)
                p, source = merged[key]
            end = start + count
            lines.append(ErrorMechanism(p, [dict(zip(targets[start:end], values[start:end]))], source))
            start = end
    return lines


def _lines_from_arrays(mechs: list, pls: list, d: int):
    """
    The mechanisms of `DetectorErrorModel.to_lines`, expanded and merged in numba.

    pls[i] is the line probability of mechs[i], and q is prime. Returns None if
    a target or coefficient is not an integer (NumPy integers are converted) or
    a target does not fit in int64, or if q is above 2**31 - 1 (`_expand_lines`
    multiplies residues in int64, so it needs q * q to fit); the caller then
    expands one dict at a time, exactly.
    """
    expanded = _expanded_lines(mechs, d)
    if expanded is None:
        return None
    line_mech, lptr, ltgt, lval = expanded
    group = _line_groups(lptr, ltgt, lval)
    if len(group) > _LINE_BATCH:
        batches = _pack_line_batches(group, line_mech, lptr, ltgt, lval)
        del expanded, group, line_mech, lptr, ltgt, lval
        return _unpack_line_batches(batches, mechs, pls)
    line_mech = line_mech.tolist()
    return _merge_groups(group.tolist(), [pls[i] for i in line_mech], [mechs[i].source for i in line_mech],
                         ltgt.tolist(), lval.tolist(), lptr.tolist())


def _expanded_lines(mechs: list, d: int):
    """
    The lines of `mechs` before merging, from `_expand_lines`: (line_mech, lptr, ltgt, lval).

    Line l came from mechs[line_mech[l]] and has entries lptr[l]:lptr[l + 1] of ltgt / lval, in
    canonical form. Returns None in the cases where `_lines_from_arrays` does.
    """
    if d > _MAX_SAMPLE_DIMENSION:
        return None
    flat = _flat_generators(mechs)
    if flat is not None:
        # Plain ints that fit in int64, converted in C. np.remainder gives Python's v % q.
        n_gens, sizes, ent_tgt, ent_val = flat
        np.remainder(ent_val, d, out=ent_val)
        gen_ptr = np.zeros(len(mechs) + 1, dtype=np.int64)
        np.cumsum(n_gens, out=gen_ptr[1:])
        ent_ptr = np.zeros(len(sizes) + 1, dtype=np.int64)
        np.cumsum(sizes, out=ent_ptr[1:])
    else:
        gens = [g for m in mechs for g in m.generators]
        if not _all_ints(gens):
            # NumPy integers in mechanisms added after the constructor normalized the rest.
            gens = [{_plain_int(t): _plain_int(v) for t, v in g.items()} for g in gens]
            if not _all_ints(gens):
                return None
        gen_ptr = np.zeros(len(mechs) + 1, dtype=np.int64)
        gen_ptr[1:] = np.cumsum(np.fromiter((len(m.generators) for m in mechs), dtype=np.int64,
                                            count=len(mechs)))
        ent_ptr = np.zeros(len(gens) + 1, dtype=np.int64)
        ent_ptr[1:] = np.cumsum(np.fromiter(map(len, gens), dtype=np.int64, count=len(gens)))
        n_ent = int(ent_ptr[-1])
        try:
            ent_tgt = np.fromiter(itertools.chain.from_iterable(gens), dtype=np.int64, count=n_ent)
        except OverflowError:
            return None
        ent_val = np.fromiter((v % d for g in gens for v in g.values()), dtype=np.int64, count=n_ent)
    n_lines, n_entries = _line_capacity(gen_ptr, ent_ptr, d)
    line_mech = np.empty(n_lines, dtype=np.int64)
    lptr = np.zeros(n_lines + 1, dtype=np.int64)
    ltgt = np.empty(n_entries, dtype=np.int64)
    lval = np.empty(n_entries, dtype=np.int64)
    n_lines, n_entries, bad = _expand_lines(gen_ptr, ent_ptr, ent_tgt, ent_val, d, line_mech, lptr, ltgt, lval)
    line_mech, lptr, ltgt, lval = line_mech[:n_lines], lptr[:n_lines + 1], ltgt[:n_entries], lval[:n_entries]
    if bad >= 0:
        # Every non-zero residue is invertible mod a prime, and to_lines only takes prime q.
        raise RuntimeError(f"{int(lval[lptr[bad]])} is not invertible mod {d}")
    return line_mech, lptr, ltgt, lval


_SPLIT = 134217729.0      # 2**27 + 1, Veltkamp's constant for 53-bit doubles
_MERGE_TINY = 2.0 ** -400  # below this the products of `_merge_certified` could leave the normal range
_MERGE_GUARD = 2.0 ** -40  # the width of its interval of the rounding, relative to its error terms


@njit(inline="always")
def _merge_certified(a, b):
    """
    `_merge_pair(a, b)` for a and b in [0, 1] with no libm and no dependence on the CPU, or NaN.

    The merge is the double nearest to x = a + b - a * b, found with + - * only (numba never
    contracts a * b + c into an FMA without fastmath, and a C++ port must compile with
    -ffp-contract=off). Error-free transformations make every step exact: s + e1 = a + b
    (Knuth's TwoSum), m + e2 = a * b (Dekker's product, with Veltkamp's split) and
    t + e3 = s - m (Fast2Sum, since s >= m). So x = t + (e3 + e1 - e2) exactly. The three error
    terms are summed in floating point as r, which is within (2 * 2**-53 + 2**-106) S of their
    exact sum for S = |e1| + |e2| + |e3|, while g = 2**-40 * S (computed with an error of
    a few 2**-53 relative) is far larger. Hence t + (r - g) <= x <= t + (r + g), the rounding
    to nearest is monotone, and if both ends round to the same double that double is the
    nearest to x. If they differ, x lies within about 2**-40 ulp of a midpoint between two
    doubles (about 1 merge in 2**38 of random ones) and the result is NaN, for the caller to
    merge in exact integers. A probability below 2**-400 also gives NaN, so that every product
    is a normal number and exact whatever the flush-to-zero settings. A probability of 1 gives
    1.0, and one of 0 gives the other, as `_merge_pair` does.
    """
    if a >= 1.0 or b >= 1.0:
        return 1.0
    if a == 0.0:
        return b + 0.0
    if b == 0.0:
        return a + 0.0
    if a < _MERGE_TINY or b < _MERGE_TINY:
        return math.nan
    s = a + b
    z = s - a
    e1 = (a - (s - z)) + (b - z)
    c = _SPLIT * a
    a_hi = c - (c - a)
    a_lo = a - a_hi
    c = _SPLIT * b
    b_hi = c - (c - b)
    b_lo = b - b_hi
    m = a * b
    e2 = ((a_hi * b_hi - m) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    t = s - m
    e3 = -m - (t - s)
    r = (e3 + e1) - e2
    g = (abs(e3) + abs(e1) + abs(e2)) * _MERGE_GUARD
    low = t + (r - g)
    if low == t + (r + g):
        return low
    return math.nan


@_kernel
def _merge_line_groups(group, probs, merged, first):
    """
    Merges the probabilities of each group of lines in order, as `_merge_groups` does.

    group[j] is the group of line j, numbered in order of first appearance, and probs[j] its
    probability. merged[g] gets the probability of group g and first[g] its first line. Each
    merge is `_merge_pair` bit for bit, by `_merge_certified`. Returns -1, or the first line whose
    merge the caller must do in Python: one with a probability outside [0, 1], where
    `_merge_pair` raises, or one whose rounding `_merge_certified` cannot certify.
    """
    n_groups = 0
    for j in range(group.shape[0]):
        g = group[j]
        p = probs[j]
        if g == n_groups:
            merged[g] = p
            first[g] = j
            n_groups += 1
            continue
        a = merged[g]
        if not (0.0 <= a <= 1.0) or not (0.0 <= p <= 1.0):
            return j
        r = _merge_certified(a, p)
        if r != r:
            return j
        merged[g] = r
    return -1


def _subgroup_line_probabilities(mechanisms, d: int, max_lines_per_mechanism: int) -> list | None:
    """
    The line probability of each mechanism of a model without table mechanisms, as the loop of
    `DetectorErrorModel._line_inputs` computes it, bit for bit, when no mechanism makes that loop
    raise: every probability a float in [0, 1] and every rank within max_lines_per_mechanism.
    None otherwise, for the loop to raise its error.
    """
    probs = [m.probability for m in mechanisms]
    ranks = [len(m.generators) for m in mechanisms]
    if not probs:
        return []
    if not set(map(type, probs)) <= {float}:
        return None
    # A NaN makes the sum NaN, and the sum of floats in [0, 1] is finite.
    total = sum(probs)
    if not (total == total and min(probs) >= 0.0 and max(probs) <= 1.0):
        return None
    top = max(ranks)
    if (d ** top - 1) // (d - 1) > max_lines_per_mechanism:
        return None
    if top == 1 and min(ranks) == 1:
        return probs            # line_probability(pi, d, 1) is pi
    return [p if k == 1 else (1.0 if p == 1.0 else 0.0 if p == 0.0 else _line_probability(p, d, k))
            for p, k in zip(probs, ranks)]


def _line_capacity(gen_ptr, ent_ptr, d: int) -> tuple:
    """
    Output sizes that always suffice for `_expand_lines`: (lines, entries).

    A mechanism with k generators and n entries in all gives at most
    (q**k - 1) / (q - 1) lines of at most n entries each.

    Raises:
        MemoryError: If the sizes do not fit in int64, so the output cannot be allocated.
    """
    k = np.diff(gen_ptr)
    n_ent = np.diff(ent_ptr[gen_ptr])
    n_lines = 0
    n_entries = 0
    for kk in sorted(set(k.tolist())):
        if kk:
            per_mech = (d ** kk - 1) // (d - 1)
            same = k == kk
            n_lines += per_mech * int(np.count_nonzero(same))
            n_entries += per_mech * int(n_ent[same].sum())
    if n_lines >= 1 << 63 or n_entries >= 1 << 63:
        raise MemoryError(f"the line mechanisms need room for {n_entries} entries, too many to allocate")
    return n_lines, n_entries


def _pow_mod(base, exponent: int, d: int) -> np.ndarray:
    """base ** exponent mod q, elementwise, for int64 residues and q < 2**31 (products stay below 2**62)."""
    result = np.ones(len(base), dtype=np.int64)
    square = np.asarray(base, dtype=np.int64) % d
    while exponent:
        if exponent & 1:
            result = result * square % d
        square = square * square % d
        exponent >>= 1
    return result


def _scale_lines(cptr, cval, d: int):
    """
    Scales each line (entries cptr[i]:cptr[i + 1] of cval, sorted by target, non-zero mod q) so its first value is 1.

    Returns (scaled values, solo): solo is None, or (composite q) a bool array marking the lines
    whose first value is not invertible mod q. Those are left unscaled.
    """
    n = len(cptr) - 1
    if n == 0:
        return cval, None
    lead = cval[cptr[:-1]]
    solo = None
    if _is_prime(d):
        inv = _pow_mod(lead, d - 2, d)
    else:
        leads, where = np.unique(lead, return_inverse=True)
        inverses = []
        for v in leads.tolist():
            inverses.append(pow(v, -1, d) if math.gcd(v, d) == 1 else 1)
        inv = np.array(inverses, dtype=np.int64)[where.reshape(-1)]
        solo = np.array([math.gcd(v, d) != 1 for v in leads.tolist()], dtype=bool)[where.reshape(-1)]
    return cval * np.repeat(inv, np.diff(cptr)) % d, solo


def _line_hashes(cptr, ctgt, cval) -> np.ndarray:
    """A 64-bit hash of each line (entries cptr[i]:cptr[i + 1] of ctgt / cval). Equal lines get equal hashes."""
    with np.errstate(over="ignore"):
        x = ctgt.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        x ^= cval.astype(np.uint64) * np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(31)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(29)
        total = np.zeros(len(x) + 1, dtype=np.uint64)
        np.cumsum(x, out=total[1:])
        return total[cptr[1:]] - total[cptr[:-1]] + np.diff(cptr).astype(np.uint64) * np.uint64(0xD6E8FEB86659FD93)


def _line_groups(cptr, ctgt, cval, solo=None) -> np.ndarray:
    """
    Numbers equal lines (entries cptr[i]:cptr[i + 1] of ctgt / cval) in order of first appearance.

    A line marked in `solo` gets a number of its own. A few lines are grouped exactly, by their
    entries. Many lines are compared by a 64-bit hash of their entries, and every line found
    equal to an earlier one is checked entry by entry; a hash collision (never seen in practice)
    falls back to exact grouping.
    """
    n = len(cptr) - 1
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if solo is None:
        from ._backend import _native
        native = _native()
        if native is not None:
            # Exact grouping in one pass, with a hash table that compares the entries themselves.
            group = np.empty(n, dtype=np.int64)
            arrays = [np.ascontiguousarray(a, dtype=np.int64) for a in (cptr, ctgt, cval)]
            if native.line_groups(*arrays, group) >= 0:
                return group
    if n <= 64:
        return _exact_line_groups(cptr, ctgt, cval, solo)
    sizes = np.diff(cptr)
    # Each hash needs scratch proportional to the entries, not just the line count.
    if n <= _LINE_BATCH:
        h = _line_hashes(cptr, ctgt, cval)
    else:
        h = np.empty(n, dtype=np.uint64)
        for lo in range(0, n, _LINE_BATCH):
            ptr = cptr[lo:lo + _LINE_BATCH + 1]
            entries = slice(ptr[0], ptr[-1])
            h[lo:lo + len(ptr) - 1] = _line_hashes(ptr - ptr[0], ctgt[entries], cval[entries])
    line = np.arange(n, dtype=np.int64)
    rep = line.copy()
    normal = line if solo is None else np.flatnonzero(~solo)
    if len(normal):
        _, first, where = np.unique(h[normal], return_index=True, return_inverse=True)
        rep[normal] = normal[first[where.reshape(-1)]]
    dup = np.flatnonzero(rep != line)
    for lo in range(0, len(dup), _LINE_BATCH):
        block = dup[lo:lo + _LINE_BATCH]
        same = sizes[block] == sizes[rep[block]]
        if same.all():
            a = _segments(cptr[block], sizes[block])
            b = _segments(cptr[rep[block]], sizes[block])
            same = (ctgt[a] == ctgt[b]) & (cval[a] == cval[b])
        if not same.all():
            # A hash collision: group exactly instead.
            return _exact_line_groups(cptr, ctgt, cval, solo)
    return np.searchsorted(np.unique(rep), rep)


def _exact_line_groups(cptr, ctgt, cval, solo=None) -> np.ndarray:
    """`_line_groups`, by comparing the entries of the lines themselves."""
    cptr, ctgt, cval = cptr.tolist(), ctgt.tolist(), cval.tolist()
    solo = [False] * (len(cptr) - 1) if solo is None else solo.tolist()
    seen: dict = {}
    group = []
    for i in range(len(cptr) - 1):
        a, b = cptr[i], cptr[i + 1]
        key = i if solo[i] else (tuple(ctgt[a:b]), tuple(cval[a:b]))
        group.append(seen.setdefault(key, len(seen)))
    return np.array(group, dtype=np.int64)


def _segments(starts, counts):
    """The indices starts[i] + 0 .. counts[i] - 1 for every i, concatenated."""
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    offsets = np.zeros(len(counts), dtype=np.int64)
    np.cumsum(counts[:-1], out=offsets[1:])
    return np.repeat(np.asarray(starts, dtype=np.int64) - offsets, counts) + np.arange(total, dtype=np.int64)


def _noise_source(code: int, channel: str, ir_index: int, q0: int, q1: int) -> str:
    """
    The name of a noise gate in DEM files: its channel (for a subgroup N1), IR index and qudits.

    Args:
        code (int): The gate's code (see `_PROBE_COUNT`).
        channel (str): The gate's channel name, read for a subgroup N1 only.
        ir_index (int): Position of the gate in the program IR.
        q0 (int): First qudit.
        q1 (int): Second qudit of an N2 gate, not read for N1.

    Returns:
        str: Such as "N1[f]@3:q0", "N1@3:q0" for an N1 table, or "N2@7:q1,q2". A row of a gate
            with class keys names its subgroup by the class key of its coordinates, such as
            "N1[X*Z*]@3:q0" or "N2[Z*,Z*]@7:q1,q2".
    """
    name = _CLASS_CODE_NAMES.get(code)
    if name is not None:
        if code > _N2_CLASS_BASE:
            return f"N2[{name}]@{ir_index}:q{q0},q{q1}"
        return f"N1[{name}]@{ir_index}:q{q0}"
    if code == 3 or code == _N2_TABLE:
        return f"N2@{ir_index}:q{q0},q{q1}"
    if code == _N1_TABLE:
        return f"N1@{ir_index}:q{q0}"
    return f"N1[{channel}]@{ir_index}:q{q0}"


# The split of a table of class keys (see `_table_of_pauli_probs`) by its entries:
# (q, number of qudits, entries with their types) -> ((code, pi_T), ...).  The split depends on
# the entries alone, so the gates of a circuit, and of the circuits after it, that are given tables
# with the same entries share one.  Only tables that passed the checks are kept.
_CLASS_SPLITS: dict = {}
_MAX_CLASS_SPLITS = 1024


def _cached_class_split(pauli_probs, d: int, num_qudits: int):
    """
    The split that `_table_of_pauli_probs` returns for a dict of class keys, from _CLASS_SPLITS,
    or None when it holds no entry for the table (or the table is not a dict with hashable entries).
    """
    if type(pauli_probs) is not dict:
        return None
    try:
        return _CLASS_SPLITS.get((d, num_qudits, tuple((k, type(v), v) for k, v in pauli_probs.items())))
    except TypeError:
        return None


def _split_of_pauli_probs(pauli_probs, d: int, num_qudits: int, name: str):
    """`_table_of_pauli_probs`, with the split of a table of class keys kept in _CLASS_SPLITS."""
    split = _cached_class_split(pauli_probs, d, num_qudits)
    if split is not None:
        return split
    table = _table_of_pauli_probs(pauli_probs, d, num_qudits, name)
    if type(table) is tuple and type(pauli_probs) is dict:
        try:
            key = (d, num_qudits, tuple((k, type(v), v) for k, v in pauli_probs.items()))
            hash(key)
        except TypeError:
            return table
        if len(_CLASS_SPLITS) >= _MAX_CLASS_SPLITS:
            _CLASS_SPLITS.clear()
        _CLASS_SPLITS[key] = table
    return table


# The rows of `_class_rows` by the entries of the table, as in _CLASS_SPLITS.
_CLASS_ROWS: dict = {}


def _class_rows(d: int):
    """
    The `class_rows(pauli_probs, num_qudits)` that sdim._native's noise rows call for a gate whose
    params hold pauli_probs alone: the rows `_noise_rows` makes of a table of class keys, as
    (channel, code, pi_T) for each subgroup of its split, or None for a table of Pauli keys (which
    `_noise_rows` reads itself).  It raises what `_table_of_pauli_probs` raises; the native call then
    gives None, and `_noise_rows` raises the same error, naming the gate.  The rows of a table are
    kept by its entries (with their types), as its split is in _CLASS_SPLITS.
    """
    known = _CLASS_ROWS

    def class_rows(pauli_probs, num_qudits):
        key = None
        if type(pauli_probs) is dict:
            try:
                key = (d, num_qudits, tuple([(k, type(v), v) for k, v in pauli_probs.items()]))
                rows = known.get(key)
            except TypeError:
                key = rows = None
            if rows is not None:
                return rows
        split = _split_of_pauli_probs(pauli_probs, d, num_qudits, "pauli_probs")
        if type(split) is not tuple:
            return None
        rows = tuple((_CLASS_CODE_NAMES[code], code, float(pi)) for code, pi in split)
        if key is not None:
            if len(known) >= _MAX_CLASS_SPLITS:
                known.clear()
            known[key] = rows
        return rows
    return class_rows


def _noise_rows(noise, d: int, n_qudits: int) -> tuple:
    """
    Reads the noise gates of a circuit: channel, probability and table of each one.

    This is the one place that turns an N1 or N2 gate into what a model needs. `_compile` calls
    it for the detector error model and `sdim.magic` for the model of a circuit with T gates,
    so both read every channel the same way and raise the same errors.

    Args:
        noise: The noise gates in circuit order, as pairs (instruction, IR index). The IR index
            counts the instructions that are not the identity and is the number in the gate's
            name in DEM files. The qudit indices have been checked against the circuit.
        d (int): Qudit dimension, a Python int.
        n_qudits (int): Number of qudits. Negative indices count back from the end.

    Returns:
        tuple: (ir_indices, gate_ids, q0s, q1s, channels, codes, probs, pis, tables, gate_rows),
            one entry per row. A row is a gate, except that a gate with class keys gives one row
            per subgroup of its split (see `_class_split`), none when its table is empty, and
            gate_rows holds the position in `noise` of each row's gate. q1 is -1 for N1. The code
            selects the unit faults of the row (see `_PROBE_COUNT`). prob is the probability as
            written and pi the firing probability of the subgroup mechanism, or the total of the
            table. A class row has its class key (such as "X*Z*" or "Z*,Z*") as channel and pi_T
            as prob and pi. tables holds the `PauliTable` of a table gate and None for the
            others. Gates whose tables have the same rows share one table.

    Raises:
        ValueError: If an N1 gate has an unknown noise channel, a `pauli_probs` table or a
            `prob_dist` is not valid or is combined with other parameters, a probability is
            above the fully mixing value, a table of class keys has no split into independent
            subgroup mechanisms, or an N2 gate with class keys acts on one qudit twice. The
            first bad gate in circuit order is reported.
    """
    # Noise gates in IR order. Raise on the first bad one, as compile_unit_responses always has.
    # Consecutive gates that share a params dict (one add_gate call) share its parsed values.
    den = {k: 1.0 - 1 / d ** k for k in (1, 2, 4)}
    from ._backend import _native
    native = _native()
    if native is not None and type(noise) is list:
        # Plain gates only (prob and a channel d, f or p); None for anything else, errors included.
        rows = native.noise_rows(noise, _N1, n_qudits, den[1], den[2], den[4], _class_rows(d))
        if rows is not None:
            return rows
    rows = []
    add_row = rows.append
    parsed_params = parsed_gate = parsed = None
    # Tables are shared by content: gates whose tables have the same rows get one PauliTable. A
    # table object seen before is not read again; the entry keeps it alive, so its id stays its own.
    seen_tables: dict = {}
    shared_tables: dict = {}
    gate_tables: dict = {}
    parsed_table = parsed_split = table = None

    def table_of(source, num_qudits, name):
        seen = seen_tables.get((id(source), num_qudits))
        if seen is not None:
            return seen[1]
        if num_qudits:
            table = _split_of_pauli_probs(source, d, num_qudits, name)
        else:
            table = _table_of_prob_dist(source, d, name)
        table = shared_tables.setdefault(table, table)
        seen_tables[(id(source), num_qudits)] = (source, table)
        return table

    gate_rows = []
    for position, (instr, ir_index) in enumerate(noise):
        params = instr.params
        g = instr.gate_id
        if params is not parsed_params or g != parsed_gate:
            parsed = None
        if g == _N1:
            q0 = int(instr.qudit_index)
            if parsed is None:
                if params.get("pauli_probs") is not None:
                    if len(params) != 1:
                        raise ValueError(f"N1@{ir_index}:q{q0}: pauli_probs gives the whole channel and cannot be "
                                         f"combined with {' or '.join(sorted(set(params) - {'pauli_probs'}))}.")
                    table = table_of(params["pauli_probs"], 1, f"N1@{ir_index}:q{q0}")
                    if type(table) is tuple:
                        channel, code, rank, p, pi = "class", -1, 0, 0.0, 0.0
                    else:
                        channel, code, rank = "table", _N1_TABLE, 0
                        p = pi = table.probability
                else:
                    channel = params.get("noise_channel", params.get("channel", "d"))
                    p = float(params.get("prob", 0.0))
                    if channel not in ("d", "f", "p"):
                        raise ValueError(f"N1 noise_channel must be 'd', 'f' or 'p', not {channel!r}.")
                    code = _N1_CODES[channel]
                    rank = 2 if code == 0 else 1
                    pi = p / den[rank]
            q1 = -1
        else:
            q0, q1 = int(instr.qudit_index), int(instr.target_index)
            if parsed is None:
                if params.get("pauli_probs") is not None:
                    if len(params) != 1:
                        raise ValueError(f"N2@{ir_index}:q{q0},q{q1}: pauli_probs gives the whole channel and "
                                         "cannot be combined with "
                                         f"{' or '.join(sorted(set(params) - {'pauli_probs'}))}.")
                    table = table_of(params["pauli_probs"], 2, f"N2@{ir_index}:q{q0},q{q1}")
                    if type(table) is tuple:
                        channel, code, rank, p, pi = "class2", -1, 0, 0.0, 0.0
                    else:
                        channel, code, rank = "table2", _N2_TABLE, 0
                        p = pi = table.probability
                elif params.get("prob_dist", None) is not None:
                    # A general two-qudit channel: a table of its non-zero entries. params["prob"],
                    # if there is one, is not read, as in the simulators.
                    table = table_of(params["prob_dist"], 0, f"N2@{ir_index}:q{q0},q{q1}")
                    channel, code, rank = "table2", _N2_TABLE, 0
                    p = pi = table.probability
                else:
                    p = float(params.get("prob", 0.0))
                    channel, code, rank = "d2", 3, 4
                    pi = p / den[rank]
            if q1 < 0 and q1 >= -n_qudits:
                q1 += n_qudits
        # Negative indices count back from the end of the circuit (N2's second one just above), as
        # Program._build_ir counts them; the first pass has rejected any outside the circuit.
        if q0 < 0 and q0 >= -n_qudits:
            q0 += n_qudits
        if parsed is None:
            if rank and pi > 1.0 + 1e-12:
                name = f"N2@{ir_index}:q{q0},q{q1}" if code == 3 else f"N1[{channel}]@{ir_index}:q{q0}"
                raise ValueError(f"{name}: prob={p} is above the fully mixing value {den[rank]}. "
                                 "The compact DEM can only represent noise up to full mixing.")
            parsed = (channel, code, p, min(pi, 1.0))
            parsed_params, parsed_gate = params, g
            parsed_table = table if code == _N1_TABLE or code == _N2_TABLE else None
            # The rows of a gate with class keys: (channel, code, prob, pi) of each subgroup.
            parsed_split = [(_CLASS_CODE_NAMES[row_code], row_code, pi_t, pi_t) for row_code, pi_t in table] \
                if code == -1 else None
        if parsed_split is not None:
            if g == _N2 and q0 == q1:
                raise ValueError(f"N2@{ir_index} acts on qudit {q0} twice; a two-qudit gate needs two different "
                                 "qudits")
            for split_row in parsed_split:
                gate_rows.append(position)
                add_row((ir_index, g, q0, q1) + split_row)
            continue
        if parsed_table is not None:
            gate_tables[len(rows)] = parsed_table
        gate_rows.append(position)
        add_row((ir_index, g, q0, q1) + parsed)
    if rows:
        ir_indices, gate_ids, q0s, q1s, channels, codes, probs, pis = (list(col) for col in zip(*rows))
    else:
        ir_indices, gate_ids, q0s, q1s, channels, codes, probs, pis = ([] for _ in range(8))
    # The PauliTable of each table gate, None for the others. Only the table gates were recorded.
    tables = [None] * len(rows)
    for row, table in gate_tables.items():
        tables[row] = table

    return ir_indices, gate_ids, q0s, q1s, channels, codes, probs, pis, tables, gate_rows


def _noise_probes(codes, q0s, q1s) -> tuple:
    """
    The unit-fault probes of the noise gates read by `_noise_rows`.

    Args:
        codes (list): Code of each gate.
        q0s (list): First qudit of each gate.
        q1s (list): Second qudit of each N2 gate.

    Returns:
        tuple: (code_arr, q0_arr, q1_arr, probe_start, probe_loc, noise_qudit, noise_kind).
            Gate i has the probes probe_start[i]:probe_start[i + 1]. Probe k belongs to gate
            probe_loc[k] and is a unit X (noise_kind[k] = 0) or Z (1) fault on qudit
            noise_qudit[k].
    """
    # Unit-fault probes of the noise gates. A probe (qudit, 0) is an X fault and (qudit, 1) a Z fault.
    code_arr = np.array(codes, dtype=np.int64)
    probe_start = np.zeros(len(codes) + 1, dtype=np.int64)
    probe_start[1:] = np.cumsum(_PROBE_COUNT[code_arr])
    n_noise_probes = int(probe_start[-1])
    probe_loc = np.repeat(np.arange(len(codes), dtype=np.int64), _PROBE_COUNT[code_arr])
    local = np.arange(n_noise_probes, dtype=np.int64) - probe_start[probe_loc]
    probe_code = code_arr[probe_loc]
    q0_arr = np.array(q0s, dtype=np.int64)
    q1_arr = np.array(q1s, dtype=np.int64)
    noise_qudit = np.where(_PROBE_QUDIT[probe_code, local] == 0, q0_arr[probe_loc], q1_arr[probe_loc])
    noise_kind = _PROBE_KIND[probe_code, local]
    return code_arr, q0_arr, q1_arr, probe_start, probe_loc, noise_qudit, noise_kind


class _Compiled:
    """
    Unit-fault responses of every noise gate, as flat arrays.

    Noise gate i has unit-fault probes probe_start[i]:probe_start[i + 1], and
    probe k has response entries ptr[k]:ptr[k + 1] in tgt (targets, in
    increasing order) and val (non-zero coefficients mod q). Both kernels give
    the entries sorted by target, and that is the dict order of every response
    and generator built from them.
    """

    no_tables = False   # True when no noise gate has a table (tables is all None)

    def __init__(self, dimension, num_detectors, num_observables, detector_labels, observable_labels,
                 ir_index, gate_id, codes, channels, q0, q1, prob, pi, tables, probe_start, ptr, tgt, val):
        self.dimension = dimension
        self.num_detectors = num_detectors
        self.num_observables = num_observables
        self.detector_labels = detector_labels
        self.observable_labels = observable_labels
        self.ir_index = ir_index          # lists, one entry per noise gate
        self.gate_id = gate_id
        self.codes = codes
        self.channels = channels
        self.q0 = q0
        self.q1 = q1
        self.prob = prob
        self.pi = pi
        self.tables = tables              # the PauliTable of a table gate, None for the others
        self.probe_start = probe_start    # arrays
        self.ptr = ptr
        self.tgt = tgt
        self.val = val

    def source(self, i: int) -> str:
        return _noise_source(self.codes[i], self.channels[i], self.ir_index[i], self.q0[i], self.q1[i])

    def locations(self) -> list:
        """The `NoiseLocation` list that `compile_unit_responses` returns."""
        tgt, val, ptr = self.tgt.tolist(), self.val.tolist(), self.ptr.tolist()
        responses = [dict(zip(tgt[a:b], val[a:b])) for a, b in zip(ptr[:-1], ptr[1:])]
        start = self.probe_start.tolist()
        out = []
        for i in range(len(self.codes)):
            if self.gate_id[i] == _N2:
                qudits = (self.q0[i], self.q1[i])
            else:
                qudits = (self.q0[i],)
            out.append(NoiseLocation(self.ir_index[i], self.gate_id[i], qudits, self.channels[i], self.prob[i],
                                     self.pi[i], responses[start[i]:start[i + 1]], self.source(i), self.tables[i]))
        return out

    def mechanisms(self, merge: bool) -> list:
        """
        The mechanisms of `DetectorErrorModel.from_circuit`.

        Every noise gate with prob > 0 and a visible unit fault gives one mechanism whose
        generators are its non-empty responses. A subgroup of the split of a gate with class
        keys is a row of its own here, and gives one mechanism in the same way. A table gate
        gives a table mechanism instead:
        its generators are all its responses, in the order of the table's coordinates, the
        empty ones included, and its probability is the total of its table. It is left out
        when every row of its table is zero on the responses that are not empty, since no
        detector or observable sees such a gate. With `merge`, the
        result is the one `DetectorErrorModel.merge_lines` gives: rank-1 subgroup mechanisms
        scaled so their first coefficient is 1 and merged by line in order of first
        appearance, then the others, table mechanisms among them, in circuit order.
        """
        n_loc = len(self.codes)
        if n_loc == 0:
            return []
        d = self.dimension
        start = self.probe_start
        pi = self.pi
        has_table = None if self.no_tables else _CODE_TABLE[np.array(self.codes, dtype=np.int64)]
        any_table = has_table is not None and bool(has_table.any())
        if not any_table:
            native = _backend._native()
            if native is not None:
                # The mechanisms below, made in one pass over the arrays.
                out = native.dem_mechanisms(ErrorMechanism, _CLASS_NAME_LIST, d, merge,
                                            self.codes, self.channels, self.ir_index, self.q0, self.q1,
                                            self.prob, pi, start, self.ptr, self.tgt, self.val)
                if out is not None:
                    return out
        if has_table is None:
            has_table = _CODE_TABLE[np.array(self.codes, dtype=np.int64)]
        nonempty = np.diff(self.ptr) > 0
        # Every noise gate has at least one probe, so reduceat sees no empty segment.
        rank = np.add.reduceat(nonempty.astype(np.int64), start[:-1])
        prob = np.array(self.prob, dtype=np.float64)
        keep = (rank > 0) & ~(prob <= 0.0)
        tgt, val, ptr = self.tgt.tolist(), self.val.tolist(), self.ptr.tolist()
        nonempty_list = nonempty.tolist()
        start_list = start.tolist()
        tables = self.tables
        # A table gate with an empty response is seen only if a row of its table has a non-zero
        # coefficient on a response that is not empty. This is looked up once per table and
        # pattern of empty responses (at most 2**num_coords patterns), not once per gate.
        seen_rows: dict = {}
        for i in np.flatnonzero(keep & has_table & (rank < np.diff(start))).tolist():
            pattern = tuple(nonempty_list[start_list[i]:start_list[i + 1]])
            key = (id(tables[i]), pattern)
            seen = seen_rows.get(key)
            if seen is None:
                seen = seen_rows[key] = bool(tables[i].coefficients[:, np.array(pattern)].any())
            keep[i] = seen

        def generators(i):
            return [dict(zip(tgt[ptr[k]:ptr[k + 1]], val[ptr[k]:ptr[k + 1]]))
                    for k in range(start_list[i], start_list[i + 1]) if nonempty_list[k]]

        def mechanism(i):
            table = tables[i]
            if table is None:
                return ErrorMechanism(pi[i], generators(i), self.source(i))
            # Positional generators: one per coordinate of the table, empty or not.
            return ErrorMechanism(pi[i], [dict(zip(tgt[ptr[k]:ptr[k + 1]], val[ptr[k]:ptr[k + 1]]))
                                          for k in range(start_list[i], start_list[i + 1])], self.source(i), table)

        if not any_table:
            # No table gate: every gate takes the subgroup form directly.
            def mechanism(i):
                return ErrorMechanism(pi[i], generators(i), self.source(i))

        if not merge:
            return [mechanism(i) for i in np.flatnonzero(keep).tolist()]

        ones = np.flatnonzero(keep & (rank == 1) & ~has_table)
        higher = np.flatnonzero(keep & ((rank > 1) | has_table)).tolist()
        # The one non-empty probe of each rank-1 gate (only read for those gates).
        probe_loc = np.repeat(np.arange(n_loc, dtype=np.int64), np.diff(start))
        nonempty_probe = np.full(n_loc, -1, dtype=np.int64)
        hits = np.flatnonzero(nonempty)
        nonempty_probe[probe_loc[hits]] = hits
        probes = nonempty_probe[ones]
        # Their entries, already sorted by target within each mechanism.
        sizes = self.ptr[probes + 1] - self.ptr[probes]
        entries = _segments(self.ptr[probes], sizes)
        ctgt = self.tgt[entries]
        cval = self.val[entries]
        cptr = np.zeros(len(probes) + 1, dtype=np.int64)
        np.cumsum(sizes, out=cptr[1:])
        cval, solo = _scale_lines(cptr, cval, d)
        group = _line_groups(cptr, ctgt, cval, solo)

        ones = ones.tolist()
        out = _merge_groups(group.tolist(), [pi[i] for i in ones], [self.source(i) for i in ones],
                            ctgt.tolist(), cval.tolist(), cptr.tolist())
        out += [mechanism(i) for i in higher]
        return out



def is_store(operations) -> bool:
    """Whether `operations` is a circuit's _OperationStore (see sdim._backend.compile_operations)."""
    return type(operations) is _OperationStore


def _split_noise_loop(operations, n_qudits: int) -> tuple:
    """
    The pass of `_compile` over the circuit: (kept, noise, plain), the non-noise ops other than
    the identity, each noise gate as (instruction, IR index, number of kept ops before it), and
    whether every noise gate can be left out of the circuit handed to `Program._build_ir`.

    Raises:
        IndexError: For the first gate on a qudit outside the circuit.
    """
    kept = []
    keep = kept.append
    noise = []
    add_noise = noise.append
    plain = True
    checked = checked_gate = None
    ir_index = -1
    lo = -n_qudits
    for instr in operations:
        g = instr.gate_id
        # The simulators reject a gate on a qudit outside the circuit, the identity included. Checking
        # here also keeps an index beyond int64 out of the IR arrays. DETECTOR, LOGICAL_OBSERVABLE and
        # TICK (ids 19 to 21) act on no qudit, and only two-qudit gates have a target.
        q = instr.qudit_index
        if q is not None and not lo <= q < n_qudits and g not in (19, 20, 21):
            raise IndexError(f"a gate acts on qudit {q}, but the circuit has {n_qudits} qudits")
        q = instr.target_index
        if q is not None and not lo <= q < n_qudits and (g in _TWO_QUDIT_FRAME_GATES or g == _N2):
            raise IndexError(f"a gate acts on qudit {q}, but the circuit has {n_qudits} qudits")
        if g == 0:
            continue
        ir_index += 1
        if g == _N1 or g == _N2:
            add_noise((instr, ir_index, len(kept)))
            # add_gate gives all the gates of one call the same params dict; check it once.
            if plain and (instr.params is not checked or g != checked_gate):
                plain = _plain_noise_gate(instr)
                checked, checked_gate = instr.params, g
        else:
            keep(instr)
    return kept, noise, plain


def _split_noise(operations, n_qudits: int, d: int = 0) -> tuple | None:
    """
    `_split_noise_loop`, with the gate ids and qudits read in one pass by sdim._native and the
    checks and the split done on arrays: the same result and errors.  None when the fields
    cannot be read that way.

    From a store, with d given, noise may instead be (rows, kept before): `_noise_rows` of the
    noise gates, read by sdim._native from the store's arrays without making their instructions,
    and the number of kept ops before each one. That is only done when every noise gate is plain
    (see `_plain_noise_gate`), so plain is then True.
    """
    from ._backend import instruction_fields
    fields = instruction_fields(operations)
    if fields is None:
        return None
    gid, qudit, target, qudit_none, target_none = fields
    from ._backend import _native
    # sdim._native when it is there (instruction_fields read these with it): one pass.
    split = _native().split_noise_fields(gid, qudit, target, qudit_none, target_none, n_qudits)
    if type(split[0]) is str:
        i = split[1]
        q = operations[i].qudit_index if split[2] else operations[i].target_index
        raise IndexError(f"a gate acts on qudit {q}, but the circuit has {n_qudits} qudits")
    kept_mask, noise_at, ir_index, kept_before = split
    if is_store(operations):
        # The kept operations as a store of their own, and new instructions for the noise gates.
        kept = operations.subset(kept_mask)
        rows = _store_noise_rows(operations, noise_at, ir_index, gid, qudit, target, d, n_qudits) if d else None
        if rows is not None:
            return kept, (rows, kept_before), True
        noise_ops = operations.instructions_at(noise_at.tolist())
    else:
        get = operations.__getitem__
        kept = list(map(get, np.flatnonzero(kept_mask).tolist()))
        noise_ops = list(map(get, noise_at.tolist()))
    noise = list(zip(noise_ops, ir_index.tolist(), kept_before))
    plain = True
    checked = checked_gate = None
    for instr in noise_ops:
        g = instr.gate_id
        # add_gate gives all the gates of one call the same params dict; check it once.
        if instr.params is not checked or g != checked_gate:
            if not _plain_noise_gate(instr):
                plain = False
                break
            checked, checked_gate = instr.params, g
    return kept, noise, plain


def _store_noise_rows(store, noise_at, ir_index, gid, qudit, target, d: int, n_qudits: int):
    """`_noise_rows` of the noise gates at noise_at of a store, read by sdim._native, or None."""
    native = _backend._native()
    if native is None:
        return None
    arrays = store.block_arrays()
    if arrays is None:
        return None
    ends, params = arrays[0], arrays[3]
    den = [1.0 - 1 / d ** k for k in (1, 2, 4)]
    return native.noise_rows_arrays(gid[noise_at], qudit[noise_at], target[noise_at],
                                    np.searchsorted(ends, noise_at, side="right").astype(np.int64), params,
                                    ir_index.astype(np.int64), _N1, n_qudits, *den)


# A detector expression that is a sum of record references, each scaled by an optional integer
# literal on either side, with an optional minus sign before the first: rec[-1] + rec[-2],
# 2 * rec[-1] - rec[-3], -rec[0], ...  Only ASCII digits and spaces; integer literals as Python
# writes them (no leading zeros).
_LINEAR_INT = r"(?:0|[1-9][0-9]*)"
_LINEAR_TERM = (rf"(?:({_LINEAR_INT}) *\* *)?rec *\[ *([+-]?) *([0-9]+) *\](?: *\* *({_LINEAR_INT}))?")
_LINEAR_SOURCE = re.compile(rf" *-? *{_LINEAR_TERM}(?: *[+-] *{_LINEAR_TERM})* *")
_LINEAR_PART = re.compile(rf"([+-]?) *{_LINEAR_TERM}")


def _linear_terms(expr: str, d: int):
    """
    What `_store_resolver`'s resolve makes of a detector expression that _LINEAR_SOURCE matches,
    without compiling it: its function is `_detector_mod` of a linear form with integer coefficients,
    which `_symbolic_result` reads exactly and finds affine with no constant term at every q.  The
    record indices and coefficients are those of `_record_template` and of the verdict, in the
    order resolve adds them up: (records needed, shifted, records, coefficients), or None when
    `_record_template` gives None (references of mixed signs).
    """
    position, records, coefficients = {}, [], []
    negative = None
    needed = 0
    for sign, left, ref_sign, ref, right in _LINEAR_PART.findall(expr):
        k = int(ref_sign + ref)
        if negative is None:
            negative = k < 0
        elif (k < 0) != negative:
            return None
        needed = max(needed, -k if k < 0 else k + 1)
        c = int(left or 1) * int(right or 1)
        j = position.get(k)
        if j is None:
            j = position[k] = len(records)
            records.append(k)
            coefficients.append(0)
        coefficients[j] += -c if sign == "-" else c
    # rec[k] is record needed + k for k < 0 at `needed` records; distinct k are distinct records.
    terms = [(needed + k if k < 0 else k, c % d) for k, c in zip(records, coefficients)]
    terms = [(a, c) for a, c in terms if c]
    return needed, bool(negative), tuple(a for a, _ in terms), tuple(c for _, c in terms)


def _store_resolver(d: int):
    """
    The `resolve(expr)` of sdim._native's store_terms for `_store_coefficients` at dimension q:
    None (no fast path), (records needed, the reason the detector's function is not affine), or
    (records needed, shifted, records, coefficients), cached in _STORE_TERMS.  Expressions that
    _LINEAR_SOURCE matches are read without compiling them (`_linear_terms`), unless a test has
    replaced a function that decides them.
    """
    record_templates, compiled_detectors = _detector_caches()
    known = _KNOWN_FORMS
    terms_of = _STORE_TERMS
    if len(terms_of) > _MAX_KNOWN_FORMS:
        terms_of.clear()
    linear = _LINEAR_DECIDERS == (_program_module._record_template, _program_module._compile_detector,
                                  _decide_form, _symbolic_result)

    def resolve(expr):
        cached = terms_of.get((expr, d))
        if cached is not None and (cached[0] is None or cached[0] in known):
            return cached[1]
        if linear and type(expr) is str and _LINEAR_SOURCE.fullmatch(expr):
            result = _linear_terms(expr, d)
            if result is not None:
                terms_of[expr, d] = (None, result)
            return result
        template = record_templates.get(expr)
        if template is None:
            return None
        function = compiled_detectors.get((template[0], d))
        if function is None or not _compiled_by_sdim(function):
            return None
        arguments = template[1]
        form = known.get((function.__code__, len(arguments), d))
        if form is None:
            return None
        if type(form) is str:
            result = (template[2], form)
        else:
            # The coefficient of each record of the template, as _detector_coefficients adds them up.
            merged = {}
            for a, c in zip(arguments, form[1:]):
                if c:
                    merged[a] = (merged.get(a, 0) + c) % d
            terms = [(a, c) for a, c in merged.items() if c]
            result = (template[2], bool(template[3]), tuple(a for a, _ in terms), tuple(c for _, c in terms))
        terms_of[expr, d] = ((function.__code__, len(arguments), d), result)
        return result
    return resolve


def _store_coefficients(operations, detector_at: np.ndarray, detector_seen: np.ndarray, d: int):
    """
    What `_detector_coefficients` gives for the detectors of a store at detector_at, as flat
    (record, target, coefficient) lists, where every detector takes the usual case of
    `sdim.program._store_detectors` (a params dict whose str expression has a cached template
    and function, with its references in range) and the verdict on its function is already in
    `_KNOWN_FORMS`: (num detectors, num observables, detector labels, observable labels, records,
    targets, coefficients, error).  Targets count the detectors and then the observables; error
    is the message of the first detector or observable that is not affine, raised by the caller
    where `_detector_coefficients` would raise it.  None otherwise, with nothing done.
    """
    native = _backend._native()
    arrays = operations.block_arrays()
    if native is None or arrays is None:
        return None
    resolve = _store_resolver(d)
    out = native.store_terms(arrays[0], arrays[1], arrays[3], detector_at, detector_seen, resolve)
    if out is None:
        return None
    n_det, n_obs, det_labels, obs_labels, recs, tgt, coefs, error = out
    if error is not None:
        is_logical, index, label, reason = error
        error = f"logical observable L{index}" if is_logical else f"detector D{index}"
        if label:
            error += f" ({label!r})"
        error += f" {reason}"
    return n_det, n_obs, det_labels, obs_labels, recs, tgt, coefs, error


def _store_split(operations, circuit: Circuit, n_qudits: int, d: int):
    """
    For a circuit held as a store whose noise gates `_split_noise` reads from its arrays (every
    one of them plain): (IR, detector data, noise) as `_compile` makes them from `_split_noise`
    and `Program._build_ir` of the circuit without its noise gates, or None, with nothing done
    that those leave undone, for `_compile` to take that path.  sdim._native's store_ir builds the
    IR of the whole circuit, from which the rows of the noise gates are dropped, so the store of
    the other gates is never made; the build draws nothing, so the random state needs no saving.
    """
    native = _backend._native()
    if native is None or not is_store(operations) or operations.block_arrays() is None:
        return None
    gid, qudit, target, qudit_none, target_none = operations.fields()
    split = native.split_noise_fields(gid, qudit, target, qudit_none, target_none, n_qudits)
    if type(split[0]) is str:
        return None         # _split_noise raises
    _, noise_at, ir_index, kept_before = split
    rows = _store_noise_rows(operations, noise_at, ir_index, gid, qudit, target, d, n_qudits)
    if rows is None:
        return None
    fast = _store_ir(circuit, circuit.num_qudits, circuit.dimension)
    if fast is None:
        return None
    ir_rows, _, _, _, detector_at, detector_seen, seen_measurements, _ = fast
    coefficients = None
    if type(circuit.dimension) is int:
        coefficients = _store_coefficients(operations, detector_at, detector_seen, d)

    def detector_info():
        (detector_data, detector_list, _, _, num_detector_events,
         num_logical_operators, _) = _store_detectors(operations, detector_at, detector_seen, circuit.dimension)
        return DetectorData(
            detector_data=detector_data,
            detector_functions=detector_list,
            total_measurements=seen_measurements,
            num_detector_events=num_detector_events,
            num_logical_operators=num_logical_operators
        )
    if ir_index.shape[0]:
        keep = np.ones(ir_rows.shape[0], dtype=np.bool_)
        keep[ir_index] = False
        ir_rows = ir_rows[keep]
    return (ir_rows.view(_IR_DTYPE).reshape(-1), detector_info() if coefficients is None else detector_info,
            (rows, kept_before), coefficients)


# The functions whose verdicts _linear_terms gives without calling them.
_LINEAR_DECIDERS = (_program_module._record_template, _program_module._compile_detector, _decide_form,
                    _symbolic_result)

# (1 - 1/q, 1 - 1/q**2, 1 - 1/q**4) of _store_noise_rows, by q.
_NOISE_DENOMINATORS: dict = {}


def _store_compiled(operations, circuit: Circuit, n_qudits: int, d: int, merge: bool | None = None):
    """
    The _Compiled of `_compile` for a circuit held as a store, from sdim._native's dem_compile_store
    (the steps of `_store_split` and of `_compile` after it, in one call), or None, with nothing
    done that `_compile` leaves undone, where those take another path or raise.
    With a bool `merge`, try the blocks directly, returning counts, labels and mechanisms
    when the response arrays need not escape the native call.
    """
    native = _backend._native()
    if native is None or not is_store(operations):
        return None
    if (type(circuit.dimension) is not int or type(n_qudits) is not int
            or not 2 <= d < 2 ** 31 or not 0 <= n_qudits < 2 ** 62):
        return None
    den = _NOISE_DENOMINATORS.get(d)
    if den is None:
        if len(_NOISE_DENOMINATORS) > 64:
            _NOISE_DENOMINATORS.clear()
        den = _NOISE_DENOMINATORS[d] = [1.0 - 1 / d ** k for k in (1, 2, 4)]
    if merge is not None:
        out = native.dem_from_blocks(operations.flat(), n_qudits, circuit.dimension, d, _store_resolver(d), _N1,
                                     *den, _PROBE_COUNT, _PROBE_QUDIT_FLAT, _PROBE_KIND_FLAT, _CODE_TWO_QUDIT_INT,
                                     _class_rows(d), ErrorMechanism, _CLASS_NAME_LIST, merge,
                                     _program_module._NON_CLIFFORD_SCAN)
    else:
        arrays = operations.block_arrays()
        if arrays is None:
            return None
        out = native.dem_compile_store(arrays[0], arrays[1], arrays[2], arrays[3], arrays[5], arrays[6], n_qudits,
                                       circuit.dimension, d, _store_resolver(d), _N1, *den,
                                       _PROBE_COUNT, _PROBE_QUDIT_FLAT, _PROBE_KIND_FLAT, _CODE_TWO_QUDIT_INT,
                                       _class_rows(d))
    if out is None or len(out) == 5:
        return out
    compiled = _Compiled(d, *out)
    compiled.no_tables = True
    return compiled


def _split_build(circuit: Circuit, operations, n_qudits: int, d: int) -> tuple:
    """(IR, detector data, noise, plain) of `_compile` from `_split_noise` and `Program._build_ir`."""
    split = _split_noise(operations, n_qudits, d)
    kept, noise, plain = split if split is not None else _split_noise_loop(operations, n_qudits)

    built = circuit
    if plain:
        if is_store(kept):
            # copy.copy would make the circuit's instructions (see Circuit.__getstate__).
            built = object.__new__(type(circuit))
            built.__dict__.update(circuit.__dict__)
        else:
            built = copy.copy(circuit)
        built.operations = kept
    # _build_ir also samples one shot of noise, which is not used.
    ir_array, _, detector_info = Program._build_ir([built], 1, rng=unread_draws())
    return ir_array, detector_info, noise, plain


def _compile(circuit: Circuit, backward: bool | None = None) -> _Compiled:
    """
    Computes the unit-fault responses of every noise gate. See `compile_unit_responses`.

    With `backward` (the default is `_BACKWARD`), one backward sweep over the
    circuit gives every response (`_backward_kernel`); otherwise every unit
    fault is pushed forward to the end of the circuit (`_probe_kernel`), which
    costs time quadratic in the number of rounds of a memory circuit. Both give
    the same responses, with their entries sorted by target, and the same
    model.

    The noise gates are left out of the circuit handed to `Program._build_ir`
    when that does not change what it returns or raises, since it would
    otherwise draw a noise sample for each of them.
    """
    # Before any other work: T and T_INV are not Clifford gates (see sdim.magic).
    _refuse_non_clifford_gates([circuit], "sdim.dem")
    if backward is None:
        backward = _BACKWARD
    # A NumPy integer dimension would overflow in the coefficient arithmetic below.
    d = _plain_int(circuit.dimension)
    n_qudits = circuit.num_qudits

    # One pass over the circuit: the non-noise ops, and each noise gate with its IR index
    # (_build_ir drops identity gates, id 0) and the number of non-noise ops before it.
    operations = _backend.compile_operations(circuit)
    if backward:
        compiled = _store_compiled(operations, circuit, n_qudits, d)
        if compiled is not None:
            return compiled
    fused = _store_split(operations, circuit, n_qudits, d) if backward else None
    coefficients = None
    if fused is not None:
        ir_array, detector_info, noise, coefficients = fused
        plain = True
    else:
        ir_array, detector_info, noise, plain = _split_build(circuit, operations, n_qudits, d)
    gid = np.ascontiguousarray(ir_array["gate_id"], dtype=np.int64)
    qa = np.ascontiguousarray(ir_array["qudit_index"], dtype=np.int64)
    qb = np.ascontiguousarray(ir_array["target_index"], dtype=np.int64)
    n_ops = len(gid)

    scalar = np.ascontiguousarray(ir_array["scalar"], dtype=np.int64)
    # The passes below in sdim._native (dem_core.cpp) when it covers the circuit: the same arrays and errors.
    native = _backend._native()
    prep = native.dem_prep(gid, qa, qb, scalar, n_qudits, d) if native is not None and backward else None
    if prep is not None:
        qb, mul_a, mul_inv, rec_of_op, n_recs, error = prep
        if error is not None:
            if error[0] == "index":
                raise IndexError(f"a gate acts on qudit {error[1]}, but the circuit has {n_qudits} qudits")
            raise ValueError(f"IR op {error[1]} (gate id {error[2]}) acts on qudit {error[3]} twice; "
                             "a two-qudit gate needs two different qudits")
    else:
        # MUL multiplies X by a and Z by a^-1 mod q. Only MUL ops use these; every other op holds 1.
        mul_a = np.ones(n_ops, dtype=np.int64)
        mul_inv = np.ones(n_ops, dtype=np.int64)
        for i in np.flatnonzero(gid == _MUL):
            mul_a[i] = int(scalar[i]) % d
            mul_inv[i] = pow(int(mul_a[i]), -1, d)

        # Measurement record index of each measuring op (sdim counts M and M_X only).
        is_meas = (gid == _M) | (gid == _M_X)
        rec_of_op = np.full(n_ops, -1, dtype=np.int64)
        n_recs = int(is_meas.sum())
        rec_of_op[is_meas] = np.arange(n_recs, dtype=np.int64)

        qb, frame_ops, two_ops = _frame_qudits(gid, qa, qb, n_qudits)

    # For each measurement record, the detectors / observables that use it and their coefficients,
    # detectors first and then observables, each in order. Within a record, targets are increasing.
    if coefficients is not None:
        # Read by _store_coefficients: (records, targets, coefficients) in place of the dicts.
        n_det, n_obs, det_labels, obs_labels, inc_rec, inc_tgt, inc_coef, error = coefficients
        if error is not None:
            raise ValueError(error)
        if prep is None or (inc_rec.shape[0] and (inc_rec.min() < 0 or inc_rec.max() >= n_recs)):
            coefficients, detector_info = None, detector_info()
    if coefficients is None:
        dets, obs, det_labels, obs_labels = _detector_coefficients(detector_info, d)
        n_det, n_obs = len(dets), len(obs)
        incidence = native.dem_incidence(dets + obs, n_recs, d) if prep is not None else None
    else:
        # dem_incidence's stable sort by record: within a record, by target.
        by_rec = np.lexsort((inc_tgt, inc_rec))
        rptr = np.zeros(n_recs + 1, dtype=np.int64)
        np.cumsum(np.bincount(inc_rec, minlength=n_recs), out=rptr[1:])
        incidence = rptr, inc_tgt[by_rec], inc_coef[by_rec]
    if incidence is not None:
        rptr, rtgt, rcoef = incidence
    else:
        inc_rec, inc_tgt, inc_coef = [], [], []
        for t, coeffs in enumerate(dets + obs):
            inc_rec += coeffs.keys()
            inc_tgt += [t] * len(coeffs)
            inc_coef += coeffs.values()
        inc_rec = np.array(inc_rec, dtype=np.int64)
        by_rec = np.argsort(inc_rec, kind="stable")
        rptr = np.zeros(n_recs + 1, dtype=np.int64)
        rptr[1:] = np.cumsum(np.bincount(inc_rec, minlength=n_recs))
        rtgt = np.ascontiguousarray(np.array(inc_tgt, dtype=np.int64)[by_rec])
        rcoef = np.ascontiguousarray(np.array(inc_coef, dtype=np.int64)[by_rec])

    # Noise gates in IR order. Raise on the first bad one, as compile_unit_responses always has.
    if type(noise) is tuple:
        # Read from the store already (see _split_noise): one row per gate, every gate plain.
        (ir_indices, gate_ids, q0s, q1s, channels, codes, probs, pis, tables, gate_rows), kept_before = noise
        probe_ops = [k - 1 for k in kept_before]
    else:
        ir_indices, gate_ids, q0s, q1s, channels, codes, probs, pis, tables, gate_rows = _noise_rows(
            [(instr, ir_index) for instr, ir_index, _ in noise], d, n_qudits)
        # The fault sits right after the gate: the kernel starts at the first op after probe_op.
        probe_ops = [noise[row][2] - 1 for row in gate_rows] if plain else ir_indices

    if backward and incidence is not None:
        code_arr = np.array(codes, dtype=np.int64)
        q0_arr = np.array(q0s, dtype=np.int64)
        q1_arr = np.array(q1s, dtype=np.int64)
        out = native.dem_responses(gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, code_arr, q0_arr,
                                   q1_arr, np.array(probe_ops, dtype=np.int64), _PROBE_COUNT, _PROBE_QUDIT_FLAT,
                                   _PROBE_KIND_FLAT, _CODE_TWO_QUDIT_INT, d, n_qudits)
        if out is not None:
            kind = out[0] if type(out[0]) is str else None
            if kind == "index":
                raise IndexError(f"a gate acts on qudit {out[1]}, but the circuit has {n_qudits} qudits")
            if kind == "twice":
                i = out[1]
                raise ValueError(f"N2@{ir_indices[i]} acts on qudit {q0s[i]} twice; "
                                 "a two-qudit gate needs two different qudits")
            if kind == "random":
                _raise_random_targets(out[1], n_det)
            probe_start, ptr, tgt, val = out
            return _Compiled(d, n_det, n_obs, det_labels, obs_labels, ir_indices, gate_ids, codes, channels,
                             q0s, q1s, probs, pis, tables, probe_start, ptr, tgt, val)

    # Unit-fault probes of the noise gates. A probe (qudit, 0) is an X fault and (qudit, 1) a Z fault.
    code_arr, q0_arr, q1_arr, probe_start, probe_loc, noise_qudit, noise_kind = _noise_probes(codes, q0s, q1s)
    n_noise_probes = int(probe_start[-1])
    noise_op = np.array(probe_ops, dtype=np.int64)[probe_loc]

    # Determinism probes.  The frame simulator randomizes the Z frame at the start and after every
    # M and RESET, and the X frame after every M_X, and the unit-fault responses above assume those
    # random parts cancel.  A unit fault of that kind at each of those points must therefore reach
    # no detector or observable.
    resets = np.flatnonzero((gid == _M) | (gid == _M_X) | (gid == _RESET))
    probe_op = np.concatenate((noise_op, np.full(n_qudits, -1, dtype=np.int64), resets)).astype(np.int64)
    probe_qudit = np.concatenate((noise_qudit, np.arange(n_qudits, dtype=np.int64), qa[resets])).astype(np.int64)
    reset_kind = np.where(gid[resets] == _M_X, 0, 1).astype(np.int64)
    probe_kind = np.concatenate((noise_kind, np.ones(n_qudits, dtype=np.int64), reset_kind)).astype(np.int64)
    if len(probe_qudit) and (probe_qudit.min() < 0 or probe_qudit.max() >= n_qudits):
        bad = int(probe_qudit.min() if probe_qudit.min() < 0 else probe_qudit.max())
        raise IndexError(f"a gate acts on qudit {bad}, but the circuit has {n_qudits} qudits")
    # add_gate cannot see that two indices, one of them negative, are the same qudit.
    twice = np.flatnonzero(_CODE_TWO_QUDIT[code_arr] & (q0_arr == q1_arr))
    if len(twice):
        i = int(twice[0])
        raise ValueError(f"N2@{ir_indices[i]} acts on qudit {q0s[i]} twice; "
                         "a two-qudit gate needs two different qudits")

    n_targets = n_det + n_obs
    if backward:
        visit = np.argsort(-probe_op, kind="stable")
        ptr, tgt, val = _split_responses(_backward_kernel(gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef,
                                                          visit, probe_op, probe_qudit, probe_kind, d, n_qudits),
                                         len(probe_op))
    else:
        qptr, qops, posa, posb = _qudit_op_lists(gid, qa, qb, frame_ops, two_ops, n_qudits)
        ptr, tgt, val = _run_probes(gid, qa, qb, mul_a, mul_inv, rec_of_op, qptr, qops, posa, posb, rptr, rtgt,
                                    rcoef, probe_op, probe_qudit, probe_kind, d, n_targets, n_qudits)
    random_targets = np.unique(tgt[ptr[n_noise_probes]:]).tolist()
    if random_targets:
        _raise_random_targets(random_targets, n_det)
    end = int(ptr[n_noise_probes])
    ptr = ptr[:n_noise_probes + 1]
    return _Compiled(d, n_det, n_obs, det_labels, obs_labels, ir_indices, gate_ids, codes, channels,
                     q0s, q1s, probs, pis, tables, probe_start, ptr, tgt[:end], val[:end])


# The last _compile of a circuit held as a store (see sdim.program._FrameCache): (the snapshot
# of the circuit, as a sdim.program._DemCache, the `backward` it ran with, the _Compiled).  One
# slot, so it holds at most one circuit's build.  False makes every call compile (the tests' oracle).
_SHARED_COMPILE = [None]
_SHARE_COMPILES = True
# (weak reference to the circuit, number of instructions) of the last call on a circuit held as a
# store (see sdim.program._seen_again): a first call
# keeps nothing, so it costs what it always did.
_LAST_COMPILE = [None]


def _random_states() -> tuple:
    import random
    state = np.random.get_state()
    return random.getstate(), state[0], state[1].tobytes(), state[2:]


def _shared_compile(circuit: Circuit, merge: bool | None = None) -> _Compiled | tuple:
    """
    _compile(circuit), the one of the call before when that was on the same circuit held as a store,
    with the same blocks and params (compared with copies of them, as for the frame samplers' cache).
    The second call on a circuit of the same size keeps its build; a first call keeps nothing.
    A _Compiled is only read by its callers.  One that holds a PauliTable, which a mechanism of the
    model shares, is not kept; nor is one whose build drew from `random` or NumPy's global generator.
    """
    program = _program_module
    backward = _BACKWARD
    store = program._open_store(circuit) if _SHARE_COMPILES else None
    if store is None:
        return _compile(circuit, backward)
    entry = _SHARED_COMPILE[0]
    if entry is not None and entry[1] == backward and entry[0].same_circuits([circuit]):
        return entry[2]
    # The store only grows by appending blocks. len(store) would materialize its arrays
    # even on the first call, where neither they nor the responses need to be retained.
    if not program._seen_again(_LAST_COMPILE, circuit, store.count()):
        if backward and merge is not None and store._cache is None and store.count() <= program._SMALL_ID_SCAN:
            compiled = _store_compiled(store, circuit, circuit.num_qudits, circuit.dimension, merge)
            if compiled is not None:
                return compiled
        return _compile(circuit, backward)
    before = _random_states()
    compiled = _compile(circuit, backward)
    if all(table is None for table in compiled.tables) and _random_states() == before:
        try:
            snapshot = program._FrameCache.snapshot([circuit])
        except Exception:
            return compiled             # params that cannot be copied
        _SHARED_COMPILE[0] = (program._DemCache(snapshot, None, None, 0, 0), backward, compiled)
    return compiled


def _raise_random_targets(random_targets: list, n_det: int) -> None:
    """Raises the error of `_compile` for the targets (sorted, distinct) that a determinism probe reaches."""
    names = [(f"D{t}" if t < n_det else f"L{t - n_det}") for t in random_targets]
    raise ValueError("These detectors / observables are not deterministic without noise, so they "
                     f"have no detector error model: {', '.join(names[:20])}"
                     + (" ..." if len(names) > 20 else ""))


def compile_unit_responses(circuit: Circuit) -> CompiledResponses:
    """
    Computes the detector response of every unit fault in a circuit.

    For each N1/N2 gate, an X or Z fault is placed right after the gate on
    each qudit it acts on. Its response is the change it causes in each
    detector and logical observable when it follows the update rules of
    `sdim.program.simulate_frame` through the rest of the circuit. The
    responses come from one backward sweep over the circuit (see the module
    docstring), and each one lists its targets in increasing order.

    Args:
        circuit (Circuit): The noisy circuit.

    Returns:
        CompiledResponses: Detector counts and labels, plus one `NoiseLocation`
            per noise gate.

    Raises:
        ValueError: If the circuit holds T or T_INV (not Clifford gates; see
            sdim.magic), an N1 gate has an unknown noise channel, a
            `pauli_probs` table or a `prob_dist` is not valid, a noise
            probability is above the fully mixing
            value, a two-qudit gate acts on one qudit twice, a detector or
            observable expression has a non-zero constant term, is found not
            to be linear in its records or is plain arithmetic too large to
            check at prime q (see `DetectorErrorModel.from_circuit`), or a
            detector or observable is not deterministic without noise.
        IndexError: If a gate acts on a qudit outside the circuit.
    """
    with _gc_paused():
        compiled = _compile(circuit)
        return CompiledResponses(compiled.num_detectors, compiled.num_observables, compiled.detector_labels,
                                 compiled.observable_labels, compiled.locations())


def _split_responses(out, n_probes: int) -> tuple:
    """
    The (ptr, tgt, val) views of the one array a response kernel returns.

    out holds ptr (n_probes + 1 entries, ptr[-1] being the number of entries
    nnz), then the nnz targets, then the nnz values.
    """
    nnz = int(out[n_probes])
    return out[:n_probes + 1], out[n_probes + 1:n_probes + 1 + nnz], out[n_probes + 1 + nnz:n_probes + 1 + 2 * nnz]


def _run_probes(gid, qa, qb, mul_a, mul_inv, rec_of_op, qptr, qops, posa, posb, rptr, rtgt, rcoef,
                probe_op, probe_qudit, probe_kind, d, n_targets, n_qudits, block=None, cap=16):
    """
    Runs `_probe_kernel` over all probes, in blocks of `block` probes.

    With at least `_PROBE_PARALLEL_MIN` probes, the blocks run on several
    threads (see `_run_tasks`), each thread taking the next block as it
    finishes one, since blocks differ a lot in cost (early faults travel
    further). By default a block is about 1/8 of a thread's share, between 64
    and 1024 probes. Each block starts with room for `cap` entries per probe
    (at most 2**20 in all) and grows its buffers as needed. The blocks only
    change how the work is split, not the result.

    Returns:
        tuple: (ptr, tgt, val), the response of probe k being the entries
            ptr[k]:ptr[k + 1] of tgt (targets, in increasing order) and val
            (non-zero coefficients mod q).
    """
    n = len(probe_op)
    n_threads = _thread_count() if n >= _PROBE_PARALLEL_MIN else 1
    if block is None:
        block = max(n, 1) if n_threads == 1 else min(1024, max(64, -(-n // (8 * n_threads))))
    n_blocks = -(-n // block)
    max_slots = max(n_qudits, 1)
    results = [None] * n_blocks

    def task(b):
        lo, hi = b * block, min((b + 1) * block, n)
        out = _probe_kernel(gid, qa, qb, mul_a, mul_inv, rec_of_op, qptr, qops, posa, posb, rptr, rtgt,
                            rcoef, probe_op[lo:hi], probe_qudit[lo:hi], probe_kind[lo:hi], d, n_targets,
                            max_slots, max(min((hi - lo) * cap, 1 << 20), 1))
        results[b] = (int(out[0]),) + (_split_responses(out[1:], hi - lo) if out[0] == 0 else (None, None, None))

    _run_tasks(task, n_blocks, n_threads)
    counts = [np.zeros(1, dtype=np.int64)]
    tgts, vals = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
    for status, bptr, btgt, bval in results:
        if status != 0:
            raise RuntimeError(f"unit-fault propagation failed with status {status}")
        counts.append(np.diff(bptr))
        tgts.append(btgt)
        vals.append(bval)
    return np.cumsum(np.concatenate(counts)), np.concatenate(tgts), np.concatenate(vals)


@_kernel(nogil=True)
def _probe_kernel(gid, qa, qb, mul_a, mul_inv, rec_of_op, qptr, qops, posa, posb, rptr, rtgt, rcoef,
                  probe_op, probe_qudit, probe_kind, d, n_targets, max_slots, cap):
    """
    Pushes unit faults through the circuit, one probe at a time.

    This is the forward reference for `_backward_kernel`, used when `_BACKWARD`
    is False: it costs time proportional to how far each fault travels, which
    for a memory circuit grows with the number of rounds after the fault.

    The frame update rules are the ones in `sdim.program.simulate_frame`, with
    one difference. Measurement and reset set the Z frame to 0 instead of
    re-randomizing it. The random part cancels in every deterministic
    detector, so what is left is the fault's deterministic response.

    Only qudits the fault has reached are tracked. Each one gets a slot with
    the qudit index (sq), its X and Z frame (sx, sz) and its position in that
    qudit's op list (scur). Each step advances the slot whose next op comes
    first in the circuit. A slot is freed once its frame is back to zero, and
    the probe ends when no slots are left or no ops remain.

    `mul_a` and `mul_inv` hold, per op, the MUL scalar a mod q and its inverse
    (1 for every other op).

    The output starts with room for `cap` entries and doubles whenever a
    probe's response would not fit.

    Returns:
        np.ndarray: [status], with status 2, if a fault reached more than
            `max_slots` qudits (impossible when `max_slots` is the number of
            qudits). Otherwise [0] followed by (out_ptr, out_tgt, out_val), as
            `_split_responses` reads it. Probe p's response is the entries
            out_ptr[p]:out_ptr[p + 1] of out_tgt / out_val, sorted by target.
            The kernel returns one array and not a tuple because numba does
            not check for errors while it boxes a tuple of arrays, and a signal
            handler that raises then (Ctrl-C) crashes the process instead of
            raising.
    """
    smax = max_slots
    n_probes = probe_op.shape[0]
    sq = np.empty(smax, dtype=np.int64)
    sx = np.empty(smax, dtype=np.int64)
    sz = np.empty(smax, dtype=np.int64)
    scur = np.empty(smax, dtype=np.int64)
    acc = np.zeros(n_targets, dtype=np.int64)
    touched = np.empty(n_targets, dtype=np.int64)
    is_touched = np.zeros(n_targets, dtype=np.int64)
    out_ptr = np.zeros(n_probes + 1, dtype=np.int64)
    out_tgt = np.empty(max(cap, 1), dtype=np.int64)
    out_val = np.empty(max(cap, 1), dtype=np.int64)
    w = 0
    big = 1 << 62
    for p in range(n_probes):
        u = probe_qudit[p]
        nslot = 1
        sq[0] = u
        sx[0] = 1 if probe_kind[p] == 0 else 0
        sz[0] = 1 if probe_kind[p] == 1 else 0
        lo = qptr[u]
        hi = qptr[u + 1]
        # first op strictly after the noise op
        while lo < hi:
            mid = (lo + hi) // 2
            if qops[mid] <= probe_op[p]:
                lo = mid + 1
            else:
                hi = mid
        scur[0] = lo
        nt = 0
        while nslot > 0:
            best = -1
            bestop = big
            for s in range(nslot):
                if scur[s] < qptr[sq[s] + 1]:
                    o = qops[scur[s]]
                    if o < bestop:
                        bestop = o
                        best = s
            if best < 0:
                break
            op = bestop
            g = gid[op]
            if qb[op] < 0:
                x = sx[best]
                z = sz[best]
                if g == 5:  # H
                    nx = (d - z) % d
                    nz = x
                elif g == 6:  # H_INV
                    nx = z
                    nz = (d - x) % d
                elif g == 7:  # P
                    nx = x
                    nz = (z + x) % d
                elif g == 8:  # P_INV
                    nx = x
                    nz = (z + d - x) % d
                elif g == 22:  # MUL
                    nx = (x * mul_a[op]) % d
                    nz = (z * mul_inv[op]) % d
                elif g == 14 or g == 15:  # M, M_X
                    # M records x and leaves a random z.  M_X records z, keeps it, and leaves a
                    # random x (the qudit ends in an X eigenstate).  Random parts cancel in every
                    # deterministic detector, so they are dropped here.
                    if g == 15:
                        nx = z
                        nz = z
                    else:
                        nx = x
                        nz = 0
                    if nx != 0:
                        r = rec_of_op[op]
                        for k in range(rptr[r], rptr[r + 1]):
                            t = rtgt[k]
                            acc[t] = (acc[t] + rcoef[k] * nx) % d
                            if is_touched[t] == 0:
                                is_touched[t] = 1
                                touched[nt] = t
                                nt += 1
                    if g == 15:
                        nx = 0
                elif g == 16:  # RESET
                    nx = 0
                    nz = 0
                else:
                    nx = x
                    nz = z
                sx[best] = nx
                sz[best] = nz
                scur[best] += 1
            else:
                # Two-qudit gate. Open a slot for whichever qudit the fault hasn't reached yet.
                a = qa[op]
                b = qb[op]
                sa = -1
                sb = -1
                for s in range(nslot):
                    if sq[s] == a:
                        sa = s
                    elif sq[s] == b:
                        sb = s
                if sa < 0:
                    if nslot >= smax:
                        failed = np.empty(1, dtype=np.int64)
                        failed[0] = 2
                        return failed
                    sa = nslot
                    sq[sa] = a
                    sx[sa] = 0
                    sz[sa] = 0
                    scur[sa] = posa[op]
                    nslot += 1
                if sb < 0:
                    if nslot >= smax:
                        failed = np.empty(1, dtype=np.int64)
                        failed[0] = 2
                        return failed
                    sb = nslot
                    sq[sb] = b
                    sx[sb] = 0
                    sz[sb] = 0
                    scur[sb] = posb[op]
                    nslot += 1
                xa = sx[sa]
                za = sz[sa]
                xb = sx[sb]
                zb = sz[sb]
                if g == 9:  # CNOT
                    xb = (xb + xa) % d
                    za = (za + d - zb) % d
                elif g == 10:  # CNOT_INV
                    xb = (xb + d - xa) % d
                    za = (za + zb) % d
                elif g == 11:  # CZ
                    nzb = (zb + xa) % d
                    za = (za + xb) % d
                    zb = nzb
                elif g == 12:  # CZ_INV
                    nzb = (zb + d - xa) % d
                    za = (za + d - xb) % d
                    zb = nzb
                elif g == 13:  # SWAP
                    xa, xb = xb, xa
                    za, zb = zb, za
                sx[sa] = xa
                sz[sa] = za
                sx[sb] = xb
                sz[sb] = zb
                scur[sa] += 1
                scur[sb] += 1
            # Free the slots whose frame went back to zero.
            s = 0
            while s < nslot:
                if sx[s] == 0 and sz[s] == 0:
                    nslot -= 1
                    sq[s] = sq[nslot]
                    sx[s] = sx[nslot]
                    sz[s] = sz[nslot]
                    scur[s] = scur[nslot]
                else:
                    s += 1
        # Write out this probe's non-zero totals, sorted by target, and clear the accumulator. They are at most nt.
        touched[:nt].sort()
        out_ptr[p] = w
        if w + nt > out_tgt.shape[0]:
            size = 2 * out_tgt.shape[0]
            while size < w + nt:
                size *= 2
            grown_tgt = np.empty(size, dtype=np.int64)
            grown_val = np.empty(size, dtype=np.int64)
            for i in range(w):
                grown_tgt[i] = out_tgt[i]
                grown_val[i] = out_val[i]
            out_tgt = grown_tgt
            out_val = grown_val
        for i in range(nt):
            t = touched[i]
            if acc[t] != 0:
                out_tgt[w] = t
                out_val[w] = acc[t]
                w += 1
            acc[t] = 0
            is_touched[t] = 0
    out_ptr[n_probes] = w
    # One array holds status, ptr, tgt and val; see `_split_responses`.
    out = np.empty(n_probes + 2 + 2 * w, dtype=np.int64)
    out[0] = 0
    out[1:n_probes + 2] = out_ptr
    out[n_probes + 2:n_probes + 2 + w] = out_tgt[:w]
    out[n_probes + 2 + w:] = out_val[:w]
    return out


@_kernel(nogil=True)
def _backward_kernel(gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, visit, probe_op, probe_qudit,
                     probe_kind, d, n_qudits):
    """
    The response of every unit-fault probe, from one backward sweep over the circuit.

    Map 2u (2u + 1) is the response of a unit X (Z) fault on qudit u placed at
    the current point of the sweep: a sparse vector of targets, sorted, with
    non-zero values mod q. At the end of the circuit every map is zero. Going
    back over op i turns the maps after it into the maps before it, by the
    transpose of the op's frame rule in `_probe_kernel`: a fault before the op
    becomes some combination of unit faults after it, plus the record it
    changes if the op measures. Writing X, Z for a qudit's maps, the maps
    before the op are, in terms of the maps after it:

        H        X <- Z,       Z <- -X
        H_INV    X <- -Z,      Z <- X
        P        X <- X + Z
        P_INV    X <- X - Z
        MUL a    X <- a X,     Z <- a^-1 Z
        M        X <- X + R,   Z <- 0          (R: the targets reading the record)
        M_X      Z <- Z + R,   X <- 0
        RESET    X <- 0,       Z <- 0
        CNOT a b     Xa <- Xa + Xb,   Zb <- Zb - Za
        CNOT_INV a b Xa <- Xa - Xb,   Zb <- Zb + Za
        CZ a b       Xa <- Xa + Zb,   Xb <- Xb + Za
        CZ_INV a b   Xa <- Xa - Zb,   Xb <- Xb - Za
        SWAP a b     swap the maps of a and b

    A probe (op p, qudit, kind) reads its map after op p, that is just before
    going back over op p (p = -1: at the start of the circuit). The maps live
    in one pool: a map is rewritten at the end of the pool, and the pool is
    compacted when it fills up. `visit` lists the probes by decreasing op.

    The targets (the detectors and observables) are whatever the record rows
    rptr / rtgt / rcoef say. The sweep starts at the last op whose record some
    target reads (every map is zero after it) and stops once every probe has
    read its map.

    Returns:
        np.ndarray: ptr, tgt and val in one array, as `_split_responses`
            reads it, probe k's response being the entries ptr[k]:ptr[k + 1]
            of tgt (targets, in increasing order) and val (non-zero
            coefficients mod q). The kernel returns one array and not a tuple
            because numba does not check for errors while it boxes a tuple of
            arrays, and a signal handler that raises then (Ctrl-C) crashes
            the process instead of raising.
    """
    n_ops = gid.shape[0]
    n_probes = visit.shape[0]
    n_maps = 2 * n_qudits
    mstart = np.zeros(n_maps, dtype=np.int64)
    mlen = np.zeros(n_maps, dtype=np.int64)
    pool_t = np.empty(max(1024, 2 * n_maps), dtype=np.int64)
    pool_v = np.empty(pool_t.shape[0], dtype=np.int64)
    used = 0
    res_start = np.zeros(n_probes, dtype=np.int64)
    res_len = np.zeros(n_probes, dtype=np.int64)
    out_t = np.empty(1024, dtype=np.int64)
    out_v = np.empty(1024, dtype=np.int64)
    w = 0
    # Up to two merges per op: (destination map, source map or -1 - record, multiplier).
    act = np.empty((2, 3), dtype=np.int64)
    v = 0
    op = n_ops - 1
    while op >= 0 and (rec_of_op[op] < 0 or rptr[rec_of_op[op] + 1] == rptr[rec_of_op[op]]):
        op -= 1
    while True:
        while v < n_probes and probe_op[visit[v]] >= op:
            pr = visit[v]
            m = 2 * probe_qudit[pr] + probe_kind[pr]
            n = mlen[m]
            if w + n > out_t.shape[0]:
                size = 2 * out_t.shape[0]
                while size < w + n:
                    size *= 2
                grown_t = np.empty(size, dtype=np.int64)
                grown_v = np.empty(size, dtype=np.int64)
                for i in range(w):
                    grown_t[i] = out_t[i]
                    grown_v[i] = out_v[i]
                out_t = grown_t
                out_v = grown_v
            s = mstart[m]
            for i in range(n):
                out_t[w + i] = pool_t[s + i]
                out_v[w + i] = pool_v[s + i]
            res_start[pr] = w
            res_len[pr] = n
            w += n
            v += 1
        if op < 0 or v == n_probes:
            break
        g = gid[op]
        n_act = 0
        if qb[op] >= 0 and g >= 9 and g <= 13:
            xa = 2 * qa[op]
            xb = 2 * qb[op]
            if g == 13:  # SWAP
                for c in range(2):
                    t0 = mstart[xa + c]
                    mstart[xa + c] = mstart[xb + c]
                    mstart[xb + c] = t0
                    t0 = mlen[xa + c]
                    mlen[xa + c] = mlen[xb + c]
                    mlen[xb + c] = t0
            else:
                n_act = 2
                if g == 9 or g == 10:  # CNOT, CNOT_INV
                    act[0, 0] = xa
                    act[0, 1] = xb
                    act[1, 0] = xb + 1
                    act[1, 1] = xa + 1
                    act[0, 2] = 1 if g == 9 else d - 1
                    act[1, 2] = d - 1 if g == 9 else 1
                else:  # CZ, CZ_INV
                    act[0, 0] = xa
                    act[0, 1] = xb + 1
                    act[1, 0] = xb
                    act[1, 1] = xa + 1
                    act[0, 2] = 1 if g == 11 else d - 1
                    act[1, 2] = act[0, 2]
        elif g >= 5 and g <= 8 or g == 22 or g >= 14 and g <= 16:
            x = 2 * qa[op]
            z = x + 1
            neg = -1
            if g == 5 or g == 6:  # H, H_INV
                t0 = mstart[x]
                mstart[x] = mstart[z]
                mstart[z] = t0
                t0 = mlen[x]
                mlen[x] = mlen[z]
                mlen[z] = t0
                neg = z if g == 5 else x
            elif g == 7 or g == 8:  # P, P_INV
                n_act = 1
                act[0, 0] = x
                act[0, 1] = z
                act[0, 2] = 1 if g == 7 else d - 1
            elif g == 22:  # MUL
                for c in range(2):
                    f = mul_a[op] if c == 0 else mul_inv[op]
                    if f != 1:
                        for i in range(mstart[x + c], mstart[x + c] + mlen[x + c]):
                            pool_v[i] = (pool_v[i] * f) % d
            elif g == 16:  # RESET
                mlen[x] = 0
                mlen[z] = 0
            else:  # M records X, M_X records Z
                kept = x if g == 14 else z
                mlen[z if g == 14 else x] = 0
                n_act = 1
                act[0, 0] = kept
                act[0, 1] = -1 - rec_of_op[op]
                act[0, 2] = 1
            if neg >= 0 and d > 2:
                for i in range(mstart[neg], mstart[neg] + mlen[neg]):
                    pool_v[i] = d - pool_v[i]
        for a in range(n_act):
            dst = act[a, 0]
            src = act[a, 1]
            c = act[a, 2]
            if src >= 0:
                ns = mlen[src]
            else:
                ns = rptr[-src] - rptr[-1 - src]
            if ns == 0:
                continue
            need = mlen[dst] + ns
            if used + need > pool_t.shape[0]:
                # Compact the live maps into a pool with room for at least as much again.
                live = 0
                for m in range(n_maps):
                    live += mlen[m]
                size = max(2 * (live + need), 2 * n_maps, 1024)
                new_t = np.empty(size, dtype=np.int64)
                new_v = np.empty(size, dtype=np.int64)
                pos = 0
                for m in range(n_maps):
                    s = mstart[m]
                    for i in range(mlen[m]):
                        new_t[pos + i] = pool_t[s + i]
                        new_v[pos + i] = pool_v[s + i]
                    mstart[m] = pos
                    pos += mlen[m]
                pool_t = new_t
                pool_v = new_v
                used = pos
            if src >= 0:
                src_t = pool_t
                src_v = pool_v
                j = mstart[src]
            else:
                src_t = rtgt
                src_v = rcoef
                j = rptr[-1 - src]
            j_end = j + ns
            i = mstart[dst]
            i_end = i + mlen[dst]
            k = used
            # dst + c * src, both sorted; c is a unit, so only equal targets can cancel.
            while i < i_end or j < j_end:
                if j == j_end or (i < i_end and pool_t[i] < src_t[j]):
                    tt = pool_t[i]
                    y = pool_v[i]
                    i += 1
                elif i == i_end or src_t[j] < pool_t[i]:
                    tt = src_t[j]
                    y = (c * src_v[j]) % d
                    j += 1
                else:
                    tt = pool_t[i]
                    y = (pool_v[i] + c * src_v[j]) % d
                    i += 1
                    j += 1
                if y != 0:
                    pool_t[k] = tt
                    pool_v[k] = y
                    k += 1
            mstart[dst] = used
            mlen[dst] = k - used
            used = k
        op -= 1
    nnz = 0
    for pr in range(n_probes):
        nnz += res_len[pr]
    # One array holds ptr, tgt and val; see `_split_responses`.
    out = np.empty(n_probes + 1 + 2 * nnz, dtype=np.int64)
    out[0] = 0
    for pr in range(n_probes):
        out[pr + 1] = out[pr] + res_len[pr]
    t0 = n_probes + 1
    v0 = t0 + nnz
    for pr in range(n_probes):
        s = res_start[pr]
        at = out[pr]
        for i in range(res_len[pr]):
            out[t0 + at + i] = out_t[s + i]
            out[v0 + at + i] = out_v[s + i]
    return out


@_kernel
def _sort_pairs(keys, vals, lo, hi):
    """Sorts keys[lo:hi] in place, moving vals[lo:hi] along with them (insertion sort, or heapsort)."""
    n = hi - lo
    if n <= 32:
        for k in range(lo + 1, hi):
            t = keys[k]
            v = vals[k]
            j = k
            while j > lo and keys[j - 1] > t:
                keys[j] = keys[j - 1]
                vals[j] = vals[j - 1]
                j -= 1
            keys[j] = t
            vals[j] = v
        return
    # Heapsort on the slice, in one loop so that it is one function to compile. The first n // 2
    # steps build the heap (sifting down roots n // 2 - 1 .. 0); each later step moves the largest
    # key to the end of the heap, which shrinks by one, and sifts down the new root.
    half = n // 2
    size = n
    for step in range(half + n - 1):
        if step < half:
            root = half - 1 - step
        else:
            size = n - 1 - (step - half)
            t = keys[lo]
            keys[lo] = keys[lo + size]
            keys[lo + size] = t
            v = vals[lo]
            vals[lo] = vals[lo + size]
            vals[lo + size] = v
            root = 0
        while True:
            child = 2 * root + 1
            if child >= size:
                break
            if child + 1 < size and keys[lo + child + 1] > keys[lo + child]:
                child += 1
            if keys[lo + root] >= keys[lo + child]:
                break
            t = keys[lo + root]
            keys[lo + root] = keys[lo + child]
            keys[lo + child] = t
            v = vals[lo + root]
            vals[lo + root] = vals[lo + child]
            vals[lo + child] = v
            root = child


@_kernel
def _mod_inverse(a, m):
    """The inverse of a mod m in 0 .. m - 1, or -1 if gcd(a, m) != 1."""
    t, new_t, r, new_r = 0, 1, m, a % m
    while new_r != 0:
        q = r // new_r
        t, new_t = new_t, t - q * new_t
        r, new_r = new_r, r - q * new_r
    if r != 1:
        return -1
    return t % m


@_kernel
def _expand_lines(gen_ptr, ent_ptr, ent_tgt, ent_val, d, line_mech, lptr, ltgt, lval):
    """
    The line mechanisms of `DetectorErrorModel.to_lines`, in canonical form.

    For each mechanism (generators gen_ptr[i]:gen_ptr[i + 1], entries ent_ptr[g]:ent_ptr[g + 1]
    with coefficients already reduced mod q), every point of `_projective_points(d, k)` in the
    same order gives sum_j point_j * generator_j. Non-zero results are sorted by target and
    scaled so the first coefficient is 1, as `merge_lines` does.

    The caller allocates the output (`_line_capacity` gives sizes that always suffice), so the
    kernel returns only integers: numba does not check for errors while it boxes a tuple of
    arrays, and a signal handler that raises then (Ctrl-C) crashes the process instead of
    raising. Line l came from mechanism line_mech[l] and has entries lptr[l]:lptr[l + 1] of
    ltgt / lval. lptr[0] must be 0.

    Returns:
        tuple: (n_lines, n_entries, bad). bad is -1, or the index of a line whose leading
            coefficient is not invertible mod q; that line is the last one, left unscaled.
    """
    n_mech = gen_ptr.shape[0] - 1
    # Scratch for the largest mechanism, allocated once: k * entries at most for its matrix.
    max_k = 0
    max_e = 0
    max_ke = 0
    for i in range(n_mech):
        k = gen_ptr[i + 1] - gen_ptr[i]
        n_e = ent_ptr[gen_ptr[i + 1]] - ent_ptr[gen_ptr[i]]
        max_k = max(max_k, k)
        max_e = max(max_e, n_e)
        max_ke = max(max_ke, k * n_e)
    cols = np.empty(max_e, dtype=np.int64)
    spare = np.zeros(max_e, dtype=np.int64)
    flat = np.empty(max_ke, dtype=np.int64)
    coeff = np.zeros(max_k, dtype=np.int64)
    vals = np.empty(max_e, dtype=np.int64)
    n_lines = 0
    w = 0
    for i in range(n_mech):
        g0 = gen_ptr[i]
        k = gen_ptr[i + 1] - g0
        if k == 0:
            continue
        # The distinct targets of the mechanism, sorted.
        e0 = ent_ptr[g0]
        e1 = ent_ptr[g0 + k]
        for e in range(e1 - e0):
            cols[e] = ent_tgt[e0 + e]
        _sort_pairs(cols, spare, 0, e1 - e0)
        m = 0
        for e in range(e1 - e0):
            if m == 0 or cols[e] != cols[m - 1]:
                cols[m] = cols[e]
                m += 1
        mat = flat[:k * m].reshape((k, m))
        mat[:, :] = 0
        for j in range(k):
            for e in range(ent_ptr[g0 + j], ent_ptr[g0 + j + 1]):
                lo_u = 0
                hi_u = m
                while lo_u < hi_u:
                    mid = (lo_u + hi_u) // 2
                    if cols[mid] < ent_tgt[e]:
                        lo_u = mid + 1
                    else:
                        hi_u = mid
                mat[j, lo_u] = (mat[j, lo_u] + ent_val[e]) % d
        for lead in range(k):
            n_tail = 1
            for _ in range(k - lead - 1):
                n_tail *= d
            for tail in range(n_tail):
                # The point (0, ..., 0, 1, tail digits), last digit fastest as in itertools.product.
                for j in range(k):
                    coeff[j] = 0
                coeff[lead] = 1
                x = tail
                for pos in range(k - 1, lead, -1):
                    coeff[pos] = x % d
                    x //= d
                count = 0
                first = -1
                for u in range(m):
                    acc = 0
                    for j in range(lead, k):
                        if coeff[j] != 0:
                            acc = (acc + coeff[j] * mat[j, u]) % d
                    vals[u] = acc
                    if acc != 0:
                        count += 1
                        if first < 0:
                            first = u
                if count == 0:
                    continue
                inv = _mod_inverse(vals[first], d)
                for u in range(m):
                    if vals[u] != 0:
                        ltgt[w] = cols[u]
                        lval[w] = vals[u] if inv < 0 else (vals[u] * inv) % d
                        w += 1
                line_mech[n_lines] = i
                n_lines += 1
                lptr[n_lines] = w
                if inv < 0:
                    return n_lines, w, n_lines - 1
    return n_lines, w, -1


# Position of the single set bit of x, by the de Bruijn product (x * 0x07EDD5E59A4E28C2) >> 58.
_LOW_BIT = np.zeros(64, dtype=np.int64)
for _i in range(64):
    _LOW_BIT[((0x07EDD5E59A4E28C2 << _i) % (1 << 64)) >> 58] = _i
del _i


@njit(inline="always")
def _rotl(x, k):
    return (x << np.uint64(k)) | (x >> np.uint64(64 - k))


@njit(inline="always")
def _next_u64(s0, s1, s2, s3):
    """One step of xoshiro256**. Returns the output and the new state."""
    result = _rotl(s1 * np.uint64(5), 7) * np.uint64(9)
    t = s1 << np.uint64(17)
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = _rotl(s3, 45)
    return result, s0, s1, s2, s3


@njit(inline="always")
def _open_unit(r):
    """Maps 64 random bits to a float in (0, 1): the top 53 bits plus one half, times 2**-53."""
    return (np.float64(r >> np.uint64(11)) + 0.5) * (1.0 / 9007199254740992.0)


# The low bits of a draw that `_open_unit` drops: after a skip they are free random bits (see `_walk_kernel`).
_SKIP_FREE_BITS = 11


# The multipliers and shifts of splitmix64's output function (Stafford's Mix13), a bijection of 64-bit words in
# which flipping any input bit flips each output bit with probability close to 1/2.
_MIX_MULT_1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX_MULT_2 = np.uint64(0x94D049BB133111EB)
_MIX_SHIFTS = (np.uint64(30), np.uint64(27), np.uint64(31))


def _stream_key(seed) -> tuple:
    """
    The SplitMix64 seed and gamma of a sampler stream, as Python ints below 2**64.

    They come from the first 128 bits of the pool, the hashed entropy, of
    the SeedSequence `seed` (made from `seed` unless it is one already): its
    32-bit words 0 and 1 give the seed, low word first, and words 2 and 3
    the gamma, made odd. As in Java's SplittableRandom, a gamma with fewer
    than 24 changes between neighbouring bits, which mixes poorly, gets
    every other bit flipped.
    """
    seq = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    # A SeedSequence with a larger pool_size mixes all its entropy into every pool word.
    p0, p1, p2, p3 = seq.pool.tolist()[:4]
    start, gamma = p0 | p1 << 32, p2 | p3 << 32 | 1
    if (gamma ^ (gamma >> 1)).bit_count() < 24:
        gamma ^= 0xAAAAAAAAAAAAAAAA
    return start, gamma


def _block_states(key, first: int, count: int) -> np.ndarray:
    """
    The xoshiro256** states of sampler blocks first .. first + count - 1, as a (count, 4) uint64 array.

    Word j of block c is output 4c + j of SplitMix64 with the seed and gamma
    `key` (see `_stream_key`): splitmix64's output function of
    seed + (4c + j + 1) * gamma mod 2**64.
    """
    start, gamma = key
    native = _backend._native()
    if native is not None and count >= 0 and 0 <= gamma < 1 << 64:
        return native.block_states((start + (4 * first + 1) * gamma) % (1 << 64), gamma, count)
    shift_1, shift_2, shift_3 = _MIX_SHIFTS
    words = np.arange(4 * count, dtype=np.uint64)
    words *= np.uint64(gamma)
    words += np.uint64((start + (4 * first + 1) * gamma) % (1 << 64))
    words ^= words >> shift_1
    words *= _MIX_MULT_1
    words ^= words >> shift_2
    words *= _MIX_MULT_2
    words ^= words >> shift_3
    return words.reshape(count, 4)


# The states a stream keeps before its first call: none (shared, since nothing is written to an empty array).
_NO_STATES = np.zeros((0, 4), dtype=np.uint64)


class _BlockStream:
    """
    The xoshiro256** states of the blocks of one sampler stream, from its seed.

    Block c starts from outputs 4c .. 4c + 3 of SplitMix64 (Steele, Lea and
    Flood, "Fast splittable pseudorandom number generators", 2014), the
    generator that xoshiro256**'s authors suggest for seeding it, with a
    seed and gamma that come from the stream's seed (see `_stream_key` and
    `_block_states`). A block's state thus depends on the seed and c alone,
    and is computed directly for any c. What holds exactly:

    - The gamma is odd, so seed + n * gamma mod 2**64 differs for every
      n < 2**64, and the output function is a bijection. So the 2**64 words
      of blocks 0 .. 2**62 - 1 (2**70 shots) all differ: no two of these
      blocks start from the same state, and none starts from the all-zero
      state, where xoshiro256** must not start. Block 2**62 is block 0 again.
    - Two streams whose gammas differ share no block state, wherever the
      blocks are: equal states need seed + n * gamma = seed' + n' * gamma'
      for two consecutive n and n', so gamma = gamma'. The gammas of two
      seeds that SeedSequence tells apart agree with probability about
      2**-63, and only then can one stream be a shifted copy of the other.

    Beyond that, blocks are as independent as the corresponding outputs
    of SplitMix64, which passes BigCrush. For instance the first draws of
    blocks 2**k apart, which depend on word 1 alone, show no correlation
    for any k up to 40 (tested on many seeds).

    With `ahead`, `states` computes at least that many states at once and
    keeps them for the next calls, since computing them one at a time costs
    about as much as drawing the blocks of a small model.
    """

    def __init__(self, seed, ahead: int = 0):
        self._key = _stream_key(seed)
        self._ahead = ahead
        # The states computed last and the block of the first one, in one field so they always match.
        self._kept = (0, _NO_STATES)

    @classmethod
    def _keyed(cls, key: tuple, ahead: int = 0) -> "_BlockStream":
        """The stream of a seed whose `_stream_key` is `key`."""
        self = object.__new__(cls)
        self._key = key
        self._ahead = ahead
        self._kept = (0, _NO_STATES)
        return self

    def states(self, first: int, count: int) -> np.ndarray:
        """The states of blocks first .. first + count - 1, as a (count, 4) uint64 array."""
        kept_first, kept = self._kept
        k = first - kept_first
        if 0 <= k and k + count <= len(kept):
            return kept[k:k + count]
        kept = _block_states(self._key, first, max(count, self._ahead))
        self._kept = (first, kept)
        return kept[:count]


@_kernel
def _vose_alias(q, accept, alias):
    """
    Walker's alias table of the distribution q, built by Vose's method in linear time.

    Fills accept (float64, all ones on entry) and alias (int64, alias[i] = i on
    entry), both of the length of q. To draw, pick i uniformly, then keep i with
    probability accept[i] and take alias[i] otherwise. An entry that is always
    kept has alias[i] = i, and every other entry has accept[i] < 1. The caller
    allocates both, so the kernel returns no arrays: numba does not check for
    errors while it boxes a tuple of arrays, and a signal handler that raises
    then (Ctrl-C) crashes the process instead of raising.
    """
    n = q.shape[0]
    scaled = q * n
    small = np.empty(n, dtype=np.int64)
    large = np.empty(n, dtype=np.int64)
    n_small = 0
    n_large = 0
    for i in range(n):
        if scaled[i] < 1.0:
            small[n_small] = i
            n_small += 1
        else:
            large[n_large] = i
            n_large += 1
    while n_small > 0 and n_large > 0:
        n_small -= 1
        s = small[n_small]
        g = large[n_large - 1]
        accept[s] = scaled[s]
        alias[s] = g
        scaled[g] = (scaled[g] + scaled[s]) - 1.0
        if scaled[g] < 1.0:
            n_large -= 1
            small[n_small] = g
            n_small += 1
    # What is left has scaled weight 1 up to rounding, and keeps its own row.


# The last _sample_plan of a small model without tables: (its arguments as bytes, its result).  The
# arrays it returns are only read once made, so samplers of equal models share them.
_SHARED_PLAN = [None]
_SHARED_PLAN_MAX_BYTES = 1 << 16


def _shared_sample_plan(mech_prob, n_gens, sizes, ent_tgt, ent_val, d, montgomery, pack_dtype, mech_table=None):
    """_sample_plan, or the result of the call before when its arguments were equal byte for byte."""
    arrays = (mech_prob, n_gens, sizes, ent_tgt, ent_val)
    if (mech_table is not None or not all(type(a) is np.ndarray for a in arrays)
            or sum(a.nbytes for a in arrays) > _SHARED_PLAN_MAX_BYTES):
        return _sample_plan(mech_prob, n_gens, sizes, ent_tgt, ent_val, d, montgomery, pack_dtype, mech_table)
    key = (d, montgomery, np.dtype(pack_dtype)) + tuple((a.dtype, a.shape, a.tobytes()) for a in arrays)
    entry = _SHARED_PLAN[0]
    if entry is not None and entry[0] == key:
        return entry[1]
    plan = _sample_plan(mech_prob, n_gens, sizes, ent_tgt, ent_val, d, montgomery, pack_dtype, mech_table)
    _SHARED_PLAN[0] = (key, plan)
    return plan


def _sample_plan(mech_prob, n_gens, sizes, ent_tgt, ent_val, d, montgomery, pack_dtype, mech_table=None):
    """
    Lays out the arrays of `DetectorErrorModel._flatten` for `_sample_chunks`.

    Mechanisms with pi >= 1 fire in every shot. Those with 0 < pi < 1 are
    grouped into bins by the exponent and top 3 mantissa bits of pi, so the
    probabilities in a bin are within a factor 9/8; bin_pmax is the largest
    one and bin_log_keep its log(1 - pmax). Mechanisms with pi <= 0 or no
    entries are left out.

    Each mechanism kept becomes one block of `pack`, so firing it reads one
    stretch of memory: the number of generators, then for each generator the
    number of entries followed by (target, value) pairs. The block of a
    table mechanism starts with -(t + 1) instead, t being its table in
    `mech_table` (`DetectorErrorModel._table_arrays`), and has one generator
    per coordinate of the table. A table mechanism is binned by its total
    probability like any other. The value is the
    coefficient (already reduced mod q), in Montgomery form v * 2**32 mod q
    when `montgomery` (odd q). info[k] = (block offset, probability bits) for
    the k-th mechanism in bin order (bins in increasing probability,
    mechanisms in index order within a bin); always_off holds the blocks of
    pi >= 1. `pack` has dtype `pack_dtype`; int32 is enough when every target
    is below 2**31 (values are below q, which is below 2**31).

    This runs in NumPy rather than numba: it is linear work done once per
    `DetectorErrorModel.sample` call or `compile_sampler`, and leaving it
    out of numba saves its compile time on first use.

    Returns:
        tuple: (pack, info, always_off, bin_ptr, bin_pmax, bin_log_keep, cost, order),
            cost estimating the work per shot of the firings, and order
            the index into `dem.mechanisms` of every block: the rows of
            info first, then the entries of always_off.

    Raises:
        ValueError: If a probability is NaN.
    """
    if np.isnan(mech_prob).any():
        raise ValueError("a mechanism probability is NaN")
    if montgomery:
        ent_val = (ent_val << 32) % d
    layout = None
    if mech_prob.dtype == np.float64 and n_gens.dtype == np.int64 and sizes.dtype == np.int64:
        from ._backend import _native
        native = _native()
        if native is not None:
            layout = native.sample_layout(np.ascontiguousarray(mech_prob), np.ascontiguousarray(n_gens),
                                          np.ascontiguousarray(sizes))
    if layout is not None:
        # The arrays below in one pass; the cost is summed here as below.
        gen_ptr, ent_ptr, work, live, always, order, block_off, info, always_off, bin_ptr, bin_pmax = layout
        cost = float(work[always].sum()) + _pairwise_sum(mech_prob[live] * work[live])
        pack = np.empty(int(block_off[-1]), dtype=pack_dtype)
        if not _fill_sample_pack(order, n_gens, sizes, ent_tgt, ent_val, gen_ptr, ent_ptr, block_off, mech_table,
                                 pack):
            _layout_sample_pack(order, n_gens, sizes, ent_tgt, ent_val, gen_ptr, ent_ptr, block_off, mech_table, pack)
        info = info.reshape(-1, 2)
        bin_log_keep = np.array([_cached_log_keep(p) for p in bin_pmax.tolist()], dtype=np.float64)
        return pack, info, always_off, bin_ptr, bin_pmax, bin_log_keep, cost, order
    n_mech = len(mech_prob)
    gen_ptr = np.zeros(n_mech + 1, dtype=np.int64)
    np.cumsum(n_gens, out=gen_ptr[1:])
    ent_ptr = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=ent_ptr[1:])
    mech_ent = ent_ptr[gen_ptr[1:]] - ent_ptr[gen_ptr[:-1]]
    work = n_gens + mech_ent
    live = np.flatnonzero((mech_ent > 0) & (mech_prob > 0.0) & (mech_prob < 1.0))
    always = np.flatnonzero((mech_ent > 0) & (mech_prob >= 1.0))
    cost = float(work[always].sum()) + _pairwise_sum(mech_prob[live] * work[live])
    # For positive doubles the bit pattern grows with the value; a stable sort keeps index order in a bin.
    keys = mech_prob[live].view(np.int64) >> 49
    by_key = np.argsort(keys, kind="stable")
    live = live[by_key]
    keys = keys[by_key]
    order = np.concatenate((live, always))
    # One block per mechanism, in that order.
    block = 1 + n_gens[order] + 2 * mech_ent[order]
    block_off = np.zeros(len(order) + 1, dtype=np.int64)
    np.cumsum(block, out=block_off[1:])
    pack = np.empty(int(block_off[-1]), dtype=pack_dtype)
    if not _fill_sample_pack(order, n_gens, sizes, ent_tgt, ent_val, gen_ptr, ent_ptr, block_off, mech_table, pack):
        _layout_sample_pack(order, n_gens, sizes, ent_tgt, ent_val, gen_ptr, ent_ptr, block_off, mech_table, pack)
    n_live = len(live)
    info = np.empty((n_live, 2), dtype=np.int64)
    info[:, 0] = block_off[:n_live]
    info[:, 1] = mech_prob[live].view(np.int64)
    always_off = np.ascontiguousarray(block_off[n_live:-1])
    starts = (np.flatnonzero(np.concatenate(([True], keys[1:] != keys[:-1]))) if n_live
              else np.zeros(0, dtype=np.int64))
    bin_ptr = np.append(starts, n_live).astype(np.int64)
    bin_pmax = np.maximum.reduceat(mech_prob[live], starts) if n_live else np.zeros(0, dtype=np.float64)
    bin_log_keep = np.array([_cached_log_keep(p) for p in bin_pmax.tolist()], dtype=np.float64)
    return (pack, info, always_off, bin_ptr, np.ascontiguousarray(bin_pmax, dtype=np.float64), bin_log_keep, cost,
            order)


def _pairwise_sum(x: np.ndarray) -> float:
    """float(x.sum()) of a contiguous 1-d float64 array as one pairwise sum over all of x.

    That is how NumPy 2.3 and later reduce it, and what sdim._native's numpy_sum repeats for the
    sampler cost. NumPy before 2.3 sums each buffer of np.getbufsize() items (8192 by default)
    pairwise and adds the buffer sums in turn, which can differ in the last bits once x is longer
    than a buffer. Halving x at the split points of the pairwise sum until the parts fit in a
    buffer gives the one-sum result on every NumPy.
    """
    n = len(x)
    if n <= 128 or n <= np.getbufsize():
        return float(x.sum())
    n2 = n // 2
    n2 -= n2 % 8
    return _pairwise_sum(x[:n2]) + _pairwise_sum(x[n2:])


# _log_keep of the bin maxima of _sample_plan, which are positive (so 0.0 and -0.0 never share a key):
# models compiled again and again have the same few.
_LOG_KEEP_CACHE = {}


def _cached_log_keep(p: float) -> float:
    value = _LOG_KEEP_CACHE.get(p)
    if value is None:
        if len(_LOG_KEEP_CACHE) >= 4096:
            _LOG_KEEP_CACHE.clear()
        value = _LOG_KEEP_CACHE[p] = _log_keep(p)
    return value


def _fill_sample_pack(order, n_gens, sizes, ent_tgt, ent_val, gen_ptr, ent_ptr, block_off, mech_table, pack) -> bool:
    """`_layout_sample_pack` in one pass in sdim._native, or False (pack is then to be written again)."""
    from ._backend import _native
    native = _native()
    if native is None or pack.dtype not in (np.int64, np.int32):
        return False
    arrays = [np.ascontiguousarray(a, dtype=np.int64) for a in (order, n_gens, sizes, ent_tgt, ent_val, gen_ptr,
                                                                ent_ptr, block_off)]
    table = None if mech_table is None else np.ascontiguousarray(mech_table, dtype=np.int64)
    return bool(native.fill_sample_pack(*arrays, table, pack))


def _layout_sample_pack(order, n_gens, sizes, ent_tgt, ent_val, gen_ptr, ent_ptr, block_off, mech_table, pack):
    """Writes the blocks of `_sample_plan` into pack, one per mechanism of order, from block_off."""
    pack[block_off[:-1]] = n_gens[order]
    if mech_table is not None:
        tabled = np.flatnonzero(mech_table[order] >= 0)
        pack[block_off[tabled]] = -(mech_table[order[tabled]] + 1)
    gens = _segments(gen_ptr[order], n_gens[order])
    gen_mech = np.repeat(order, n_gens[order])
    gen_off = np.repeat(block_off[:-1], n_gens[order])
    gen_pos = gen_off + 1 + (gens - gen_ptr[gen_mech]) + 2 * (ent_ptr[gens] - ent_ptr[gen_ptr[gen_mech]])
    pack[gen_pos] = sizes[gens]
    ents = _segments(ent_ptr[gens], sizes[gens])
    ent_pos = np.repeat(gen_pos + 1 - 2 * ent_ptr[gens], sizes[gens]) + 2 * ents
    pack[ent_pos] = ent_tgt[ents]
    pack[ent_pos + 1] = ent_val[ents]


@_kernel(nogil=True)
def _sort_touched(touched, n, spare, digit_count, passes, marks):
    """
    Sorts touched[:n], distinct detector indices below 256**passes, in place.

    marks is the bitmap of the same detectors (bit t of word t >> 6 set
    for each listed t, and no other bit), with one word per 64 detectors.
    A short list (up to 32 entries) is sorted by insertion. A longer one
    takes the cheaper of two ways. A least-significant-digit radix sort on
    bytes counts the n keys into 256 buckets in each of the `passes`
    passes and moves them to `spare` and back, about passes * (2 n + 256)
    steps. Walking the words of `marks` in order and reading the set bits
    of each (with the de Bruijn table `_LOW_BIT`) costs one step per word
    and one per detector, len(marks) + n steps. So the sort costs about
    min(passes * (2 n + 256), len(marks) + n), linear in n. spare has room
    for n entries, and digit_count for 257. The marks are not changed.
    """
    if n <= 32:
        for i in range(1, n):
            x = touched[i]
            j = i - 1
            while j >= 0 and touched[j] > x:
                touched[j + 1] = touched[j]
                j -= 1
            touched[j + 1] = x
        return
    n_words = marks.shape[0]
    if passes * (2 * n + 256) > n_words:
        one = np.uint64(1)
        k = 0
        for w in range(n_words):
            m = marks[w]
            while m != 0:
                low = m & (~m + one)
                m ^= low
                touched[k] = w * 64 + _LOW_BIT[np.int64((low * np.uint64(0x07EDD5E59A4E28C2)) >> np.uint64(58))]
                k += 1
        return
    src = touched
    dst = spare
    for p in range(passes):
        shift = 8 * p
        digit_count[:] = 0
        for i in range(n):
            digit_count[((src[i] >> shift) & 255) + 1] += 1
        for k in range(256):
            digit_count[k + 1] += digit_count[k]
        for i in range(n):
            k = (src[i] >> shift) & 255
            dst[digit_count[k]] = src[i]
            digit_count[k] += 1
        src, dst = dst, src
    if passes % 2 == 1:
        touched[:n] = spare[:n]


@njit(inline="always")
def _chain_terms(tlist, nt, tval, d, ch_end, run_of, run_start, run_end, sign_prefix, net_runs, run_live, term_run,
                 term_w, term_a):
    """
    The terms of a magic model's shot in chain form (section 15.3 of `sdim/tableau/MAGIC.md`).

    tlist[:nt] are distinct chain positions (the axes of a magic model renumbered so that every
    chain is a contiguous range, in chain order) and tval their summed chain rows. The total of a
    chain position is the prefix sum of tval along its chain, so it is constant on the pieces
    between consecutive listed positions. Each piece with a non-zero total A gives a term for the
    run of its first position, one for the run of its last position if that is another run, and
    one for every run in between whose net sign is not 0 mod q (net_runs, sorted). A term is
    (run, W, A), W the sum of the signs of the run's positions inside the piece, from the prefix
    sums sign_prefix of the signs. Terms with W = 0 mod q or a run with an empty row img
    (run_live 0) are left out. tlist[:nt] is sorted in place. The terms go to term_run, term_w
    and term_a, which have room for 2 nt plus the number of runs, and their number is returned.

    At q = 2 the weight W of a term is taken mod 4, since a run of weight W rotates by S_Q(-W)
    with an exponent mod 4 (section 19.8 of the note), and net_runs then holds the runs whose net
    weight is not 0 mod 4.
    """
    if nt <= 32:
        for i in range(1, nt):
            x = tlist[i]
            j = i - 1
            while j >= 0 and tlist[j] > x:
                tlist[j + 1] = tlist[j]
                j -= 1
            tlist[j + 1] = x
    else:
        tlist[:nt].sort()
    wmod = 4 if d == 2 else d
    n_terms = 0
    i = 0
    while i < nt:
        end_chain = ch_end[tlist[i]]
        total = 0
        while i < nt and tlist[i] < end_chain:
            a = tlist[i]
            total += tval[a]
            if total >= d:
                total -= d
            stop = end_chain
            if i + 1 < nt and tlist[i + 1] < end_chain:
                stop = tlist[i + 1]
            i += 1
            if total == 0:
                continue
            # The piece a .. stop - 1 has the total `total`. Its terms are the first run, the runs
            # strictly between the first and the last one that have a net sign, and the last run.
            first = run_of[a]
            last = run_of[stop - 1]
            k_lo = 0
            k_hi = 0
            if last > first + 1:
                k_lo = np.searchsorted(net_runs, first + 1)
                k_hi = np.searchsorted(net_runs, last)
            n_cand = 1 + (k_hi - k_lo) + (1 if last != first else 0)
            for c in range(n_cand):
                if c == 0:
                    r = first
                    w = sign_prefix[stop if first == last else run_end[first]] - sign_prefix[a]
                elif c <= k_hi - k_lo:
                    r = net_runs[k_lo + c - 1]
                    w = sign_prefix[run_end[r]] - sign_prefix[run_start[r]]
                else:
                    r = last
                    w = sign_prefix[stop] - sign_prefix[run_start[last]]
                # W mod q, and mod 4 at q = 2. |W| is a sum of weights, usually below the modulus.
                if w < 0:
                    w += wmod
                if w < 0 or w >= wmod:
                    w %= wmod
                    if w < 0:
                        w += wmod
                if w == 0 or run_live[r] == 0:
                    continue
                term_run[n_terms] = r
                term_w[n_terms] = w
                term_a[n_terms] = total
                n_terms += 1
    return n_terms


@njit(inline="always")
def _reset_columns(keep, n_alive, term_ptr, local, col_new):
    """Sets col_new back to -1 on the columns of the terms keep[:n_alive]."""
    for a in range(n_alive):
        i = keep[a]
        for j in range(term_ptr[i], term_ptr[i + 1]):
            col_new[local[j]] = -1


@njit(inline="always")
def _small_component_flips(keep, n, m2, term_ptr, local, col_new, flip, word):
    """
    `_component_flips` for at most 64 terms with at most 64 columns, numbered by col_new: every bit
    row is one word, and word (9 rows of 64 words) holds the rows, so nothing is allocated.
    """
    one = np.uint64(1)
    rows, combo, null, gram, gcombo, rad = word[0], word[1], word[2], word[3], word[4], word[5]
    pivot_row, gpivot, rpiv = word[6], word[7], word[8]
    for a in range(n):
        i = keep[a]
        v = np.uint64(0)
        for j in range(term_ptr[i], term_ptr[i + 1]):
            v ^= one << np.uint64(col_new[local[j]])
        rows[a] = v
        combo[a] = one << np.uint64(a)
    for c in range(m2):
        pivot_row[c] = np.uint64(64)
    # 1. A basis of L: the combinations of rows that vanish.
    n_null = 0
    for a in range(n):
        while True:
            v = rows[a]
            if v == 0:
                null[n_null] = combo[a]
                n_null += 1
                break
            low = 0
            while (v >> np.uint64(low)) & one == 0:
                low += 1
            pr = pivot_row[low]
            if pr == 64:
                pivot_row[low] = np.uint64(a)
                break
            rows[a] ^= rows[pr]
            combo[a] ^= combo[pr]
    if n_null == 0:
        return
    # 2. The radical of L: the combinations of the basis whose Gram rows vanish.
    for a in range(n_null):
        g = np.uint64(0)
        for b2 in range(n_null):
            v = null[a] & null[b2]
            par = 0
            while v != 0:
                v &= v - one
                par ^= 1
            if par:
                g |= one << np.uint64(b2)
        gram[a] = g
        gcombo[a] = one << np.uint64(a)
        gpivot[a] = np.uint64(64)
    n_rad = 0
    for a in range(n_null):
        while True:
            v = gram[a]
            if v == 0:
                s = np.uint64(0)
                for b2 in range(n_null):
                    if (gcombo[a] >> np.uint64(b2)) & one:
                        s ^= null[b2]
                rad[n_rad] = s
                n_rad += 1
                break
            low = 0
            while (v >> np.uint64(low)) & one == 0:
                low += 1
            pr = gpivot[low]
            if pr == 64:
                gpivot[low] = np.uint64(a)
                break
            gram[a] ^= gram[pr]
            gcombo[a] ^= gcombo[pr]
    # 3. The reduced basis of the radical, as in `_component_flips`.
    n_basis = 0
    for a in range(n_rad):
        v = rad[a]
        for bb in range(n_basis):
            if (v >> rpiv[bb]) & one:
                v ^= rad[bb]
        if v == 0:
            continue
        low = 0
        while (v >> np.uint64(low)) & one == 0:
            low += 1
        for bb in range(n_basis):
            if (rad[bb] >> np.uint64(low)) & one:
                rad[bb] ^= v
        rad[n_basis] = v
        rpiv[n_basis] = np.uint64(low)
        n_basis += 1
    for bb in range(n_basis):
        v = rad[bb]
        weight = 0
        while v != 0:
            v &= v - one
            weight += 1
        if (weight >> 1) & 1:
            flip[keep[rpiv[bb]]] = True


@njit(inline="always")
def _component_flips(keep, n_alive, term_ptr, local, col_new, flip, word):
    """
    The flips of `_odd_term_flips` for the terms keep[:n_alive], in increasing order, which share
    no column with any other remaining term. col_new is -1 on every column, and is again on return.
    A component of at most 64 terms with at most 64 columns runs in the words of `word`.
    """
    m2 = 0
    for a in range(n_alive):
        i = keep[a]
        for j in range(term_ptr[i], term_ptr[i + 1]):
            if col_new[local[j]] < 0:
                col_new[local[j]] = m2
                m2 += 1
    if n_alive <= 64 and m2 <= 64:
        _small_component_flips(keep, n_alive, m2, term_ptr, local, col_new, flip, word)
        _reset_columns(keep, n_alive, term_ptr, local, col_new)
        return
    wc = (m2 + 63) // 64
    wt = (n_alive + 63) // 64
    one = np.uint64(1)
    rows = np.zeros((n_alive, wc), dtype=np.uint64)
    combo = np.zeros((n_alive, wt), dtype=np.uint64)
    for a in range(n_alive):
        i = keep[a]
        for j in range(term_ptr[i], term_ptr[i + 1]):
            c = col_new[local[j]]
            rows[a, c >> 6] ^= one << np.uint64(c & 63)
        combo[a, a >> 6] = one << np.uint64(a & 63)
    # 1. A basis of L: the combinations of rows that vanish.
    pivot_row = np.full(m2, -1, dtype=np.int64)
    null = np.zeros((n_alive, wt), dtype=np.uint64)
    n_null = 0
    for a in range(n_alive):
        while True:
            low = -1
            for w in range(wc):
                if rows[a, w] != 0:
                    v = rows[a, w]
                    b = 0
                    while (v >> np.uint64(b)) & one == 0:
                        b += 1
                    low = 64 * w + b
                    break
            if low < 0:
                for w in range(wt):
                    null[n_null, w] = combo[a, w]
                n_null += 1
                break
            pr = pivot_row[low]
            if pr < 0:
                pivot_row[low] = a
                break
            for w in range(wc):
                rows[a, w] ^= rows[pr, w]
            for w in range(wt):
                combo[a, w] ^= combo[pr, w]
    if n_null == 0:
        _reset_columns(keep, n_alive, term_ptr, local, col_new)
        return
    # 2. The radical of L: the combinations of the basis whose Gram rows vanish.
    wn = (n_null + 63) // 64
    gram = np.zeros((n_null, wn), dtype=np.uint64)
    gcombo = np.zeros((n_null, wn), dtype=np.uint64)
    for a in range(n_null):
        for b2 in range(n_null):
            par = 0
            for w in range(wt):
                v = null[a, w] & null[b2, w]
                while v != 0:
                    v &= v - one
                    par ^= 1
            if par:
                gram[a, b2 >> 6] ^= one << np.uint64(b2 & 63)
        gcombo[a, a >> 6] = one << np.uint64(a & 63)
    gpivot = np.full(n_null, -1, dtype=np.int64)
    rad = np.zeros((n_null, wt), dtype=np.uint64)
    n_rad = 0
    for a in range(n_null):
        while True:
            low = -1
            for w in range(wn):
                if gram[a, w] != 0:
                    v = gram[a, w]
                    b = 0
                    while (v >> np.uint64(b)) & one == 0:
                        b += 1
                    low = 64 * w + b
                    break
            if low < 0:
                for b2 in range(n_null):
                    if (gcombo[a, b2 >> 6] >> np.uint64(b2 & 63)) & one:
                        for w in range(wt):
                            rad[n_rad, w] ^= null[b2, w]
                n_rad += 1
                break
            pr = gpivot[low]
            if pr < 0:
                gpivot[low] = a
                break
            for w in range(wn):
                gram[a, w] ^= gram[pr, w]
                gcombo[a, w] ^= gcombo[pr, w]
    # 3. A reduced basis of the radical. Its vectors with |s| / 2 odd put their pivot in y. Each new
    # row is reduced by every basis row, whose pivots it then lacks, and its own pivot is cleared
    # from the basis rows, so the basis stays reduced.
    rpiv = np.full(n_rad, -1, dtype=np.int64)
    n_basis = 0
    for a in range(n_rad):
        for bb in range(n_basis):
            pv = rpiv[bb]
            if (rad[a, pv >> 6] >> np.uint64(pv & 63)) & one:
                for w in range(wt):
                    rad[a, w] ^= rad[bb, w]
        low = -1
        for w in range(wt):
            if rad[a, w] != 0:
                v = rad[a, w]
                b = 0
                while (v >> np.uint64(b)) & one == 0:
                    b += 1
                low = 64 * w + b
                break
        if low < 0:
            continue
        for bb in range(n_basis):
            if (rad[bb, low >> 6] >> np.uint64(low & 63)) & one:
                for w in range(wt):
                    rad[bb, w] ^= rad[a, w]
        for w in range(wt):
            rad[n_basis, w] = rad[a, w]
        rpiv[n_basis] = low
        n_basis += 1
    for bb in range(n_basis):
        weight = 0
        for w in range(wt):
            v = rad[bb, w]
            while v != 0:
                v &= v - one
                weight += 1
        if (weight >> 1) & 1:
            flip[keep[rpiv[bb]]] = True
    _reset_columns(keep, n_alive, term_ptr, local, col_new)




@_kernel()
def _odd_term_flips_small(runs, n_odd, kap_ptr, kap_col):
    """
    `_odd_term_flips` for at most 64 terms whose rows kappa' have at most 64 columns in all.

    Each row is one word over the columns, numbered in order of first appearance. The peeling
    removes, round by round, every remaining row with a column that no other remaining row has,
    which leaves the same terms as removing them one by one. The remaining terms, in increasing
    order, get the three eliminations of `_small_component_flips` on single words. The reduced
    basis of the radical is unique, so the flips are those of `_odd_term_flips`. One array is
    allocated, which is what makes this cheaper for the few terms of a sampler's shot.

    Returns:
        tuple: (done, mask): done is False when the terms do not fit, and bit i of mask is set
            for the terms of y.
    """
    one = np.uint64(1)
    zero = np.uint64(0)
    if n_odd > 64:
        return False, zero
    word = np.empty((11, 64), dtype=np.uint64)
    rows, cols = word[9], word[10]
    m = 0
    for i in range(n_odd):
        r = runs[i]
        v = zero
        for e in range(kap_ptr[r], kap_ptr[r + 1]):
            k = np.uint64(kap_col[e])
            c = 0
            while c < m and cols[c] != k:
                c += 1
            if c == m:
                if m == 64:
                    return False, zero
                cols[m] = k
                m += 1
            v ^= one << np.uint64(c)
        rows[i] = v
    return True, _odd_word_mask(word, n_odd, m)


@njit(inline="always")
def _low_bit(x):
    """Trailing zeros of a nonzero word, as the population count of its lower bits."""
    lower = (x - np.uint64(1)) & ~x
    count = 0
    while lower:
        lower &= lower - np.uint64(1)
        count += 1
    return count


@njit(inline="always")
def _odd_word_mask(word, n_odd, m):
    """Half-weight solution for up to 64 rows packed in word[9], on m <= 64 columns."""
    one = np.uint64(1)
    zero = np.uint64(0)
    rows, keep = word[9], word[8]
    alive = ~zero if n_odd == 64 else (one << np.uint64(n_odd)) - one
    while True:
        seen1 = zero
        seen2 = zero
        for i in range(n_odd):
            if (alive >> np.uint64(i)) & one:
                seen2 |= seen1 & rows[i]
                seen1 |= rows[i]
        private = seen1 & ~seen2
        changed = False
        for i in range(n_odd):
            if (alive >> np.uint64(i)) & one and rows[i] & private:
                alive &= ~(one << np.uint64(i))
                changed = True
        if not changed:
            break
    n = 0
    for i in range(n_odd):
        if (alive >> np.uint64(i)) & one:
            keep[n] = np.uint64(i)
            word[0, n] = rows[i]
            word[1, n] = one << np.uint64(n)
            n += 1
    mask = zero
    if n < 2:
        return mask
    r_rows, combo, null, gram, gcombo, rad = word[0], word[1], word[2], word[3], word[4], word[5]
    pivot_row, gpivot = word[6], word[7]
    for c in range(m):
        pivot_row[c] = np.uint64(64)
    # 1. A basis of L.
    n_null = 0
    for a in range(n):
        while True:
            v = r_rows[a]
            if v == 0:
                null[n_null] = combo[a]
                n_null += 1
                break
            low = _low_bit(v)
            pr = pivot_row[low]
            if pr == 64:
                pivot_row[low] = np.uint64(a)
                break
            r_rows[a] ^= r_rows[pr]
            combo[a] ^= combo[pr]
    if n_null == 0:
        return mask
    # 2. The radical of L.
    for a in range(n_null):
        g = zero
        for b2 in range(n_null):
            v = null[a] & null[b2]
            par = 0
            while v != 0:
                v &= v - one
                par ^= 1
            if par:
                g |= one << np.uint64(b2)
        gram[a] = g
        gcombo[a] = one << np.uint64(a)
        gpivot[a] = np.uint64(64)
    n_rad = 0
    for a in range(n_null):
        while True:
            v = gram[a]
            if v == 0:
                acc = zero
                for b2 in range(n_null):
                    if (gcombo[a] >> np.uint64(b2)) & one:
                        acc ^= null[b2]
                rad[n_rad] = acc
                n_rad += 1
                break
            low = _low_bit(v)
            pr = gpivot[low]
            if pr == 64:
                gpivot[low] = np.uint64(a)
                break
            gram[a] ^= gram[pr]
            gcombo[a] ^= gcombo[pr]
    # 3. The reduced basis of the radical (pivots in rpiv, the free words of pivot_row).
    rpiv = pivot_row
    n_basis = 0
    for a in range(n_rad):
        v = rad[a]
        for bb in range(n_basis):
            if (v >> rpiv[bb]) & one:
                v ^= rad[bb]
        if v == 0:
            continue
        low = _low_bit(v)
        for bb in range(n_basis):
            if (rad[bb] >> np.uint64(low)) & one:
                rad[bb] ^= v
        rad[n_basis] = v
        rpiv[n_basis] = np.uint64(low)
        n_basis += 1
    for bb in range(n_basis):
        v = rad[bb]
        weight = 0
        while v != 0:
            v &= v - one
            weight += 1
        if (weight >> 1) & 1:
            mask |= one << keep[rpiv[bb]]
    return mask


@_kernel()
def _odd_term_flips(runs, n_odd, kap_ptr, kap_col):
    """
    The odd terms of a q = 2 shot whose row img the offset holds once more: the vector y of
    Theorem 19.1 of `sdim/tableau/MAGIC.md`, for the terms runs[:n_odd] with gauge rows kappa'.

    y is any vector with y . s = |s| / 2 mod 2 on the radical of L = {s : kappa'_s = 0}. First a
    term with a column that no other remaining term has is removed, again and again: it is in no
    vector of L. When fewer than two terms remain, L is 0 and y is 0, which decides most shots with
    no elimination. Otherwise the remaining terms are split into components, two terms being in one
    component when they share a column, and each component of two or more terms gets three
    eliminations on bit rows: a basis of L from the rows kappa' of its terms (tracking the
    combinations), the radical of the Gram matrix of that basis, and the reduced basis of the
    radical, each of whose vectors with |s| / 2 odd puts its pivot in y. The reduced basis of the
    radical of all terms is the union of those of the components, so y is that of one elimination
    on all terms. The cost is the entries of the rows, plus the eliminations within components.

    Returns:
        np.ndarray: One bool per term, True for the terms of y.
    """
    flip = np.zeros(n_odd, dtype=np.bool_)
    n_ent = 0
    for i in range(n_odd):
        n_ent += kap_ptr[runs[i] + 1] - kap_ptr[runs[i]]
    ent_col = np.empty(n_ent, dtype=np.int64)
    ent_term = np.empty(n_ent, dtype=np.int64)
    e = 0
    for i in range(n_odd):
        r = runs[i]
        for k in range(kap_ptr[r], kap_ptr[r + 1]):
            ent_col[e] = kap_col[k]
            ent_term[e] = i
            e += 1
    # Local column ids in the order of first appearance, from a hash table of the columns (the
    # flips do not depend on the numbering), the terms of each column (CSR) and the columns of
    # each term.
    size = 16
    while size < 2 * n_ent:
        size *= 2
    mask = size - 1
    table_col = np.full(size, -1, dtype=np.int64)
    table_id = np.empty(size, dtype=np.int64)
    local = np.empty(n_ent, dtype=np.int64)
    m = 0
    for j in range(n_ent):
        col = ent_col[j]
        h = (col * 2654435761) & mask
        while table_col[h] != -1 and table_col[h] != col:
            h = (h + 1) & mask
        if table_col[h] == -1:
            table_col[h] = col
            table_id[h] = m
            m += 1
        local[j] = table_id[h]
    col_ptr = np.zeros(m + 1, dtype=np.int64)
    for j in range(n_ent):
        col_ptr[local[j] + 1] += 1
    for c in range(m):
        col_ptr[c + 1] += col_ptr[c]
    col_term = np.empty(n_ent, dtype=np.int64)
    fill = col_ptr[:m].copy()
    for j in range(n_ent):
        c = local[j]
        col_term[fill[c]] = ent_term[j]
        fill[c] += 1
    term_ptr = np.zeros(n_odd + 1, dtype=np.int64)
    for i in range(n_odd):
        term_ptr[i + 1] = term_ptr[i] + kap_ptr[runs[i] + 1] - kap_ptr[runs[i]]
    count = col_ptr[1:] - col_ptr[:m]
    alive = np.ones(n_odd, dtype=np.bool_)
    queue = np.empty(n_ent + 1, dtype=np.int64)
    nq = 0
    for c in range(m):
        if count[c] == 1:
            queue[nq] = c
            nq += 1
    n_alive = n_odd
    head = 0
    while head < nq:
        c = queue[head]
        head += 1
        if count[c] != 1:
            continue
        owner = -1
        for j in range(col_ptr[c], col_ptr[c + 1]):
            if alive[col_term[j]]:
                owner = col_term[j]
                break
        if owner < 0:
            continue
        alive[owner] = False
        n_alive -= 1
        for j in range(term_ptr[owner], term_ptr[owner + 1]):
            c2 = local[j]
            count[c2] -= 1
            if count[c2] == 1:
                queue[nq] = c2
                nq += 1
    if n_alive < 2:
        return flip
    # Two remaining terms that share a column are in one component. Terms of different components
    # have rows with disjoint columns, so L, its radical and the reduced basis of the radical are
    # the direct sums of those of the components, and each component is solved alone. The flips
    # are the same as those of one elimination on all terms, at a cost linear in the components.
    root = np.arange(n_odd)
    col_first = np.full(m, -1, dtype=np.int64)
    for i in range(n_odd):
        if not alive[i]:
            continue
        for j in range(term_ptr[i], term_ptr[i + 1]):
            c = local[j]
            f = col_first[c]
            if f < 0:
                col_first[c] = i
                continue
            ra = i
            while root[ra] != ra:
                root[ra] = root[root[ra]]
                ra = root[ra]
            rb = f
            while root[rb] != rb:
                root[rb] = root[root[rb]]
                rb = root[rb]
            if ra < rb:
                root[rb] = ra
            elif rb < ra:
                root[ra] = rb
    comp_size = np.zeros(n_odd, dtype=np.int64)
    for i in range(n_odd):
        if alive[i]:
            r = i
            while root[r] != r:
                r = root[r]
            root[i] = r
            comp_size[r] += 1
    comp_ptr = np.zeros(n_odd + 1, dtype=np.int64)
    for i in range(n_odd):
        comp_ptr[i + 1] = comp_ptr[i] + comp_size[i]
    members = np.empty(n_alive, dtype=np.int64)
    fill = comp_ptr[:n_odd].copy()
    for i in range(n_odd):
        if alive[i]:
            members[fill[root[i]]] = i
            fill[root[i]] += 1
    col_new = np.full(m, -1, dtype=np.int64)
    word = np.empty((9, 64), dtype=np.uint64)
    for r in range(n_odd):
        size = comp_size[r]
        if size >= 2:
            _component_flips(members[comp_ptr[r]:comp_ptr[r + 1]], size, term_ptr, local, col_new, flip, word)
    return flip


@njit(inline="always")
def _all_private(runs, n_odd, kap_ptr, kap_col):
    """
    Whether each of the terms runs[:n_odd] has a gauge column in its row kappa' that no other of them has.

    Then no combination of the rows vanishes, L = 0 and the solve of `_odd_term_flips` gives nothing, so
    most shots of a sampler need no elimination and allocate nothing. Rows are sorted, so a column is
    looked up in another row by binary search. A shot with more than 16 odd terms is left to the solver.
    """
    if n_odd > 16:
        return False
    for i in range(n_odd):
        r = runs[i]
        found = False
        for e in range(kap_ptr[r], kap_ptr[r + 1]):
            k = kap_col[e]
            shared = False
            for i2 in range(n_odd):
                if i2 == i:
                    continue
                r2 = runs[i2]
                lo = kap_ptr[r2]
                hi = kap_ptr[r2 + 1]
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if kap_col[mid] < k:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo < kap_ptr[r2 + 1] and kap_col[lo] == k:
                    shared = True
                    break
            if not shared:
                found = True
                break
        if not found:
            return False
    return True


@njit(inline="always")
def _rotate_qubit(det, obs, shot, nd, tlist, nt, tval, chain, term_run, term_w, term_a, uval, ustamp, s0, s1, s2,
                  s3):
    """
    `_rotate` at q = 2 (Theorem 19.1 and section 19.8 of `sdim/tableau/MAGIC.md`).

    The terms (run, W) come from `_chain_terms` with W mod 4, and a term rotates by S_Q(eta),
    eta = -W mod 4. A term with eta = 2 flips its row img. An odd term draws the coin of each gauge
    column of its row kappa' that the shot has not drawn (one bit of a draw), and flips img when
    h + b + kappa' . u is odd, with eta = 1 + 2 h. Then `_odd_term_flips` gives the odd terms whose
    img the offset holds once more. Coins come from the stream in the order of the terms, as at odd
    q. Returns the random state.
    """
    (lam, ch_end, run_of, run_start, run_end, sign_prefix, net_runs, run_live, run_phase, img_ptr, img_tgt, img_val,
     kap_ptr, kap_col, kap_val) = chain
    one = np.uint64(1)
    n_terms = _chain_terms(tlist, nt, tval, 2, ch_end, run_of, run_start, run_end, sign_prefix, net_runs, run_live,
                           term_run, term_w, term_a)
    # Do not specialize both solvers for a literal zero while typing this loop.
    n_odd = np.int64(0)
    for i in range(n_terms):
        r = term_run[i]
        eta = (4 - term_w[i]) & 3
        c = 1
        if eta != 2:
            c = (eta >> 1) ^ run_phase[r]
            for e in range(kap_ptr[r], kap_ptr[r + 1]):
                k = kap_col[e]
                if ustamp[k] != shot:
                    ustamp[k] = shot
                    rnd, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                    uval[k] = np.int64((rnd >> np.uint64(63)) & one)
                c ^= uval[k] & kap_val[e]
            term_run[n_odd] = r
            n_odd += 1
        if c & 1:
            for e in range(img_ptr[r], img_ptr[r + 1]):
                t = img_tgt[e]
                if t < nd:
                    det[shot, t] ^= 1
                else:
                    obs[shot, t - nd] ^= 1
    if n_odd >= 2 and not _all_private(term_run, n_odd, kap_ptr, kap_col):
        done, mask = _odd_term_flips_small(term_run, n_odd, kap_ptr, kap_col)
        if done:
            for i in range(n_odd):
                if (mask >> np.uint64(i)) & one:
                    r = term_run[i]
                    for e in range(img_ptr[r], img_ptr[r + 1]):
                        t = img_tgt[e]
                        if t < nd:
                            det[shot, t] ^= 1
                        else:
                            obs[shot, t - nd] ^= 1
        else:
            flips = _odd_term_flips(term_run, n_odd, kap_ptr, kap_col)
            for i in range(n_odd):
                if flips[i]:
                    r = term_run[i]
                    for e in range(img_ptr[r], img_ptr[r + 1]):
                        t = img_tgt[e]
                        if t < nd:
                            det[shot, t] ^= 1
                        else:
                            obs[shot, t - nd] ^= 1
    return s0, s1, s2, s3


@njit(inline="always")
def _skip_coins(shot, d, thresh, tlist, nt, tval, chain, term_run, term_w, term_a, ustamp, s0, s1, s2, s3):
    """
    Draws the coins that `_rotate` draws for these arguments, and adds nothing. Returns the random state.

    At q = 2 a term with W = 2 mod 4 reads no coin. The coins of a rejected shot have no use, but the
    next shot reads the stream after them.
    """
    (lam, ch_end, run_of, run_start, run_end, sign_prefix, net_runs, run_live, run_phase, img_ptr, img_tgt, img_val,
     kap_ptr, kap_col, kap_val) = chain
    d_u = np.uint64(d)
    low32 = np.uint64(0xFFFFFFFF)
    n_terms = _chain_terms(tlist, nt, tval, d, ch_end, run_of, run_start, run_end, sign_prefix, net_runs, run_live,
                           term_run, term_w, term_a)
    for i in range(n_terms):
        if d == 2 and term_w[i] == 2:
            continue
        r = term_run[i]
        for e in range(kap_ptr[r], kap_ptr[r + 1]):
            k = kap_col[e]
            if ustamp[k] != shot:
                ustamp[k] = shot
                while True:
                    rnd, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                    if d == 2 or ((rnd >> np.uint64(32)) * d_u & low32) >= thresh:
                        break
    return s0, s1, s2, s3


@njit(inline="always")
def _rotate(det, obs, shot, nd, d, thresh, inv2, tlist, nt, tval, chain, term_run, term_w, term_a, uval, ustamp, s0,
            s1, s2, s3):
    """
    Adds the rotation term of a magic model's shot (equation (15.3) of `sdim/tableau/MAGIC.md`) to row `shot`.

    tlist[:nt] are the chain positions that the fired faults touched and tval their summed chain
    rows. chain is the tuple (lam, ch_end, run_of, run_start, run_end, sign_prefix, net_runs,
    run_live, run_phase, img_ptr, img_tgt, img_val, kap_ptr, kap_col, kap_val) of
    `sdim.magic._chain_arrays`, one argument because Python compiles a call with more than 30
    arguments in a form that numba cannot inline. `_chain_terms` turns the totals into terms
    (run, W, A). For each term, in that order, the
    function first draws the coin u_k of each gauge column k of the run's row kappa' (the gauge
    row in the coordinates of section 15.4) that the shot has not drawn yet (ustamp[k] != shot),
    uniform on Z_q from the random state (s0, s1, s2, s3) by the coefficient draw of the walk,
    and marks it drawn. The coefficient of the term is lam W A (A / 2 + b + kappa' . u), and the
    term is that coefficient times the run's row img. Every product of two residues is below
    2**62 and is reduced before the next one. Returns the random state. `_sample_chunks_magic`
    and the test hook `_forced_shot` both call it; the second stamps every column with the shot
    first, so it draws nothing and reads the coins it is given.
    """
    if d == 2:
        return _rotate_qubit(det, obs, shot, nd, tlist, nt, tval, chain, term_run, term_w, term_a, uval, ustamp,
                             s0, s1, s2, s3)
    (lam, ch_end, run_of, run_start, run_end, sign_prefix, net_runs, run_live, run_phase, img_ptr, img_tgt, img_val,
     kap_ptr, kap_col, kap_val) = chain
    d_u = np.uint64(d)
    low32 = np.uint64(0xFFFFFFFF)
    n_terms = _chain_terms(tlist, nt, tval, d, ch_end, run_of, run_start, run_end, sign_prefix, net_runs, run_live,
                           term_run, term_w, term_a)
    for i in range(n_terms):
        r = term_run[i]
        tg = term_a[i]
        for e in range(kap_ptr[r], kap_ptr[r + 1]):
            k = kap_col[e]
            if ustamp[k] != shot:
                ustamp[k] = shot
                while True:
                    rnd, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                    prod = (rnd >> np.uint64(32)) * d_u
                    if (prod & low32) >= thresh:
                        break
                uval[k] = np.int64(prod >> np.uint64(32))
        acc = (tg * inv2) % d + run_phase[r]
        if acc >= d:
            acc -= d
        for e in range(kap_ptr[r], kap_ptr[r + 1]):
            acc += (kap_val[e] * uval[kap_col[e]]) % d
            if acc >= d:
                acc -= d
        c = (((((lam * term_w[i]) % d) * tg) % d) * acc) % d
        if c == 0:
            continue
        for e in range(img_ptr[r], img_ptr[r + 1]):
            t = img_tgt[e]
            inc = (c * img_val[e]) % d
            if t < nd:
                y = np.int64(det[shot, t]) + inc
                det[shot, t] = y - d if y >= d else y
            else:
                y = np.int64(obs[shot, t - nd]) + inc
                obs[shot, t - nd] = y - d if y >= d else y
    return s0, s1, s2, s3


@_kernel
def _forced_shot(det, obs, rows, coefs, row_ptr, row_tgt, row_val, n_real, d, inv2, lam, ch_end, run_of, run_start,
                 run_end, sign_prefix, net_runs, run_live, run_phase, img_ptr, img_tgt, img_val, kap_ptr, kap_col,
                 kap_val, uval):
    """
    The value of one shot of `sdim.magic.MagicSampler` in which the given faults fire and the coins are uval, for tests.

    Adds coefs[i] times row rows[i] of the sampler's fault table (targets, then n_real + chain
    position) to row 0 of det and obs and to the chain totals, as a firing in
    `_sample_chunks_magic` does, then adds the rotation term with `_rotate`, the function the
    walk calls, with every coin marked as drawn so that it reads uval. Returns the runs of the
    terms, whose rows kappa' name the coins that the shot reads. It is in this module, next to
    `_rotate`, because numba checks a cached kernel against the file that defines it, and a copy
    of `_rotate` inlined in a kernel of another file would outlive a change to this one.
    """
    nd = det.shape[1]
    n_ax = ch_end.shape[0]
    n_runs = run_start.shape[0]
    tval = np.zeros(n_ax, dtype=np.int64)
    seen = np.zeros(n_ax, dtype=np.bool_)
    tlist = np.empty(n_ax, dtype=np.int64)
    nt = 0
    for i in range(rows.shape[0]):
        a = coefs[i] % d
        if a == 0:
            continue
        for e in range(row_ptr[rows[i]], row_ptr[rows[i] + 1]):
            t = row_tgt[e]
            inc = (a * row_val[e]) % d
            if t < nd:
                det[0, t] = (det[0, t] + inc) % d
            elif t < n_real:
                obs[0, t - nd] = (obs[0, t - nd] + inc) % d
            else:
                g = t - n_real
                if not seen[g]:
                    seen[g] = True
                    tlist[nt] = g
                    nt += 1
                tval[g] = (tval[g] + inc) % d
    term_run = np.empty(2 * n_ax + n_runs + 1, dtype=np.int64)
    term_w = np.empty_like(term_run)
    term_a = np.empty_like(term_run)
    zero = np.uint64(0)
    chain = (lam, ch_end, run_of, run_start, run_end, sign_prefix, net_runs, run_live, run_phase, img_ptr, img_tgt,
             img_val, kap_ptr, kap_col, kap_val)
    _rotate(det, obs, 0, nd, d, zero, inv2, tlist, nt, tval, chain, term_run, term_w, term_a, uval,
            np.zeros(uval.shape[0], dtype=np.int64), zero, zero, zero, zero)
    n_terms = _chain_terms(tlist, nt, tval, d, ch_end, run_of, run_start, run_end, sign_prefix, net_runs, run_live,
                           term_run, term_w, term_a)
    return term_run[:n_terms].copy()


@_kernel(nogil=True)
def _hypothesis_terms(hyp_ptr, hyp_row, hyp_coef, row_ptr, row_tgt, row_val, n_real, d, ch_end, run_of, run_start,
                      run_end, sign_prefix, net_runs, run_live):
    """
    The terms of every shot of a batch of fault sets in chain form, for `sdim.magic`'s exact law and correction.

    Shot s fires the rows hyp_row[hyp_ptr[s]:hyp_ptr[s + 1]] with the coefficients hyp_coef.
    The entries of a row with a target below n_real are ignored here, and an entry on
    n_real + p adds to the chain total of chain position p. The terms of each shot come from
    `_chain_terms`, the function the sampler calls, so the law, the correction and the sampler
    read the same terms.

    Returns:
        tuple: (term_ptr, term_run, term_w, term_a): the terms of shot s are term_ptr[s] to
            term_ptr[s + 1] of the other three arrays.
    """
    shots = hyp_ptr.shape[0] - 1
    n_ax = ch_end.shape[0]
    n_runs = run_start.shape[0]
    tval = np.zeros(n_ax, dtype=np.int64)
    tstamp = np.full(n_ax, -1, dtype=np.int64)
    tlist = np.empty(n_ax, dtype=np.int64)
    scratch_run = np.empty(2 * n_ax + n_runs + 1, dtype=np.int64)
    scratch_w = np.empty_like(scratch_run)
    scratch_a = np.empty_like(scratch_run)
    term_ptr = np.zeros(shots + 1, dtype=np.int64)
    out_run = np.empty(64, dtype=np.int64)
    out_w = np.empty(64, dtype=np.int64)
    out_a = np.empty(64, dtype=np.int64)
    n_out = 0
    for shot in range(shots):
        nt = 0
        for k in range(hyp_ptr[shot], hyp_ptr[shot + 1]):
            c = hyp_coef[k] % d
            if c == 0:
                continue
            r = hyp_row[k]
            for e in range(row_ptr[r], row_ptr[r + 1]):
                t = row_tgt[e]
                if t < n_real:
                    continue
                g = t - n_real
                inc = (c * row_val[e]) % d
                if tstamp[g] != shot:
                    tstamp[g] = shot
                    tval[g] = inc
                    tlist[nt] = g
                    nt += 1
                else:
                    y = tval[g] + inc
                    tval[g] = y - d if y >= d else y
        n_terms = _chain_terms(tlist, nt, tval, d, ch_end, run_of, run_start, run_end, sign_prefix, net_runs,
                               run_live, scratch_run, scratch_w, scratch_a)
        if n_out + n_terms > out_run.shape[0]:
            size = max(2 * out_run.shape[0], n_out + n_terms)
            grown = np.empty(size, dtype=np.int64)
            grown[:n_out] = out_run[:n_out]
            out_run = grown
            grown = np.empty(size, dtype=np.int64)
            grown[:n_out] = out_w[:n_out]
            out_w = grown
            grown = np.empty(size, dtype=np.int64)
            grown[:n_out] = out_a[:n_out]
            out_a = grown
        for i in range(n_terms):
            out_run[n_out] = scratch_run[i]
            out_w[n_out] = scratch_w[i]
            out_a[n_out] = scratch_a[i]
            n_out += 1
        term_ptr[shot + 1] = n_out
    return term_ptr, out_run[:n_out].copy(), out_w[:n_out].copy(), out_a[:n_out].copy()


@_kernel(nogil=True)
def _hypothesis_flip_terms(term_ptr, term_run, term_w, term_a, kap_ptr, kap_col):
    """
    The terms of `_hypothesis_terms` at q = 2, with the solve of `_odd_term_flips` as extra terms.

    The odd terms of shot s (W odd) go to `_odd_term_flips`, and each term it returns gets one more
    term (run, 2, 1) at the end of the shot's terms: a rotation S_Q(2) = Q, which flips img and has
    no coin (Theorem 19.1 of `sdim/tableau/MAGIC.md`). So the law, the correction and the sampler
    read the same offset.

    Returns:
        tuple: (term_ptr, term_run, term_w, term_a) of the extended terms.
    """
    shots = term_ptr.shape[0] - 1
    n = term_ptr[shots]
    out_ptr = np.zeros(shots + 1, dtype=np.int64)
    out_run = np.empty(2 * n + 1, dtype=np.int64)
    out_w = np.empty(2 * n + 1, dtype=np.int64)
    out_a = np.empty(2 * n + 1, dtype=np.int64)
    odd = np.empty(n + 1, dtype=np.int64)
    k = 0
    for shot in range(shots):
        n_odd = np.int64(0)
        for i in range(term_ptr[shot], term_ptr[shot + 1]):
            out_run[k] = term_run[i]
            out_w[k] = term_w[i]
            out_a[k] = term_a[i]
            k += 1
            if term_w[i] & 1:
                odd[n_odd] = term_run[i]
                n_odd += 1
        if n_odd >= 2:
            flips = _odd_term_flips(odd, n_odd, kap_ptr, kap_col)
            for i in range(n_odd):
                if flips[i]:
                    out_run[k] = odd[i]
                    out_w[k] = 2
                    out_a[k] = 1
                    k += 1
        out_ptr[shot + 1] = k
    return out_ptr, out_run[:k].copy(), out_w[:k].copy(), out_a[:k].copy()


@njit(inline="always")
def _sparse_start(nd, n_rows, capacity, value_like, acc, marks, dirty):
    """
    Sets up a call of a sparse variant of the walk (see `_walk_kernel`).

    Returns the radix sort's digit counts and number of byte passes for
    detectors below nd, the per-row counts of non-zero detectors, and the
    index and value buffers. Clears acc and marks when the previous call
    stopped in the middle (dirty[0] set) and sets dirty[0].
    """
    digit_count = np.zeros(257, dtype=np.int64)
    passes = 1
    while passes < 8 and (nd - 1) >> (8 * passes) > 0:
        passes += 1
    nz_counts = np.zeros(n_rows, dtype=np.int64)
    di = np.empty(max(capacity, 1024), dtype=np.int64)
    dv = np.empty(max(capacity, 1024), dtype=value_like.dtype)
    if dirty[0] != 0:
        acc[:] = 0
        marks[:] = 0
    dirty[0] = 1
    return digit_count, passes, nz_counts, di, dv


def _walk_kernel(name: str, record: bool = False, sparse: bool = False, axes: bool = False, bit_rows: bool = False,
                 kept: bool = False):
    """
    Builds one variant of the sampling walk, the kernel behind every sampler of the package.

    The variants are `_sample_chunks` (no flag), which fills dense rows;
    `_sample_chunks_fired` (`record`), which also lists the mechanisms that
    fire; `_sample_chunks_sparse` (`sparse`) and `_sample_chunks_sparse_fired`
    (both), which write sparse detector rows; and `_sample_chunks_magic`
    (`axes`), the walk of `sdim.magic.MagicSampler`; and `_sample_chunks_bits`
    (`bit_rows`), which fills bit-packed rows at q = 2. All of them come from the
    one source below, so they read the same random numbers in the same order
    and give the same rows, and a change to the walk reaches all of them. The
    flags are constants of each variant, and numba removes the code of the
    other variants before it compiles one, so each pays only for its own
    features and `_sample_chunks` compiles to the bare walk. A branch on a
    flag tests the flag itself (`if record:`, `if record or sparse:`), which
    numba can resolve; `if not record:` would be compiled as a test.

    The variants differ in what they do with an entry of a firing mechanism
    and at the end of a shot, not in a function passed in: numba compiles a
    call to a function value as an indirect call, and a kernel that holds a
    compiled function as a closure value is not found in numba's cache by a
    new process. Each variant has its own name, which keeps numba's cache
    files of the variants apart, and the whole walk is in this module, whose
    changes are what invalidates those files.

    The magic walk has no sparse rows, so `axes` with `sparse` raises ValueError, and `bit_rows`
    goes with no other flag. `axes` with `record` is `_sample_chunks_magic_fired`, the walk of
    `sdim.magic.MagicSampler` that also lists the mechanisms that fire: it draws the stream of
    `_sample_chunks_magic` and writes the same rows. It also lists the coins that `_rotate` drew
    in each shot (gauge column and value, in the order of the draws) and returns them after the
    fired lists. `kept` goes with `axes` alone. It is `_sample_chunks_magic_kept`, which marks the shots
    a post-selection keeps and draws no more than the coins of a shot that its faults alone reject.
    """
    if axes and sparse:
        raise ValueError(f"{name}: the walk with axes has no sparse rows")
    if bit_rows and (record or sparse or axes):
        raise ValueError(f"{name}: the bit-packed walk has no other variant")
    if kept and (record or not axes):
        raise ValueError(f"{name}: the walk of the kept shots needs axes and lists nothing")

    def kernel(c_lo, c_hi, det, obs, chunk, states, bin_ptr, bin_pmax, bin_log_keep, info, info_p, always_off,
               pack, d, thresh, nprime, tab_info, tab_keep, tab_alias, tab_coef, *extra):
        """
        Samples blocks c_lo .. c_hi - 1. Block c is rows c * chunk onwards, drawn from the xoshiro256** state states[c].

        See `DetectorErrorModel.sample`. A block only uses its own random state and
        only writes its own rows, so blocks can run on any thread in any order.

        The mechanisms of bin b (info[bin_ptr[b]:bin_ptr[b + 1]]) are n_b coins
        per shot, n_b * shots coins in a block. Each is a candidate with
        probability pmax = bin_pmax[b], and the number of misses before the next
        candidate is geometric, floor(log(u) / log(1 - pmax)), so the loop jumps
        from one candidate to the next. A candidate mechanism with probability
        pi < pmax fires with probability pi / pmax, so overall it fires with
        probability pi, independently of every other coin. nxt[b] holds the next
        candidate of bin b, so each shot's row is finished before the next. The
        mechanisms at always_off fire in every shot. info_p is info viewed as
        float64, so info_p[k, 1] is the probability of the k-th binned mechanism.

        Each shot only visits the bins with a candidate in it: row s of the
        bitmap `active` (n_words 64-bit words) marks the bins whose next candidate
        falls in shot s, and a bin is marked in the row of its next candidate's
        shot when it is done with the current one. Reading a row clears it. A
        block thus costs one skip per bin, one pass over n_bins / 64 words per
        shot, and the work of its candidates, not shots * bins.

        Within a shot the always-on mechanisms come first, then the bins visited
        in increasing order. Each candidate draws its thinning coin (when
        pi < pmax), then the skip to the next candidate, then the rest of its
        draws if it fires. Bins with no candidate in a shot draw nothing in it,
        so the random stream is the same as visiting every bin in every shot.

        A firing mechanism adds sum_j a_j * generator_j, with each a_j uniform on
        Z_q. The skip reads only the top 53 bits of its draw r (`_open_unit`), so
        the low _SKIP_FREE_BITS = 11 bits of r are uniform and independent of the
        skip, of the coin and of every other draw: at q = 2 they are the first 11
        coefficients of a binned mechanism, a_j = bit j of r, with no further
        draw. Every other coefficient comes from Lemire's method on 32-bit
        halves of draws, the top half of a draw then its low half (independent
        uniform 32-bit numbers), each mechanism starting with a new draw:
        (x * q) >> 32 is uniform once halves x whose product's low half falls
        below thresh = 2**32 mod q are rejected. For odd q, nprime is -q^-1 mod 2**32 and a * v mod q is a
        Montgomery product with R = 2**32 (the packed value is v * R mod q); for
        even q, nprime is 0 and the product uses %. With q < 2**31 every
        intermediate value stays below 2**64.

        Earlier versions drew a firing candidate's coefficients before its skip,
        each by Lemire's method on the top half of a new draw. In both streams
        the coin, the skip and the coefficients of a candidate are functions of
        disjoint sets of independent uniform bits, each coefficient is uniform
        on Z_q (Lemire's rejection is exact on any uniform 32-bit numbers), and
        where the next candidate falls depends only on the skip, so both streams
        sample the same law of rows; only the seeded rows differ.
        Shots still come in blocks of 256 with their own SplitMix64 states, so
        rows do not depend on how shots are split across calls or threads.

        A firing table mechanism (a block that starts with -(t + 1)) adds
        sum_j c_j * generator_j, with (c_j) one row of table t. A table of one
        row draws nothing. Otherwise the row comes from the table's alias table
        in two draws: a slot i uniform among the rows by Lemire's method, as
        above with the number of rows for q, then row i when the next 64-bit
        draw is below tab_keep of the slot and row tab_alias of the slot
        otherwise. The coefficients are plain residues and the packed values
        are the same as for the other mechanisms, so the products are the same
        Montgomery products. A generator whose coefficient is 0 is skipped. The
        cost of a firing is its entries, whatever the number of rows.

        det and obs may have any integer dtype that holds q - 1. Each entry is
        read into an int64, the residue added there and reduced below q, and the
        result stored back, so a narrow dtype gives the same values as int64.

        The arguments after tab_coef (`extra`) depend on the variant (see
        `_walk_kernel`):

        - `_sample_chunks`: none.
        - `_sample_chunks_fired`: (info_mech, always_mech), the indices into
          `dem.mechanisms` of the k-th binned and the i-th always-on
          mechanism. A firing appends the mechanism's index to one buffer and,
          to another, the coefficient a_j of every generator (zeros included),
          or the row drawn for a table mechanism. The buffers double when they
          are full, so the memory follows what fired. Within a shot the
          mechanisms come in firing order (always-on first, then bin by bin),
          not in index order. `_fired_in_index_order` sorts them.
        - `_sample_chunks_sparse` and `_sample_chunks_sparse_fired`: det is
          (acc, marks, touched, spare) and extra is (info_mech, always_mech,
          dirty, capacity). The fired lists are recorded
          only by the second, and come back empty from the first. The
          detectors of a shot add up in acc, a scratch row of nd entries in
          the narrowest dtype that holds q - 1, which belongs to the calling
          thread and is reused from call to call. Bit t of the bitmap `marks`
          (one bit per detector) says whether detector t was touched in the
          current shot. Every addition appends t to `touched` and moves the end
          of the list on only when the mark was not set, so the first addition
          of a detector lists it once, without a branch. At the end of a shot
          the touched detectors are sorted (`_sort_touched`, which costs the
          smaller of t + 256 steps per byte of nd - 1 and nd / 64 + t, for t
          touched), those that are not 0 are appended to the output buffers,
          and their acc entries and marks are set back to 0 through the same
          list. So a shot costs its firings, plus the sort, and never reads or
          writes all nd detectors, and acc and marks are all 0 between shots.
          dirty[0] is 1 while a call runs: a call that finds it set (the
          previous one stopped in the middle, which only a kernel run without
          the JIT can do) clears acc and marks first. The narrow acc and the
          bitmap keep the scratch row about as small as a dense uint8 row, so
          it stays in the cache. The observables are few and are written into
          the dense rows of obs. The output buffers start with room for
          `capacity` non-zero detectors and double when they are full, so their
          memory follows the number of non-zero detectors. The values have the
          dtype of `obs`. The detector arrays come back as the used part
          of the buffers, without a copy.
        - `_sample_chunks_bits`: (nd,), the number of detectors. q is 2, and
          det and obs are uint8 rows in the format of stim's bit_packed=True:
          target t is bit t % 8 of byte t // 8, and adding 1 flips it.
        - `_sample_chunks_magic_fired`: the arguments of `_sample_chunks_magic`
          followed by (info_mech, always_mech), as `_sample_chunks_fired` takes them.
          It returns what `_sample_chunks_fired` returns.
        - `_sample_chunks_magic_kept`: the arguments of `_sample_chunks_magic` followed by
          (weight, moving, keep): an int64 per detector, 1 for a masked one that no axis touches,
          2**32 for another masked one and 0 for the rest, the masked detectors that an axis touches,
          and a uint8 array that gets 1 for each shot in which every masked detector is 0. The rows
          of the other shots are not finished.
        - `_sample_chunks_magic`: (n_real, inv2, lam, ch_end, run_of,
          run_start, run_end, sign_prefix, net_runs, run_live, run_phase,
          img_ptr, img_tgt, img_val, kap_ptr, kap_col, kap_val, n_cols), the
          axes of a magic model in chain form as `sdim.magic._sampler_arrays`
          packs them (section 15 of `sdim/tableau/MAGIC.md`). The packed
          entries have targets 0 .. n_real - 1 (detectors, then observables)
          and n_real + a for the chain position a. A fired entry on a chain
          position is added to the shot's chain total, kept in tval for the
          positions in tlist[:na]. A stamp per position (the shot it was last
          touched in) tells a first touch from a later one, so nothing is
          cleared between shots. When the walk of a shot ends with positions
          touched, `_rotate` turns the chain totals into terms, draws the
          coins u_k of the gauge columns that the terms read and adds the
          rotation term. A shot whose terms are empty draws nothing more, so on
          a model in which no fault rotates a live axis the stream, and every
          row, is the one of `_sample_chunks`.

        The firing code is written out in this one function instead of calling a
        helper, which would cost reference-count updates on every array per firing.

        Returns:
            None for `_sample_chunks` and `_sample_chunks_magic`. For
            `_sample_chunks_fired`, (counts, mechanism_index, coefficients),
            int64 arrays: the number of fired mechanisms of each row from block
            c_lo on, their indices, and their coefficients, shot after shot.
            For the sparse variants, (counts, detector_index, value,
            fired_counts, mechanism_index, coefficients): the number of
            non-zero detectors of each row from block c_lo on, their indices
            (int64, increasing in a row) and values, then the fired lists of
            the same rows as `_sample_chunks_fired` returns them. For
            `_sample_chunks_magic_fired`, the three arrays of
            `_sample_chunks_fired`, then (coin_counts, coin_column, coin_value):
            the number of coins each row drew and their gauge columns and
            values, shot after shot, each shot's coins in the order of the draws.
        """
        shots = obs.shape[0]
        if sparse:
            acc, marks, touched, spare = det
            nd = acc.shape[0]
            info_mech, always_mech, dirty, capacity = extra
        elif bit_rows:
            nd = extra[0]
        else:
            nd = det.shape[1]
            if record:
                if axes:
                    info_mech = extra[18]
                    always_mech = extra[19]
                else:
                    info_mech, always_mech = extra
        if axes:
            (n_real, inv2, lam, ch_end, run_of, run_start, run_end, sign_prefix, net_runs, run_live, run_phase,
             img_ptr, img_tgt, img_val, kap_ptr, kap_col, kap_val, n_cols) = extra[:18]
        if kept:
            weight, moving, keep = extra[18:]
        n_bins = bin_pmax.shape[0]
        n_always = always_off.shape[0]
        d_u = np.uint64(d)
        low32 = np.uint64(0xFFFFFFFF)
        nxt = np.empty(n_bins, dtype=np.int64)
        n_words = (n_bins + 63) // 64
        active = np.zeros(chunk * n_words, dtype=np.uint64)
        one = np.uint64(1)
        if record or sparse:
            row0 = c_lo * chunk
            n_rows = max(min(shots, c_hi * chunk) - row0, 0)
            counts = np.zeros(n_rows, dtype=np.int64)
            fm = np.empty(1024, dtype=np.int64)
            fc = np.empty(1024, dtype=np.int64)
            nf = 0
            nc = 0
            mi = np.int64(0)
        if sparse:
            digit_count, passes, nz_counts, di, dv = _sparse_start(nd, n_rows, capacity, obs, acc, marks, dirty)
            nz = 0
        if axes:
            chain = (lam, ch_end, run_of, run_start, run_end, sign_prefix, net_runs, run_live, run_phase, img_ptr,
                     img_tgt, img_val, kap_ptr, kap_col, kap_val)
            n_ax = ch_end.shape[0]
            term_run = np.empty(2 * n_ax + run_start.shape[0] + 1, dtype=np.int64)
            term_w = np.empty_like(term_run)
            term_a = np.empty_like(term_run)
            tval = np.zeros(n_ax, dtype=np.int64)
            tstamp = np.full(n_ax, -1, dtype=np.int64)
            tlist = np.empty(n_ax, dtype=np.int64)
            uval = np.zeros(n_cols, dtype=np.int64)
            ustamp = np.full(n_cols, -1, dtype=np.int64)
            if record:
                # The coins of each shot, in the order `_rotate` drew them: their count per shot,
                # their gauge columns and their values.
                coin_counts = np.zeros(n_rows, dtype=np.int64)
                cstamp = np.full(n_cols, -1, dtype=np.int64)
                ccol = np.empty(64, dtype=np.int64)
                cval = np.empty(64, dtype=np.int64)
                ncoin = 0
        for c in range(c_lo, c_hi):
            s0 = states[c, 0]
            s1 = states[c, 1]
            s2 = states[c, 2]
            s3 = states[c, 3]
            lo = c * chunk
            n_shots = min(chunk, shots - lo)
            for b in range(n_bins):
                total = (bin_ptr[b + 1] - bin_ptr[b]) * n_shots
                r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                skip = _skip_unit(_open_unit(r), bin_log_keep[b], total)
                # For tiny pi the skip can exceed int64; anything past the end just means "done".
                nxt[b] = np.int64(skip) if skip < total else total
                if nxt[b] < total:
                    i = (nxt[b] // (bin_ptr[b + 1] - bin_ptr[b])) * n_words + (b >> 6)
                    active[i] |= one << np.uint64(b & 63)
            for s in range(n_shots):
                shot = lo + s
                row = s * n_words
                word = -1         # the bins of this shot still to visit: the bits of `bits`, then words word + 1 ..
                bits = np.uint64(0)
                ia = 0            # next always-on mechanism
                in_bin = False    # inside bin b: first mechanism, size, coins in the block, end of this shot's coins,
                b = 0             # largest probability, next candidate
                first = 0
                n_b = 0
                total = 0
                end = 0
                pmax = 0.0
                pos = 0
                rs = np.uint64(0)  # the skip draw that followed the firing candidate (see the docstring)
                has_rs = False
                if record:
                    nf0 = nf
                if sparse:
                    nt = 0        # detectors touched in this shot
                if axes:
                    na = 0        # axes touched in this shot
                if kept:
                    # The non-zero masked detectors: those no axis touches count 1 each, the others 2**32.
                    nonzero = np.int64(0)
                while True:
                    # The block of the next mechanism that fires, or -1 when the shot is done.
                    off = -1
                    has_rs = False
                    if ia < n_always:
                        off = always_off[ia]
                        if record:
                            mi = always_mech[ia]
                        ia += 1
                    else:
                        while True:
                            if in_bin and pos < end:
                                k = first + pos - (end - n_b)
                                pm = info_p[k, 1]
                                fires = True
                                if pm < pmax:
                                    r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                                    fires = _open_unit(r) * pmax < pm
                                r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                                skip = _skip_unit(_open_unit(r), bin_log_keep[b], total - 1 - pos)
                                if skip >= total - 1 - pos:
                                    pos = total
                                else:
                                    pos += 1 + np.int64(skip)
                                if not fires:
                                    continue
                                rs = r
                                has_rs = True
                                off = info[k, 0]
                                if record:
                                    mi = info_mech[k]
                                break
                            if in_bin:
                                in_bin = False
                                nxt[b] = pos
                                if pos < total:
                                    # pos >= end: the next candidate is in a later shot of the block.
                                    i = (pos // n_b) * n_words + (b >> 6)
                                    active[i] |= one << np.uint64(b & 63)
                            while bits == 0 and word + 1 < n_words:
                                word += 1
                                bits = active[row + word]
                                active[row + word] = 0
                            if bits == 0:
                                break
                            low = bits & (~bits + one)
                            bits ^= low
                            b = word * 64 + _LOW_BIT[np.int64((low * np.uint64(0x07EDD5E59A4E28C2)) >> np.uint64(58))]
                            in_bin = True
                            first = bin_ptr[b]
                            n_b = bin_ptr[b + 1] - first
                            total = n_b * n_shots
                            end = (s + 1) * n_b
                            pmax = bin_pmax[b]
                            pos = nxt[b]
                        if off < 0:
                            break
                    if record:
                        if nf == fm.shape[0]:
                            grown = np.empty(2 * nf, dtype=np.int64)
                            grown[:nf] = fm
                            fm = grown
                        fm[nf] = mi
                        nf += 1
                    # Fire the mechanism at `off`.
                    n_gen = np.int64(pack[off])
                    kk = off + 1
                    coef = -1     # the next coefficient of the row of a table mechanism, -1 for a subgroup mechanism
                    if n_gen < 0:
                        tb = -n_gen - 1
                        alt = np.int64(0)
                        n_alt = tab_info[tb, 1]
                        if n_alt > 1:
                            while True:
                                r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                                prod = (r >> np.uint64(32)) * np.uint64(n_alt)
                                if (prod & low32) >= np.uint64(tab_info[tb, 4]):
                                    break
                            alt = np.int64(prod >> np.uint64(32))
                            r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                            if r >= tab_keep[tab_info[tb, 0] + alt]:
                                alt = tab_alias[tab_info[tb, 0] + alt]
                        n_gen = tab_info[tb, 3]
                        coef = tab_info[tb, 2] + alt * n_gen
                    if record:
                        if nc + n_gen + 1 > fc.shape[0]:
                            grown = np.empty(2 * (nc + n_gen + 1), dtype=np.int64)
                            grown[:nc] = fc[:nc]
                            fc = grown
                        if coef >= 0:
                            fc[nc] = alt
                            nc += 1
                    has_low = False
                    low = np.uint64(0)
                    for gi in range(n_gen):
                        n_ent = np.int64(pack[kk])
                        kk += 1
                        if coef < 0:
                            if d == 2 and has_rs and gi < _SKIP_FREE_BITS:
                                a = (rs >> np.uint64(gi)) & one
                            else:
                                while True:
                                    if has_low:
                                        x = low
                                        has_low = False
                                    else:
                                        r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                                        x = r >> np.uint64(32)
                                        low = r & low32
                                        has_low = True
                                    prod = x * d_u
                                    if (prod & low32) >= thresh:
                                        break
                                a = prod >> np.uint64(32)
                            if record:
                                fc[nc] = np.int64(a)
                                nc += 1
                        else:
                            a = tab_coef[coef]
                            coef += 1
                        if a == 0:
                            kk += 2 * n_ent
                            continue
                        for _ in range(n_ent):
                            t = np.int64(pack[kk])
                            if nprime != 0:
                                prod = a * np.uint64(pack[kk + 1])
                                q = ((prod & low32) * nprime) & low32
                                x = (prod + q * d_u) >> np.uint64(32)
                                inc = np.int64(x - d_u if x >= d_u else x)
                            else:
                                inc = (np.int64(a) * np.int64(pack[kk + 1])) % d
                            if t < nd:
                                if sparse:
                                    w = t >> 6
                                    m = marks[w]
                                    touched[nt] = t
                                    nt += 1 - np.int64((m >> np.uint64(t & 63)) & one)
                                    marks[w] = m | (one << np.uint64(t & 63))
                                    y = np.int64(acc[t]) + inc
                                    acc[t] = y - d if y >= d else y
                                elif bit_rows:
                                    det[shot, t >> 3] ^= np.uint8(inc << (t & 7))
                                else:
                                    y = np.int64(det[shot, t]) + inc
                                    if kept:
                                        y = y - d if y >= d else y
                                        nonzero += weight[t] * (np.int64(y != 0) - np.int64(det[shot, t] != 0))
                                        det[shot, t] = y
                                    else:
                                        det[shot, t] = y - d if y >= d else y
                            elif axes and t >= n_real:
                                g = t - n_real
                                if tstamp[g] != shot:
                                    tstamp[g] = shot
                                    tval[g] = inc
                                    tlist[na] = g
                                    na += 1
                                else:
                                    y = tval[g] + inc
                                    tval[g] = y - d if y >= d else y
                            elif bit_rows:
                                obs[shot, (t - nd) >> 3] ^= np.uint8(inc << ((t - nd) & 7))
                            else:
                                y = np.int64(obs[shot, t - nd]) + inc
                                obs[shot, t - nd] = y - d if y >= d else y
                            kk += 2
                if record:
                    counts[shot - row0] = nf - nf0
                if sparse:
                    # The touched detectors in increasing order; those that are not 0 go to the buffers
                    # (doubled when full), and acc and marks are set back to 0. This stays in the kernel:
                    # a helper that returns the buffers costs a reference count per shot.
                    _sort_touched(touched, nt, spare, digit_count, passes, marks)
                    if nz + nt > di.shape[0]:
                        size = 2 * (nz + nt)
                        grown = np.empty(size, dtype=np.int64)
                        grown[:nz] = di[:nz]
                        di = grown
                        grown_v = np.empty(size, dtype=dv.dtype)
                        grown_v[:nz] = dv[:nz]
                        dv = grown_v
                    nz0 = nz
                    for i in range(nt):
                        t = touched[i]
                        marks[t >> 6] = 0
                        v = acc[t]
                        if v != 0:
                            acc[t] = 0
                            di[nz] = t
                            dv[nz] = v
                            nz += 1
                    nz_counts[shot - row0] = nz - nz0
                if kept:
                    # No axis touches the detectors of weight 1, so their values are final here.
                    stays = nonzero == 0
                    if (nonzero & np.int64(0xFFFFFFFF)) != 0 and na != 0:
                        s0, s1, s2, s3 = _skip_coins(shot, d, thresh, tlist, na, tval, chain, term_run, term_w,
                                                     term_a, ustamp, s0, s1, s2, s3)
                        na = 0
                    if na != 0:
                        stays = True
                if axes:
                    if na != 0:
                        s0, s1, s2, s3 = _rotate(det, obs, shot, nd, d, thresh, inv2, tlist, na, tval, chain,
                                                 term_run, term_w, term_a, uval, ustamp, s0, s1, s2, s3)
                        if record:
                            # _rotate drew a coin for each column of each term's kappa' that the shot had
                            # not drawn, term by term. The terms are a function of the sorted totals, so
                            # computing them again lists the same columns in the same order.
                            n_terms = _chain_terms(tlist, na, tval, d, ch_end, run_of, run_start, run_end,
                                                   sign_prefix, net_runs, run_live, term_run, term_w, term_a)
                            nc0 = ncoin
                            for i in range(n_terms):
                                r = term_run[i]
                                for e in range(kap_ptr[r], kap_ptr[r + 1]):
                                    k = kap_col[e]
                                    if cstamp[k] != shot:
                                        cstamp[k] = shot
                                        if ncoin == ccol.shape[0]:
                                            grown = np.empty(2 * ncoin, dtype=np.int64)
                                            grown[:ncoin] = ccol
                                            ccol = grown
                                            grown = np.empty(2 * ncoin, dtype=np.int64)
                                            grown[:ncoin] = cval
                                            cval = grown
                                        ccol[ncoin] = k
                                        cval[ncoin] = uval[k]
                                        ncoin += 1
                            coin_counts[shot - row0] = ncoin - nc0
                if kept:
                    if na != 0:
                        for t in moving:
                            if det[shot, t] != 0:
                                stays = False
                                break
                    keep[shot] = stays
        if sparse:
            dirty[0] = 0
            return nz_counts, di[:nz], dv[:nz], counts, fm[:nf].copy(), fc[:nc].copy()
        if record:
            if axes:
                return counts, fm[:nf].copy(), fc[:nc].copy(), coin_counts, ccol[:ncoin].copy(), cval[:ncoin].copy()
            return counts, fm[:nf].copy(), fc[:nc].copy()

    kernel.__name__ = kernel.__qualname__ = name
    return _kernel(nogil=True)(kernel)


_sample_chunks = _walk_kernel("_sample_chunks")
_sample_chunks_fired = _walk_kernel("_sample_chunks_fired", record=True)
_sample_chunks_sparse = _walk_kernel("_sample_chunks_sparse", sparse=True)
_sample_chunks_sparse_fired = _walk_kernel("_sample_chunks_sparse_fired", record=True, sparse=True)
_sample_chunks_magic = _walk_kernel("_sample_chunks_magic", axes=True)
_sample_chunks_magic_fired = _walk_kernel("_sample_chunks_magic_fired", record=True, axes=True)
_sample_chunks_magic_kept = _walk_kernel("_sample_chunks_magic_kept", axes=True, kept=True)
_sample_chunks_bits = _walk_kernel("_sample_chunks_bits", bit_rows=True)


@_kernel(nogil=True)
def _fired_in_index_order(counts, mechanism_index, coefficients, num_coefficients):
    """
    Sorts the fired mechanisms of every shot by index, in place, and moves their coefficients with them.

    counts[s] mechanisms of shot s follow those of shot s - 1 in
    mechanism_index, and mechanism m owns num_coefficients[m] numbers of
    `coefficients`, in the same order. A shot whose list is already
    increasing is left alone. Any other is sorted: k log k steps for a
    shot of k mechanisms, plus one move per coefficient. The scratch
    arrays are as large as the largest shot.
    """
    most = 0
    widest = 0
    e = 0
    for s in range(counts.shape[0]):
        width = 0
        for i in range(e, e + counts[s]):
            width += num_coefficients[mechanism_index[i]]
        most = max(most, counts[s])
        widest = max(widest, width)
        e += counts[s]
    mech = np.empty(most, dtype=np.int64)
    start = np.empty(most, dtype=np.int64)
    coef = np.empty(widest, dtype=np.int64)
    e = 0
    c = 0
    for s in range(counts.shape[0]):
        n = counts[s]
        width = 0
        in_order = True
        for i in range(n):
            m = mechanism_index[e + i]
            mech[i] = m
            start[i] = width
            width += num_coefficients[m]
            if i > 0 and m < mech[i - 1]:
                in_order = False
        if not in_order:
            coef[:width] = coefficients[c:c + width]
            by_index = np.argsort(mech[:n], kind="mergesort")
            w = c
            for i in range(n):
                j = by_index[i]
                m = mech[j]
                mechanism_index[e + i] = m
                for t in range(start[j], start[j] + num_coefficients[m]):
                    coefficients[w] = coef[t]
                    w += 1
        e += n
        c += width


@_kernel(nogil=True)
def _replay_fired(det, obs, d, offsets, mechanism_index, coefficient_offsets, coefficients, gen_ptr, ent_ptr, ent_tgt,
                  ent_val, mech_table, tab_info, tab_coef):
    """
    Adds the listed mechanisms of every shot to the zero rows of det and obs, for `DetectorErrorModel.apply_fired`.

    The lists are those of a `FiredMechanisms`, already checked. Mechanism
    m has generators gen_ptr[m] .. gen_ptr[m + 1] - 1, and generator g has
    the entries ent_ptr[g] .. ent_ptr[g + 1] - 1 of ent_tgt and ent_val
    (residues mod q), as `DetectorErrorModel._flatten` lays them out. A
    subgroup mechanism (mech_table[m] < 0) multiplies generator j by its
    j-th listed coefficient. A table mechanism multiplies it by entry j of
    the listed row of its table in tab_coef (`_table_arrays`). A product
    of two residues below 2**31 fits an int64, so the arithmetic is plain
    % q. This shares no code with the samplers' firing loops.
    """
    nd = det.shape[1]
    for s in range(det.shape[0]):
        for e in range(offsets[s], offsets[s + 1]):
            m = mechanism_index[e]
            first = coefficient_offsets[e]
            tb = mech_table[m]
            for j in range(gen_ptr[m + 1] - gen_ptr[m]):
                if tb < 0:
                    a = coefficients[first + j]
                else:
                    a = np.int64(tab_coef[tab_info[tb, 2] + coefficients[first] * tab_info[tb, 3] + j])
                if a == 0:
                    continue
                g = gen_ptr[m] + j
                for i in range(ent_ptr[g], ent_ptr[g + 1]):
                    t = ent_tgt[i]
                    inc = (a * ent_val[i]) % d
                    if t < nd:
                        y = np.int64(det[s, t]) + inc
                        det[s, t] = y - d if y >= d else y
                    else:
                        y = np.int64(obs[s, t - nd]) + inc
                        obs[s, t - nd] = y - d if y >= d else y


def _canonical_line(gen: dict, d: int):
    """
    Reduces a sparse vector mod q, sorts it by target and scales it so its first entry is 1.

    Returns (key, scaled), key being the hashable tuple of scaled's items. If no entry is
    non-zero mod q, or the first one is not invertible mod q (composite q), the vector cannot
    be scaled that way: the result is (None, the reduced, sorted vector), and the caller does
    not merge it with any other. The entries are Python ints (`merge_lines` converts NumPy
    integers first).
    """
    items = sorted(gen.items())
    lead = items[0][1] % d if items else 0
    if lead and math.gcd(lead, d) == 1:
        # The usual case. A unit multiple of an entry is 0 mod q only if the entry is, so one
        # pass reduces, drops the zeros and scales.
        inv = pow(lead, -1, d)
        scaled = {t: r for t, v in items if (r := v * inv % d)}
    else:
        items = [(t, v % d) for t, v in items if v % d]
        if not items or math.gcd(items[0][1], d) != 1:
            return None, dict(items)
        inv = pow(items[0][1], -1, d)
        scaled = {t: (v * inv) % d for t, v in items}
    # scaled is built in sorted order, so its items are already the sorted key.
    return tuple(scaled.items()), scaled


def _projective_points(d: int, k: int):
    """Yields one point on each line through the origin of Z_q^k, scaled so its first non-zero coordinate is 1."""
    for lead in range(k):
        for tail in itertools.product(range(d), repeat=k - lead - 1):
            yield (0,) * lead + (1,) + tail


# ------------------------------------------------------------ generator lines
@dataclass
class GeneratorLineModel(DetectorErrorModel):
    """
    The result of `DetectorErrorModel.to_generator_lines`: one line per basis vector of each mechanism.

    It is a `DetectorErrorModel` in which every mechanism has rank 1, so
    everything that reads line mechanisms reads it. Unlike the result of
    `to_lines` without tables it is not the same channel as the model it
    came from when `approximate` is True (see `to_generator_lines` for what
    is kept). `sample` and `compile_sampler` then raise a ValueError, as
    for any approximate model. With `approximate` False they work as on any
    model. `str` and `write_to_file` write the mechanisms and the
    `APPROXIMATE` line, so a file read back with `read_from_file` is a plain
    `DetectorErrorModel` that keeps `approximate` but not `line_mechanism`.

    Attributes:
        approximate (bool): True when a source mechanism had rank 2 or more
            or was a table mechanism, so its lines are an approximation of
            it, or when the source model was approximate itself. False when
            every source mechanism had rank at most 1 and the model is exact.
        line_mechanism (list[int]): For each mechanism of this model, the
            index of the source mechanism in the model it came from.
            `merge_lines` empties it, since a merged line has several sources.
    """

    line_mechanism: list = field(default_factory=list)

    _approximated_by = "to_generator_lines"

    def merge_lines(self) -> None:
        """
        Merges lines that coincide, as `DetectorErrorModel.merge_lines` does, and empties `line_mechanism`.

        Raises:
            ValueError: If two merged mechanisms have probabilities outside [0, 1].
        """
        super().merge_lines()
        self.line_mechanism = []


def _insert_reduced(rref: dict, vec: dict, d: int) -> bool:
    """
    Adds `vec` to a reduced row echelon basis mod the prime q, if it is independent of it.

    `rref` maps a pivot target to a row whose smallest target is that pivot, with coefficient 1
    there and 0 at every other pivot. `vec` holds non-zero residues. Returns whether the basis
    grew. `vec` is not changed.
    """
    v = dict(vec)
    for p in [t for t in v if t in rref]:
        # Rows are zero at each other's pivots, so v[p] is still the entry vec had there.
        c = v[p]
        for t, x in rref[p].items():
            y = (v.get(t, 0) - c * x) % d
            if y:
                v[t] = y
            else:
                del v[t]
    if not v:
        return False
    p = min(v)
    inv = pow(v[p], -1, d)
    if inv != 1:
        v = {t: x * inv % d for t, x in v.items()}
    # A row with a larger pivot is zero at p already. One with a smaller pivot gets entries at
    # targets of v only, none of which is a pivot.
    for row in rref.values():
        c = row.get(p)
        if c:
            for t, x in v.items():
                y = (row.get(t, 0) - c * x) % d
                if y:
                    row[t] = y
                else:
                    del row[t]
    rref[p] = v
    return True


def _reduced_basis(gens: list, d: int, nd: int) -> list:
    """
    A basis of the span of `gens` mod the prime q with as many vectors of small detector weight as possible.

    `gens` are sparse vectors of non-zero residues, none empty. Targets below nd are detectors,
    and the weight of a vector is the number of detectors it touches. The result has, for
    w = 0, 1 and 2, as many vectors of weight at most w as any basis of the span.

    Why the candidates suffice. Put the span in reduced row echelon form, targets in increasing
    order (detectors first). A row whose pivot is an observable has weight 0, and these rows
    span the weight-0 vectors. Write a row with a detector pivot p as e_p + N_p + (observables),
    N_p being its entries at detectors that are not pivots. A vector of the span is the sum of
    its pivot entries times the rows. So a weight-1 vector is a multiple of a row with N_p = 0,
    and a weight-2 vector is, up to weight-0 vectors, either a multiple of a row whose N_p has
    one entry, or a combination x * row_p + y * row_p' with x * N_p + y * N_p' = 0, which needs
    N_p and N_p' parallel. Differences of consecutive rows of a parallel class span all of
    those. Taking candidates in order of weight and keeping the independent ones is the greedy
    algorithm of the matroid of linear independence, which is optimal for every weight bound at
    once.
    """
    rref: dict = {}
    for g in gens:
        _insert_reduced(rref, g, d)
    rank = len(rref)
    candidates = list(gens)
    classes: dict = {}
    for p in sorted(rref):
        row = rref[p]
        candidates.append(row)
        if p >= nd:
            continue
        rest = sorted((t, x) for t, x in row.items() if t != p and t < nd)
        if len(rest) < 2:
            continue
        inv = pow(rest[0][1], -1, d)
        classes.setdefault(tuple((t, x * inv % d) for t, x in rest), []).append((p, inv))
    for members in classes.values():
        for (p1, c1), (p2, c2) in zip(members, members[1:]):
            # c1 * row_p1 - c2 * row_p2: the parts outside the pivots cancel on the detectors.
            diff = {t: x * c1 % d for t, x in rref[p1].items()}
            for t, x in rref[p2].items():
                y = (diff.get(t, 0) - c2 * x) % d
                if y:
                    diff[t] = y
                else:
                    diff.pop(t, None)
            candidates.append(diff)
    weights = [sum(1 for t in c if t < nd) for c in candidates]
    chosen: dict = {}
    basis = []
    # sorted is stable: among equal weights the generators come first, then the rows.
    for i in sorted(range(len(candidates)), key=weights.__getitem__):
        if _insert_reduced(chosen, candidates[i], d):
            basis.append(_canonical_line(candidates[i], d)[1])
            if len(basis) == rank:
                break
    return basis


def _table_lines(mech, d: int, rows: dict) -> list:
    """
    The first-order lines of a table mechanism for a prime q (see `DetectorErrorModel.to_lines`).

    Row k shifts by s_k = sum_j c_kj g_j mod q. Rows with s_k = 0 are dropped. The others are
    grouped by the line s_k spans (the key of `_canonical_line`, so s and a * s for a unit a
    share a group), and each group, in order of its first row, becomes one line mechanism on its
    scaled shift with probability min(1, r * q / (q - 1)), r being the `math.fsum` of the
    group's probabilities. Every line has the mechanism's source. `rows` caches the rows of each
    table as Python lists, by id(table), while the caller keeps the tables alive. The cost is the
    number of rows times the entries of the generators, whatever q is, and scaling a shift takes
    one `pow(a, -1, d)`.

    Raises:
        ValueError: If a target or coefficient of a generator is not an integer.
    """
    table = mech.table
    cached = rows.get(id(table))
    if cached is None:
        cached = rows[id(table)] = (table.coefficients.tolist(), table.probabilities.tolist())
    coefficients, probabilities = cached
    gens = []
    for g in mech.generators:
        if not (set(map(type, g)) <= {int} and set(map(type, g.values())) <= {int}):
            g = {_as_integer(t, "target"): _as_integer(v, "coefficient") for t, v in g.items()}
        gens.append([(t, r) for t, v in g.items() if (r := v % d)])
    groups: dict = {}
    for row, p in zip(coefficients, probabilities):
        shift: dict = {}
        for c, gen in zip(row, gens):
            c %= d
            if c:
                for t, v in gen:
                    shift[t] = (shift.get(t, 0) + c * v) % d
        key, scaled = _canonical_line(shift, d)
        if key is None:
            continue                            # the row does not move anything
        group = groups.get(key)
        if group is None:
            groups[key] = (scaled, [p])
        else:
            group[1].append(p)
    return [ErrorMechanism(min(1.0, math.fsum(ps) * d / (d - 1)), [scaled], mech.source)
            for scaled, ps in groups.values()]


def _generator_lines(mechs: list, d: int, nd: int):
    """
    The mechanisms of `DetectorErrorModel.to_generator_lines` for a prime q.

    Returns (lines, line_mechanism, approximate): the line mechanisms, the index in `mechs` of the
    source of each, and whether some mechanism of `mechs` has rank 2 or more or is a table
    mechanism. A table mechanism gives the lines of `_table_lines`; the caller has checked it.
    """
    all_plain = _normalize_generators(mechs)
    lines = []
    line_mechanism = []
    approximate = False
    rows: dict = {}
    for i, mech in enumerate(mechs):
        if mech.table is not None:
            approximate = True
            table_lines = _table_lines(mech, d, rows)
            lines.extend(table_lines)
            line_mechanism.extend([i] * len(table_lines))
            continue
        gens = []
        for g in mech.generators:
            if not all_plain and not (set(map(type, g)) <= {int} and set(map(type, g.values())) <= {int}):
                for t, v in g.items():
                    _as_integer(t, "target")
                    _as_integer(v, "coefficient")
            g = {t: r for t, v in g.items() if (r := v % d)}
            if g:
                gens.append(g)
        if not gens:
            continue
        basis = [_canonical_line(gens[0], d)[1]] if len(gens) == 1 else _reduced_basis(gens, d, nd)
        if len(basis) > 1:
            approximate = True
        for b in basis:
            lines.append(ErrorMechanism(mech.probability, [b], mech.source))
            line_mechanism.append(i)
    return lines, line_mechanism, approximate


# ------------------------------------------------------ generator lines, as arrays
# The largest generators * entries of one mechanism that `_generator_line_kernel` takes: it holds
# each mechanism as a dense matrix of that size. A model with a larger mechanism goes through
# `_generator_lines` in Python, whose sparse rows suit it better.
_DENSE_MECHANISM_LIMIT = 1 << 16


def _any_table(mechs) -> bool:
    """`any(mech.table is not None for mech in mechs)`, with the loop in C."""
    return any(map(operator.is_not, map(operator.attrgetter("table"), mechs), itertools.repeat(None)))


def _flat_generators(mechs: list) -> tuple | None:
    """
    The generators of `mechs` as flat int64 arrays, when every target and coefficient is a Python int.

    Returns (n_gens, sizes, ent_tgt, ent_val): the number of generators of each mechanism, the
    number of entries of each generator, and the targets and coefficients (not reduced) of all
    entries, generator by generator, in dict order. Returns None when an entry is not a Python
    int (a NumPy integer, a bool, a float) or does not fit in int64. The caller then takes its
    entry-by-entry path, which keeps its own checks and messages. Every step runs in C over the
    lists of the model, a few passes over its entries in all, or in one pass in sdim._native when
    the generators are lists of plain dicts.
    """
    if type(mechs) is list:
        from ._backend import _native
        native = _native()
        flat = None if native is None else native.flat_generators(mechs)
        if flat is not None:
            return flat
    gen_lists = list(map(operator.attrgetter("generators"), mechs))
    n_gens = np.fromiter(map(len, gen_lists), dtype=np.int64, count=len(gen_lists))
    gens = list(itertools.chain.from_iterable(gen_lists))
    sizes = np.fromiter(map(len, gens), dtype=np.int64, count=len(gens))
    targets = list(itertools.chain.from_iterable(gens))
    # dict.values is the quickest way to the values of plain dicts. Any other mapping goes through its own method.
    per_generator = map(dict.values, gens) if set(map(type, gens)) <= {dict} else map(
        operator.methodcaller("values"), gens)
    values = list(itertools.chain.from_iterable(per_generator))
    if not (set(map(type, targets)) <= {int} and set(map(type, values)) <= {int}):
        return None
    try:
        # array.array converts a list of ints in C, faster than np.array, and raises OverflowError the same way.
        ent_tgt = np.frombuffer(array.array("q", targets), dtype=np.int64)
        ent_val = np.frombuffer(array.array("q", values), dtype=np.int64)
    except OverflowError:
        return None
    if ent_tgt.shape[0] != len(targets):
        return None
    return n_gens, sizes, ent_tgt, ent_val


@njit(inline="always")
def _sub_mul(x, c, y, d):
    """(x - c * y) mod q for residues x, c, y in [0, q) with q (the argument d) below 2**31, so c * y stays below 2**62."""
    r = x - (c * y) % d
    if r < 0:
        r += d
    return r


@njit(inline="always")
def _target_column(cols, m, target):
    """The index of `target` in the sorted cols[:m], which holds it."""
    lo = 0
    hi = m
    while lo < hi:
        mid = (lo + hi) // 2
        if cols[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(inline="always")
def _sub_mul2(x, c, y, d):
    """`_sub_mul`, as x ^ (c & y) at q = 2, where every residue is 0 or 1."""
    if d == 2:
        return x ^ (c & y)
    return _sub_mul(x, c, y, d)


@njit(inline="always")
def _mul2(x, y, d):
    """(x * y) mod q for residues x, y in [0, q) with q below 2**31, as x & y at q = 2."""
    if d == 2:
        return x & y
    return (x * y) % d


@njit(inline="always")
def _inverse2(a, d):
    """`_mod_inverse` of a residue a, which at q = 2 is 1 for a = 1."""
    if d == 2 and a == 1:
        return 1
    return _mod_inverse(a, d)


@_kernel
def _generator_line_kernel(gen_ptr, ent_ptr, ent_tgt, ent_val, d, nd, line_mech, lptr, ltgt, lval):
    """
    The lines of `_generator_lines` for mechanisms without tables, for a prime dimension q (the
    argument d) below 2**31.

    Mechanism i has generators gen_ptr[i]:gen_ptr[i + 1], and generator g has entries
    ent_ptr[g]:ent_ptr[g + 1] of ent_tgt / ent_val, with coefficients in [0, q) and distinct
    targets within a generator. The kernel follows `_generator_lines` and `_reduced_basis` step
    for step on a dense matrix per mechanism, whose columns are the mechanism's targets in
    increasing order:

    1. The generators with a non-zero entry, in order. None: no line. One: its canonical line.
    2. The reduced row echelon form of their span (unique, so equal to the one `_insert_reduced`
       builds), its rows in order of their pivots.
    3. The candidates: the generators, the rows, and c1 * row_p1 - c2 * row_p2 for consecutive
       rows of each class of rows whose entries at detectors outside their pivot are parallel,
       the classes in order of their first row.
    4. The candidates, stably sorted by the number of detectors they touch, go one by one into
       a second reduced row echelon form, and each one that is independent of the earlier ones
       gives its canonical line (sorted by target, first coefficient 1), until there are as many
       lines as the rank.

    Line l came from mechanism line_mech[l] and has entries lptr[l]:lptr[l + 1] of ltgt / lval.
    The caller allocates the output with room for every line and entry, and sets lptr[0] = 0.
    The kernel returns only integers (see `_expand_lines`).

    Returns:
        tuple: (n_lines, n_entries, approximate), approximate being 1 when some mechanism gave
            two lines or more.
    """
    n_mech = gen_ptr.shape[0] - 1
    n_lines = 0
    w = 0
    approximate = 0
    # Scratch for the largest mechanism, allocated once: each mechanism takes its leading part
    # and clears what it reads before writing.
    max_m = 1
    max_k = 1
    for i in range(n_mech):
        max_k = max(max_k, gen_ptr[i + 1] - gen_ptr[i])
        max_m = max(max_m, ent_ptr[gen_ptr[i + 1]] - ent_ptr[gen_ptr[i]])
    cols_buf = np.empty(max_m, dtype=np.int64)
    spare_buf = np.empty(max_m, dtype=np.int64)
    cand_buf = np.empty((3 * max_k, max_m), dtype=np.int64)
    rref_buf = np.empty((max_k, max_m), dtype=np.int64)
    chosen_buf = np.empty((max_k, max_m), dtype=np.int64)
    small = np.empty((7, 3 * max_k), dtype=np.int64)
    v_buf = np.empty(max_m, dtype=np.int64)
    for i in range(n_mech):
        g0 = gen_ptr[i]
        k = gen_ptr[i + 1] - g0
        if k == 0:
            continue
        e0 = ent_ptr[g0]
        e1 = ent_ptr[g0 + k]
        cols = cols_buf
        m = 0
        for e in range(e0, e1):
            if ent_val[e] != 0:
                cols[m] = ent_tgt[e]
                m += 1
        if m == 0:
            continue
        spare = spare_buf
        for e in range(m):
            spare[e] = 0
        _sort_pairs(cols, spare, 0, m)
        distinct = 0
        for e in range(m):
            if distinct == 0 or cols[e] != cols[distinct - 1]:
                cols[distinct] = cols[e]
                distinct += 1
        m = distinct
        # 1. The generators with a non-zero entry.
        n_cand_max = 3 * k
        cand = cand_buf[:n_cand_max, :m]
        for x in range(n_cand_max):
            for u in range(m):
                cand[x, u] = 0
        kk = 0
        for j in range(k):
            nonzero = False
            for e in range(ent_ptr[g0 + j], ent_ptr[g0 + j + 1]):
                v = ent_val[e]
                if v != 0:
                    cand[kk, _target_column(cols, m, ent_tgt[e])] = v
                    nonzero = True
            if nonzero:
                kk += 1
        if kk == 1:
            first = 0
            while cand[0, first] == 0:
                first += 1
            inv = _inverse2(cand[0, first], d)
            for u in range(first, m):
                if cand[0, u] != 0:
                    ltgt[w] = cols[u]
                    lval[w] = _mul2(cand[0, u], inv, d)
                    w += 1
            line_mech[n_lines] = i
            n_lines += 1
            lptr[n_lines] = w
            continue
        # 2. The reduced row echelon form of the span, rows in order of their pivots.
        rref = rref_buf[:kk, :m]
        for a in range(kk):
            for u in range(m):
                rref[a, u] = cand[a, u]
        pivot = small[0, :kk]
        rank = 0
        for c in range(m):
            if rank == kk:
                break
            p = -1
            for a in range(rank, kk):
                if rref[a, c] != 0:
                    p = a
                    break
            if p < 0:
                continue
            if p != rank:
                for u in range(m):
                    t = rref[p, u]
                    rref[p, u] = rref[rank, u]
                    rref[rank, u] = t
            inv = _inverse2(rref[rank, c], d)
            if inv != 1:
                for u in range(m):
                    rref[rank, u] = _mul2(rref[rank, u], inv, d)
            for a in range(kk):
                if a != rank:
                    f = rref[a, c]
                    if f != 0:
                        for u in range(m):
                            rref[a, u] = _sub_mul2(rref[a, u], f, rref[rank, u], d)
            pivot[rank] = c
            rank += 1
        # 3. The candidates: generators, rows, and differences within each parallel class.
        n_cand = kk
        for a in range(rank):
            for u in range(m):
                cand[n_cand, u] = rref[a, u]
            n_cand += 1
        cls = small[1, :rank]
        lead_inv = small[2, :rank]
        for a in range(rank):
            cls[a] = -1
            lead_inv[a] = 0
        n_cls = 0
        for a in range(rank):
            pa = pivot[a]
            if cols[pa] >= nd:
                continue
            count = 0
            first = -1
            for u in range(m):
                if u != pa and cols[u] < nd and rref[a, u] != 0:
                    count += 1
                    if first < 0:
                        first = u
            if count < 2:
                continue
            lead_inv[a] = _inverse2(rref[a, first], d)
            for b in range(a):
                if cls[b] < 0:
                    continue
                pb = pivot[b]
                same = True
                for u in range(m):
                    if u == pa or u == pb or cols[u] >= nd:
                        continue
                    if _mul2(rref[a, u], lead_inv[a], d) != _mul2(rref[b, u], lead_inv[b], d):
                        same = False
                        break
                if same:
                    cls[a] = cls[b]
                    break
            if cls[a] < 0:
                cls[a] = n_cls
                n_cls += 1
        for c in range(n_cls):
            prev = -1
            for a in range(rank):
                if cls[a] != c:
                    continue
                if prev >= 0:
                    c1 = lead_inv[prev]
                    c2 = lead_inv[a]
                    for u in range(m):
                        cand[n_cand, u] = _sub_mul2(_mul2(rref[prev, u], c1, d), c2, rref[a, u], d)
                    n_cand += 1
                prev = a
        # 4. Greedy by weight, stable: the generators first among equal weights, then the rows.
        weight = small[3, :n_cand]
        for x in range(n_cand):
            weight[x] = 0
        for x in range(n_cand):
            for u in range(m):
                if cand[x, u] != 0 and cols[u] < nd:
                    weight[x] += 1
        order = small[4, :n_cand]
        for x in range(n_cand):
            order[x] = x
        for x in range(1, n_cand):
            t = order[x]
            y = x
            while y > 0 and weight[order[y - 1]] > weight[t]:
                order[y] = order[y - 1]
                y -= 1
            order[y] = t
        chosen = chosen_buf[:rank, :m]
        for b in range(rank):
            for u in range(m):
                chosen[b, u] = 0
        chosen_pivot = small[5, :rank]
        n_chosen = 0
        v = v_buf[:m]
        for o in range(n_cand):
            x = order[o]
            for u in range(m):
                v[u] = cand[x, u]
            for b in range(n_chosen):
                f = v[chosen_pivot[b]]
                if f != 0:
                    for u in range(m):
                        v[u] = _sub_mul2(v[u], f, chosen[b, u], d)
            p = -1
            for u in range(m):
                if v[u] != 0:
                    p = u
                    break
            if p < 0:
                continue
            inv = _inverse2(v[p], d)
            for u in range(m):
                v[u] = _mul2(v[u], inv, d)
            for b in range(n_chosen):
                f = chosen[b, p]
                if f != 0:
                    for u in range(m):
                        chosen[b, u] = _sub_mul2(chosen[b, u], f, v[u], d)
            for u in range(m):
                chosen[n_chosen, u] = v[u]
            chosen_pivot[n_chosen] = p
            n_chosen += 1
            # The canonical line of the candidate itself.
            first = 0
            while cand[x, first] == 0:
                first += 1
            inv = _inverse2(cand[x, first], d)
            for u in range(first, m):
                if cand[x, u] != 0:
                    ltgt[w] = cols[u]
                    lval[w] = _mul2(cand[x, u], inv, d)
                    w += 1
            line_mech[n_lines] = i
            n_lines += 1
            lptr[n_lines] = w
            if n_chosen == rank:
                break
        if n_chosen > 1:
            approximate = 1
    return n_lines, w, approximate


def _generator_line_arrays(mechs: list, d: int, nd: int, n_targets: int):
    """
    The lines of `_generator_lines` as arrays, computed by `_generator_line_kernel`.

    Returns (line_mech, lptr, ltgt, lval, approximate): line l came from mechs[line_mech[l]] and
    has entries lptr[l]:lptr[l + 1] of ltgt / lval, sorted by target and scaled so the first
    coefficient is 1. Returns None when the kernel does not apply and `_generator_lines` must
    run instead: a dimension q (the argument d) above 2**31 - 1, a table mechanism, an entry that
    is not a Python int or does not fit in int64, a target outside 0 .. n_targets - 1, or a
    mechanism above `_DENSE_MECHANISM_LIMIT`. In those cases `_generator_lines` gives the result,
    or the error, that it always gave. q must be prime.
    """
    if d > _MAX_SAMPLE_DIMENSION or _any_table(mechs):
        return None
    flat = _flat_generators(mechs)
    if flat is None:
        return None
    n_gens, sizes, ent_tgt, ent_val = flat
    if ent_tgt.shape[0] and (int(ent_tgt.min()) < 0 or int(ent_tgt.max()) >= n_targets):
        return None
    gen_ptr = np.zeros(len(mechs) + 1, dtype=np.int64)
    np.cumsum(n_gens, out=gen_ptr[1:])
    ent_ptr = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=ent_ptr[1:])
    per_mech = np.diff(ent_ptr[gen_ptr])
    if per_mech.shape[0] and int((n_gens * per_mech).max()) > _DENSE_MECHANISM_LIMIT:
        return None
    np.remainder(ent_val, d, out=ent_val)
    n_lines = int(n_gens.sum())
    n_entries = int((np.minimum(n_gens, per_mech) * per_mech).sum())
    line_mech = np.empty(n_lines, dtype=np.int64)
    lptr = np.zeros(n_lines + 1, dtype=np.int64)
    ltgt = np.empty(n_entries, dtype=np.int64)
    lval = np.empty(n_entries, dtype=np.int64)
    n_lines, n_entries, approximate = _generator_line_kernel(gen_ptr, ent_ptr, ent_tgt, ent_val, d, nd,
                                                             line_mech, lptr, ltgt, lval)
    return (line_mech[:n_lines], lptr[:n_lines + 1], ltgt[:n_entries], lval[:n_entries], bool(approximate))
