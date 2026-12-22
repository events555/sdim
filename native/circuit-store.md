# How a circuit keeps its operations

A new `sdim.Circuit` keeps what `add_gate` and `add_gates` append in a few flat arrays, with one row per
call. It makes the list of `CircuitInstruction` objects when `Circuit.operations` is first read, and that
list then replaces the arrays. The arrays belong to `sdim.circuit._OperationStore`. C++ reads and fills
them through `native/src/circuit_store.hpp`. They are private and may change between releases.

## The arrays

`rows` is a `bytearray` of 32-byte rows in the byte order of the machine.

| field | type | in the row of a call | in the row of a loop |
| --- | --- | --- | --- |
| `gate` | int32 | the gate id, or -2 where only the odd tuple has it | -1 |
| `head` | int32 | index into `heads` | 0 |
| `end` | int64 | end of the call's entries in `qudits` and `targets` | the end of the row before |
| `param` | int64 | slot in `params`, -1 for a call without parameters, or `-2 - t` for block `t` of `terms` | the number of repetitions |
| `kind` | int32 | 1 if it has qudits, 2 if it has targets, 4 for an odd row, 16 for terms whose lookbacks come out as absolute record numbers | 0 |
| `body` | int32 | 0 | the number of rows in its body, nested loops included |

The entries of a row start at the `end` of the row before it.

`qudits` and `targets` are `bytearray`s of int64 with one entry per operation in each. An entry is 0
where the gate has no qudit or no target. `item_size` is the number of bytes per entry. It is 8 today,
and C++ reads the entries only through `Operands::at`, so a smaller size can come later.

`heads` is a list of what calls of one kind share: the gate table, the gate id, the gate table's name of
the gate, the gate name of the call, a tuple of the parameter names, and a tuple of fixed
values, which is empty except for calls with terms.

`params` is a list of parameter values. A slot holds the value itself for a call with one parameter, or
a tuple of the values in the order of the names. Calls with the same values can share a slot. Once code
has asked for the `params` dict of a call, the call has a slot of its own that holds the dict, and the
dict is what counts from then on. A dict whose names are not interned strings is kept from the start.
The compile passes read one empty dict, `sdim.circuit._EMPTY`, for all calls without parameters.

`terms` and `term_ends` are `bytearray`s of int64 that hold sums of measurement records as numbers.
`terms` is a list of pairs, a record and its coefficient, and block `t` ends at pair `term_ends[t]`. In a
block the records increase and the coefficients are in [1, q), so a sum that cancels has no pair. A
record of 0 or more is an absolute number. A negative one counts back from the row, and only a row in a
loop has one. The head of such a call has one fixed value per parameter name, with None in the place of
the value that the terms give. That value is the text of the sum for the name `expr`, such as
`rec[3] + 2*rec[7]`, or `0` for an empty sum. For any other name it is the number of the one record. The
text is made when code asks for the call's params. Calls made with `add_gate` keep the text they were
given.

`odd` maps the number of a row to the tuple of its call, `(qudits, targets, gate id, kind, params,
gate data, upper-case name, name)`. A call is odd when the arrays cannot hold it, such as one with an
index outside int64, or when its tuple has been read through `blocks` and its lists may have changed.
The tuple is what counts then, and the row's entries in `qudits` and `targets` are not used.

Without the extension, `add_gate` puts the tuple of each call in the list `pending`. The first read of
the arrays packs them all at once, because a row at a time costs more in Python than the tuple did. Those
calls keep the params dict they came with, in a slot each. Code that reads the arrays asks `_packed()`
for the number of rows, which packs what is pending and writes the loops out.

## Loops

A loop is a row followed by its body. There is no row at the end of a loop: the next row after the loop
in row `i` is `i + 1 + body`. The `end` fields count the entries that are stored, not the ones that run.
Loops nest, and a loop can have an empty body or 0 repetitions.

`StoreWriter::open_loop` and `close_loop` make them, and `_open_loop` and `_close_loop` in Python.
`count()` and `_packed()` write the loops out in place. Each
round then has rows and params dicts of its own. Writing out refuses more than 2^31 - 1 rows with an
OverflowError and leaves the store as it was. `folded` tells whether there is a loop to write out.

Writing a loop out gives each round its own block of terms, with the absolute number of every record.
The gates M and M_X leave one record per qudit, and no other gate leaves one. RESET leaves none, also
when it is called MR. A lookback past the first record is a ValueError.

Joining and repeating circuits (`+`, `+=`, `*`) reads `Circuit.operations`, so the loops are written out
first. The numbers in a text do not move when another circuit is put in front, as they never have.

Nothing in sdim makes a loop or a block of terms yet.

## Rules for code that appends or reads

- Append through `StoreWriter`. Ask `ready()` first. When it is false, another thread's `Program` reads
  the store, or the list has been made, and the tuple goes to the store's Python method `append`.
- The entries are written first and the row last, so a failed append leaves no call behind.
- A pointer into a buffer holds until Python code runs or something is appended.
- A buffer that something views cannot grow. The append then puts a copy in its place, and the view keeps
  the old one. Views start at a multiple of 8 bytes. Nothing removes bytes from the front of a buffer.
- A circuit holds at most 2^31 - 1 rows.
- `StoreWriter::terms_row` appends a DETECTOR or LOGICAL_OBSERVABLE from numbers, in any order and with
  repeats. `StoreWriter::record_row` appends a FEEDBACK or DECISION. Both take lookbacks, inside and
  outside loops. `_append_terms` is both of them in Python.
- The `kind` bit 8 is reserved for loops whose rounds share their instruction objects.
