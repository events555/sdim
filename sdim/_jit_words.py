"""Numba overloads of the word operations in dem_fast and _geometric."""

from numba import types
from numba.extending import intrinsic, overload, register_jitable

from .dem_fast import _clz64, _load8, _store8
from ._geometric import _add_dd, _ln1p_dd, _mul_dd

# Compile these arithmetic helpers into the calling kernel's cache entry
# without expanding their bodies at every use in Numba's type inference.
register_jitable(_mul_dd)
register_jitable(_add_dd)
register_jitable(_ln1p_dd)


@intrinsic
def _ctlz(typingctx, x):
    sig = types.uint64(types.uint64)

    def codegen(context, builder, signature, args):
        # False: a zero input is defined and gives 64, instead of poison.
        return builder.ctlz(args[0], context.get_constant(types.boolean, False))

    return sig, codegen


@overload(_clz64)
def _clz64_jit(x):
    def impl(x):
        return _ctlz(x)
    return impl


@intrinsic
def _load8_jit(typingctx, a, i):
    sig = types.uint64(a, i)

    def codegen(context, builder, signature, args):
        array = context.make_array(signature.args[0])(context, builder, args[0])
        address = builder.gep(array.data, [args[1]])
        word = context.get_value_type(types.uint64).as_pointer()
        return builder.load(builder.bitcast(address, word), align=1)

    return sig, codegen


@intrinsic
def _store8_jit(typingctx, a, i, v):
    sig = types.void(a, i, v)

    def codegen(context, builder, signature, args):
        array = context.make_array(signature.args[0])(context, builder, args[0])
        address = builder.gep(array.data, [args[1]])
        word = context.get_value_type(types.uint64).as_pointer()
        builder.store(args[2], builder.bitcast(address, word), align=1)
        return context.get_dummy_value()

    return sig, codegen


@overload(_load8)
def _load8_overload(a, i):
    def impl(a, i):
        return _load8_jit(a, i)
    return impl


@overload(_store8)
def _store8_overload(a, i, v):
    def impl(a, i, v):
        _store8_jit(a, i, v)
    return impl
