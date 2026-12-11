// NEON is part of every AArch64 CPU, so this copy needs no target flag there.
#include "kernels.hpp"

#if SDIM_ARM_NEON
namespace sdim_native {
SDIM_DEFINE_KERNELS(neon, )
}
#endif
