#include "kernels.hpp"

#if SDIM_X86
namespace sdim_native {
SDIM_DEFINE_KERNELS(avx2, SDIM_TARGET("avx2"))
}
#endif
