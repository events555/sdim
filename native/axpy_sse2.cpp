#include "kernels.hpp"

#if SDIM_X86
namespace sdim_native {
SDIM_DEFINE_KERNELS(sse2, SDIM_TARGET("sse2"))
}
#endif
