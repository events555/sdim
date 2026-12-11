#include "kernels.hpp"

#if SDIM_X86
namespace sdim_native {
SDIM_DEFINE_KERNELS(avx512, SDIM_TARGET("avx512f,avx512dq,avx512bw,avx512vl"))
}
#endif
