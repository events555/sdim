// Harness check: proves the preload reports and halts on a heap overflow, a signed overflow
// and (TSan) a data race inside a dlopen'ed library under an uninstrumented python.
#include <cstdlib>
#include <thread>
extern "C" int heap_oob(int i) { int* p = (int*)std::malloc(4 * sizeof(int)); int v = p[i]; std::free(p); return v; }
extern "C" int signed_overflow(int a) { return a + 2147483647; }
static int shared_counter = 0;
extern "C" int race() { std::thread t([] { for (int i = 0; i < 100000; ++i) ++shared_counter; });
                        for (int i = 0; i < 100000; ++i) ++shared_counter; t.join(); return shared_counter; }
