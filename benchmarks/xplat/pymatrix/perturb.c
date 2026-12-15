#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
/* Deterministically moves about half of libm's double results by one ulp, as another libm might. */
static int mode = -1; /* 0 off, 1 half, 2 all */
static int get_mode(void) {
  if (mode < 0) { const char *e = getenv("XLIBM_MODE"); mode = e ? atoi(e) : 1; }
  return mode;
}
static double nudge(double x, double y) {
  if (!isfinite(y) || y == 0.0) return y;
  int m = get_mode();
  if (m == 0) return y;
  uint64_t b; memcpy(&b, &x, 8);
  b ^= b >> 33; b *= 0xff51afd7ed558ccdULL; b ^= b >> 33;
  if (m == 1 && !(b & 1)) return y;
  return nextafter(y, (b & 2) ? INFINITY : -INFINITY);
}
#define WRAP1(name) double name(double x) { static double (*f)(double); \
  if (!f) f = (double (*)(double))dlsym(RTLD_NEXT, #name); return nudge(x, f(x)); }
WRAP1(log) WRAP1(log1p) WRAP1(expm1) WRAP1(exp) WRAP1(log2) WRAP1(log10) WRAP1(exp2)
double pow(double x, double y) { static double (*f)(double, double);
  if (!f) f = (double (*)(double, double))dlsym(RTLD_NEXT, "pow"); return nudge(x * 3.0 + y, f(x, y)); }
