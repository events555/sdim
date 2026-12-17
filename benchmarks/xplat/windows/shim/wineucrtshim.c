/*
 * Test-harness aid for running Windows CPython + NumPy/SciPy under Wine 11.0, whose ucrtbase.dll
 * only stubs the C99 complex functions below (calling a stub aborts the process). Never shipped
 * with sdim; sdim's own _native.pyd imports none of these. Plain textbook formulas, so results
 * may differ in the last bits from Microsoft's UCRT.
 *
 * MSVC x64 ABI: _Dcomplex/_Lcomplex (16 bytes) are passed by reference and returned through a
 * hidden pointer, _Fcomplex (8 bytes) is passed and returned in a general register. MinGW uses
 * the same ABI for plain structs, so the functions take and return structs, not C99 _Complex.
 */
#include <math.h>

typedef struct { double v[2]; } dcx;
typedef struct { float v[2]; } fcx;

#define EXPORT __declspec(dllexport)

static dcx mk(double re, double im) { dcx z = {{re, im}}; return z; }
static fcx mkf(float re, float im) { fcx z = {{re, im}}; return z; }
static dcx up(fcx z) { return mk(z.v[0], z.v[1]); }
static fcx down(dcx z) { return mkf((float)z.v[0], (float)z.v[1]); }
static dcx mul(dcx a, dcx b) { return mk(a.v[0] * b.v[0] - a.v[1] * b.v[1], a.v[0] * b.v[1] + a.v[1] * b.v[0]); }
static dcx divz(dcx a, dcx b) {
    double d = b.v[0] * b.v[0] + b.v[1] * b.v[1];
    return mk((a.v[0] * b.v[0] + a.v[1] * b.v[1]) / d, (a.v[1] * b.v[0] - a.v[0] * b.v[1]) / d);
}

static double d_abs(dcx z) { return hypot(z.v[0], z.v[1]); }
static double d_arg(dcx z) { return atan2(z.v[1], z.v[0]); }
static dcx d_exp(dcx z) { double r = exp(z.v[0]); return mk(r * cos(z.v[1]), r * sin(z.v[1])); }
static dcx d_log(dcx z) { return mk(log(d_abs(z)), d_arg(z)); }
static dcx d_sqrt(dcx z) {
    double a = z.v[0], b = z.v[1];
    if (a == 0 && b == 0) return mk(0, b);
    double t = sqrt((fabs(a) + d_abs(z)) / 2);
    if (a >= 0) return mk(t, b / (2 * t));
    return mk(fabs(b) / (2 * t), copysign(t, b));
}
static dcx d_pow(dcx z, dcx w) {
    if (w.v[0] == 0 && w.v[1] == 0) return mk(1, 0);
    if (z.v[0] == 0 && z.v[1] == 0) return mk(0, 0);
    return d_exp(mul(w, d_log(z)));
}
static dcx d_sinh(dcx z) { return mk(sinh(z.v[0]) * cos(z.v[1]), cosh(z.v[0]) * sin(z.v[1])); }
static dcx d_cosh(dcx z) { return mk(cosh(z.v[0]) * cos(z.v[1]), sinh(z.v[0]) * sin(z.v[1])); }
static dcx d_tanh(dcx z) { return divz(d_sinh(z), d_cosh(z)); }
/* sin z = -i sinh(i z), cos z = cosh(i z), tan z = -i tanh(i z) */
static dcx d_sin(dcx z) { dcx s = d_sinh(mk(-z.v[1], z.v[0])); return mk(s.v[1], -s.v[0]); }
static dcx d_cos(dcx z) { return d_cosh(mk(-z.v[1], z.v[0])); }
static dcx d_tan(dcx z) { dcx t = d_tanh(mk(-z.v[1], z.v[0])); return mk(t.v[1], -t.v[0]); }
/* atan z = (i/2) log((i + z) / (i - z)) */
static dcx d_atan(dcx z) {
    dcx l = d_log(divz(mk(z.v[0], 1 + z.v[1]), mk(-z.v[0], 1 - z.v[1])));
    return mk(-l.v[1] / 2, l.v[0] / 2);
}

EXPORT double shim_cabs(dcx z) { return d_abs(z); }
EXPORT double shim_cabsl(dcx z) { return d_abs(z); }
EXPORT float shim_cabsf(fcx z) { return hypotf(z.v[0], z.v[1]); }
EXPORT double shim_cargl(dcx z) { return d_arg(z); }
EXPORT double shim_creall(dcx z) { return z.v[0]; }
EXPORT double shim_cimagl(dcx z) { return z.v[1]; }
EXPORT dcx shim_cexpl(dcx z) { return d_exp(z); }
EXPORT fcx shim_cexpf(fcx z) { return down(d_exp(up(z))); }
EXPORT dcx shim_clog(dcx z) { return d_log(z); }
EXPORT fcx shim_clogf(fcx z) { return down(d_log(up(z))); }
EXPORT dcx shim_csqrt(dcx z) { return d_sqrt(z); }
EXPORT fcx shim_csqrtf(fcx z) { return down(d_sqrt(up(z))); }
EXPORT dcx shim_cpow(dcx z, dcx w) { return d_pow(z, w); }
EXPORT dcx shim_cpowl(dcx z, dcx w) { return d_pow(z, w); }
EXPORT fcx shim_cpowf(fcx z, fcx w) { return down(d_pow(up(z), up(w))); }
#define TRIG(name) \
    EXPORT dcx shim_c##name(dcx z) { return d_##name(z); } \
    EXPORT dcx shim_c##name##l(dcx z) { return d_##name(z); } \
    EXPORT fcx shim_c##name##f(fcx z) { return down(d_##name(up(z))); }
TRIG(sin) TRIG(cos) TRIG(tan) TRIG(sinh) TRIG(cosh) TRIG(tanh)
EXPORT dcx shim_catan(dcx z) { return d_atan(z); }
