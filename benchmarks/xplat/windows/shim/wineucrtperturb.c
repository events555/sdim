/*
 * Wine test-harness aid (never shipped): a Windows-side analogue of a perturbed libm. Each wrapper
 * computes the reference result with Wine's msvcr120.dll (the same math sources as ucrtbase.dll, a
 * separate copy, so patching ucrtbase never recurses) and moves an inexact result one ulp up or down
 * in magnitude for a deterministic pseudo-random quarter of inputs, keyed on (function, argument bits,
 * salt). Exact results (inexact flag clear, or a known exact case) are never changed, as no faithful
 * libm would change them. _wine_ucrt_perturb.py jumps the ucrtbase entry points here.
 */
#include <windows.h>
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

typedef double (*fn1)(double);
typedef double (*fn2)(double, double);

#define LIST1(X) X(log) X(log1p) X(log2) X(log10) X(exp) X(exp2) X(expm1) X(sin) X(cos) X(tan) \
    X(asin) X(acos) X(atan) X(sinh) X(cosh) X(tanh) X(asinh) X(acosh) X(atanh) X(cbrt) X(erf) X(erfc)
#define LIST2(X) X(pow) X(atan2) X(hypot)

enum {
#define ID(n) ID_##n,
    LIST1(ID) LIST2(ID)
#undef ID
    N_FUNCS
};

static const char *const names[N_FUNCS] = {
#define NAME(n) #n,
    LIST1(NAME) LIST2(NAME)
#undef NAME
};

static void *ref[N_FUNCS];
static uint64_t salt = 0x5d1f2a3b4c6d7e8fULL;
static uint64_t mask = 3;
static int64_t calls[N_FUNCS], bumps[N_FUNCS];

static inline uint64_t bits(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }
static inline double from_bits(uint64_t b) { double x; memcpy(&x, &b, 8); return x; }
static inline uint64_t mix(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline int is_int(double x) { return x == (double)(int64_t)x && x > -9007199254740992.0 && x < 9007199254740992.0; }
static inline int pow2(double x) { uint64_t b = bits(x); return (b & 0x000fffffffffffffULL) == 0 && ((b >> 52) & 0x7ff) != 0 && ((b >> 52) & 0x7ff) != 0x7ff; }

static inline unsigned pre(void) { unsigned c = _mm_getcsr(); _mm_setcsr(c & ~0x20u); return c; }
static inline int post(unsigned c) { unsigned a = _mm_getcsr(); _mm_setcsr(a | (c & 0x20u)); return (a & 0x20u) != 0; }

static double bump(int id, double y, uint64_t key, int inexact) {
    calls[id]++;
    if (!inexact) return y;
    uint64_t b = bits(y);
    if ((b << 1) == 0 || ((b >> 52) & 0x7ff) == 0x7ff) return y;
    uint64_t h = mix(key ^ salt ^ ((uint64_t)(id + 1) << 56));
    if (h & mask) return y;
    uint64_t nb = ((h >> 40) & 1) ? b + 1 : b - 1;
    if ((nb << 1) == 0 || ((nb >> 52) & 0x7ff) == 0x7ff || (nb >> 63) != (b >> 63)) return y;
    bumps[id]++;
    return from_bits(nb);
}

static double exact10[23];

static int exact1(int id, double x, double y) {
    switch (id) {
    case ID_log2: case ID_exp2: return pow2(x) || pow2(y);
    case ID_log10: { if (!is_int(y) || y < 0 || y > 22) return 0; return exact10[(int)y] == x; }
    case ID_cbrt: return is_int(y) && y * y * y == x;
    case ID_asin: case ID_acos: case ID_atan: return x == 0 || x == 1 || x == -1;
    default: return 0;
    }
}

static double call1(int id, double x) {
    unsigned c = pre();
    double y = ((fn1)ref[id])(x);
    int inexact = post(c) && !exact1(id, x, y);
    return bump(id, y, bits(x), inexact);
}

static double call2(int id, double x, double z) {
    unsigned c = pre();
    double y = ((fn2)ref[id])(x, z);
    int inexact = post(c);
    if (id == ID_pow && (is_int(z) && (is_int(x) || pow2(x)) && (is_int(y) || pow2(y) || y == 0))) inexact = 0;
    if (id == ID_atan2 && (x == 0 || z == 0 || x == z || x == -z)) inexact = 0;
    if (id == ID_hypot && is_int(x) && is_int(z) && is_int(y)) inexact = 0;
    return bump(id, y, bits(x) * 0x9e3779b97f4a7c15ULL ^ bits(z), inexact);
}

#define WRAP1(n) __declspec(dllexport) double pt_##n(double x) { return call1(ID_##n, x); }
#define WRAP2(n) __declspec(dllexport) double pt_##n(double x, double z) { return call2(ID_##n, x, z); }
LIST1(WRAP1)
LIST2(WRAP2)

/* Loads the references; returns the number of functions without one (they must not be patched). */
__declspec(dllexport) int pt_init(uint64_t new_salt, uint64_t new_mask) {
    HMODULE m = LoadLibraryW(L"msvcr120.dll");
    int missing = 0;
    salt = new_salt;
    mask = new_mask;
    double p = 1;
    for (int k = 0; k < 23; k++) { exact10[k] = p; p *= 10; }
    for (int i = 0; i < N_FUNCS; i++) {
        char alt[16] = "_";
        strncat(alt, names[i], sizeof alt - 2);
        ref[i] = m ? (void *)GetProcAddress(m, names[i]) : 0;
        if (!ref[i] && m) ref[i] = (void *)GetProcAddress(m, alt);   /* msvcr120 has _hypot only */
        missing += !ref[i];
    }
    return missing;
}
__declspec(dllexport) int pt_count(void) { return N_FUNCS; }
__declspec(dllexport) const char *pt_name(int i) { return names[i]; }
__declspec(dllexport) int pt_has_ref(int i) { return ref[i] != 0; }
__declspec(dllexport) void *pt_ref(int i) { return ref[i]; }
__declspec(dllexport) int64_t pt_calls(int i) { return calls[i]; }
__declspec(dllexport) int64_t pt_bumps(int i) { return bumps[i]; }
