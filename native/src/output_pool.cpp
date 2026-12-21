// The pool of output buffers (see output_pool.hpp) and its bindings.
#include "output_pool.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

// Under AddressSanitizer a buffer in the pool is poisoned, and so are the bytes of a buffer past
// its array, so that a read or write of either is reported.
#if defined(__SANITIZE_ADDRESS__)
#define SDIM_POOL_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define SDIM_POOL_ASAN 1
#endif
#endif
#ifdef SDIM_POOL_ASAN
#include <sanitizer/asan_interface.h>
#define SDIM_POISON(p, n) ASAN_POISON_MEMORY_REGION((p), (n))
#define SDIM_UNPOISON(p, n) ASAN_UNPOISON_MEMORY_REGION((p), (n))
#else
#define SDIM_POISON(p, n) ((void)(p), (void)(n))
#define SDIM_UNPOISON(p, n) ((void)(p), (void)(n))
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace output_pool {
namespace {

// ---------------------------------------------------------------------------------------------
// Memory from the operating system: whole pages, zero-filled, the first touch of each faulting it in.

void* map_fresh(size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    // As NumPy asks for its own arrays of 4 MiB and more: transparent huge pages where the kernel
    // gives them on request.
    if (bytes >= (size_t{1} << 22)) (void)madvise(p, bytes, MADV_HUGEPAGE);
#endif
    return p;
#endif
}

void unmap(void* p, size_t bytes) {
    SDIM_UNPOISON(p, bytes);   // so that a later mapping at the same address is not reported
#if defined(_WIN32)
    (void)bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, bytes);
#endif
}

// The size class of a buffer of `bytes` bytes: the bytes rounded up to a multiple of 64 KiB (the
// allocation granularity of Windows, four pages of macOS on ARM), then, from 512 KiB on, to one
// of 8 sizes per doubling, so that a buffer is at most 1/8 larger than its array.  0 when that
// does not fit in a size_t.
size_t class_bytes(size_t bytes) {
    constexpr size_t grain = size_t{1} << 16;
    if (bytes > (SIZE_MAX >> 2)) return 0;
    size_t c = (bytes + grain - 1) / grain * grain;
    if (c <= 8 * grain) return c;
    int top = 0;
    while ((c >> top) > 1) ++top;
    const size_t step = size_t{1} << (top - 3);
    return (c + step - 1) / step * step;
}

// ---------------------------------------------------------------------------------------------
// The pool.

// What SDIM_OUTPUT_POOL asks for.  kOn: the pool.  kOff: numpy.empty and numpy.zeros, as without
// the pool.  kFresh: every buffer of at least kMinBytes is mapped fresh and unmapped when its
// array dies, so that its pages are new on every call (for measuring what the pool saves).
enum Mode : int { kOff = 0, kOn = 1, kFresh = 2 };

struct Entry {
    size_t bytes;    // its size class
    void* ptr;
    uint64_t stamp;  // when it was released: the smallest goes first
};

struct State {
    // Created anew in a forked child (see after_fork), where a thread of the parent may have
    // held it: the old one is left as it is.
    std::mutex* mu = new std::mutex;
    int mode = -1;               // a Mode, -1 until read from SDIM_OUTPUT_POOL
    size_t cap = kCapBytes;
    size_t high_water = 0;       // largest successful poolable mapping since enable or cap change
    size_t retained = 0;         // bytes of `entries`
    uint64_t clock = 0;
    std::vector<Entry> entries;  // at most one per size class
    uint64_t hits = 0, misses = 0, kept = 0, replaced = 0, evicted = 0, dropped = 0;
    // For tests: a byte that fills every buffer handed out for output_empty, -1 for none.
    std::atomic<int> poison{-1};
};

// Never destroyed: arrays may die, and return their buffers, while the interpreter shuts down.
State& state() {
    static State* s = new State;
    return *s;
}

const char* mode_name(int mode) { return mode == kOff ? "off" : mode == kFresh ? "fresh" : "on"; }

// SDIM_OUTPUT_POOL: 0, false, no or off for kOff, fresh for kFresh, anything else (or unset) kOn.
int read_mode() {
    const char* value = std::getenv("SDIM_OUTPUT_POOL");
    if (value == nullptr) return kOn;
    std::string v;
    for (const char* c = value; *c; ++c)
        if (*c != ' ' && *c != '\t' && *c != '\n' && *c != '\r')
            v += static_cast<char>(std::tolower(static_cast<unsigned char>(*c)));
    if (v == "0" || v == "false" || v == "no" || v == "off") return kOff;
    return v == "fresh" ? kFresh : kOn;
}

// Call with the lock held.
int mode_locked(State& s) {
    if (s.mode < 0) s.mode = read_mode();
    return s.mode;
}

int current_mode() {
    State& s = state();
    std::lock_guard<std::mutex> lock(*s.mu);
    return mode_locked(s);
}

void note_growth(size_t cls);

// A buffer of at least `bytes` bytes, whose size class goes to *cls: the pool's buffer of that
// class when it has one (*reused true), else fresh pages.  Null when the system has no memory.
void* take(size_t bytes, size_t& cls, bool& reused) {
    reused = false;
    cls = class_bytes(bytes);
    if (cls == 0) return nullptr;
    State& s = state();
    void* p = nullptr;
    bool growing = false;
    {
        std::lock_guard<std::mutex> lock(*s.mu);
        if (mode_locked(s) == kOn) {
            for (size_t i = 0; i < s.entries.size(); ++i) {
                if (s.entries[i].bytes != cls) continue;
                p = s.entries[i].ptr;
                s.entries[i] = s.entries.back();
                s.entries.pop_back();
                s.retained -= cls;
                break;
            }
            growing = p == nullptr && cls > s.high_water && cls <= s.cap;
        }
        if (p != nullptr) ++s.hits;
        else ++s.misses;
    }
    if (p != nullptr) {
        reused = true;
    } else {
        p = map_fresh(cls);
        if (p == nullptr) return nullptr;
        if (growing) note_growth(cls);
    }
    SDIM_POISON(p, cls);
    SDIM_UNPOISON(p, bytes);
    return p;
}

// Moves the oldest kept buffers to `victims` until the pool holds at most `limit` bytes.  Call
// with the lock held, and unmap the victims after it is released. Only speculative trimming
// stops short of displacing the newest idle buffer, even when it alone exceeds the limit.
void evict_locked(State& s, size_t limit, std::vector<Entry>& victims, bool keep_newest = false) {
    while (s.retained > limit && s.entries.size() > (keep_newest ? 1u : 0u)) {
        size_t oldest = 0;
        for (size_t i = 1; i < s.entries.size(); ++i)
            if (s.entries[i].stamp < s.entries[oldest].stamp) oldest = i;
        victims.push_back(s.entries[oldest]);
        s.retained -= s.entries[oldest].bytes;
        s.entries[oldest] = s.entries.back();
        s.entries.pop_back();
        ++s.evicted;
    }
}

// Make room before first touch only on a new size record, not every miss in an alternating
// working set. Recheck after mapping: another thread may have set a higher record meanwhile.
void note_growth(size_t cls) {
    State& s = state();
    std::vector<Entry> victims;
    {
        std::lock_guard<std::mutex> lock(*s.mu);
        if (s.mode != kOn || cls > s.cap || cls <= s.high_water) return;
        s.high_water = cls;
        if (s.retained <= s.cap - cls || s.entries.size() < 2) return;
        try {
            victims.reserve(s.entries.size());
        } catch (const std::bad_alloc&) {
            return;  // No entries removed. The normal cap still applies on return.
        }
        evict_locked(s, s.cap - cls, victims, true);
    }
    for (const auto& v : victims) unmap(v.ptr, v.bytes);
}

// Takes back the buffer `p` of size class `cls`: the pool keeps it, in place of the buffer of the
// same class it may hold, and releases the oldest others until it holds at most the cap; a buffer
// larger than the cap, or any buffer while the pool is not on, goes back to the system.  It runs in
// a capsule's destructor, so it throws nothing: when the pool's lists cannot grow, `p` and the
// buffers already taken out of the pool go back to the system (evict_locked removes an entry only
// after it is listed as a victim, and push_back leaves the entries as they were when it throws).
void give(void* p, size_t cls) noexcept {
    State& s = state();
    SDIM_POISON(p, cls);
    std::vector<Entry> victims;
    bool kept = false;
    try {
        victims.reserve(4);
        std::lock_guard<std::mutex> lock(*s.mu);
        if (mode_locked(s) != kOn || cls > s.cap) {
            ++s.dropped;
        } else {
            for (auto& e : s.entries) {
                if (e.bytes != cls) continue;
                victims.push_back(e);   // within the reserved room
                e.ptr = p;
                e.stamp = ++s.clock;
                kept = true;
                ++s.replaced;
                break;
            }
            if (!kept) {
                evict_locked(s, s.cap - cls, victims);
                s.entries.push_back(Entry{cls, p, s.clock + 1});
                ++s.clock;
                s.retained += cls;
                kept = true;
            }
            ++s.kept;
        }
    } catch (...) {
        // Out of memory for the lists: see above.
    }
    if (!kept) unmap(p, cls);
    for (const auto& v : victims) unmap(v.ptr, v.bytes);
}

// Releases the oldest kept buffers until the pool holds at most `limit` bytes.  Call without the lock.
void trim(size_t limit) {
    State& s = state();
    std::vector<Entry> victims;
    {
        std::lock_guard<std::mutex> lock(*s.mu);
        evict_locked(s, limit, victims);
    }
    for (const auto& v : victims) unmap(v.ptr, v.bytes);
}

// In the child of a fork: the kept buffers are the parent's pages, shared copy-on-write, so the
// child lets go of them; the lock may have been held by a thread that was not copied.
void after_fork() {
    State& s = state();
    s.mu = new std::mutex;
    for (const auto& e : s.entries) unmap(e.ptr, e.bytes);
    s.entries.clear();
    s.retained = 0;
    s.high_water = 0;
}

constexpr const char* kCapsuleName = "sdim.output_buffer";

// The capsule's destructor, which may run while an exception is being raised: it sets no error.
void release_capsule(PyObject* capsule) {
    if (!PyCapsule_IsValid(capsule, kCapsuleName)) return;
    void* p = PyCapsule_GetPointer(capsule, kCapsuleName);
    const auto cls = reinterpret_cast<uintptr_t>(PyCapsule_GetContext(capsule));
    if (p != nullptr && cls != 0) give(p, static_cast<size_t>(cls));
}

// ---------------------------------------------------------------------------------------------
// NumPy, through its C API (as numpy_out.hpp reads it): an array on a buffer of ours, whose base
// is the capsule that owns the buffer.

struct Api {
    using NewFromDescr = PyObject* (*)(PyTypeObject*, PyObject*, int, const Py_ssize_t*, const Py_ssize_t*, void*,
                                       int, PyObject*);
    using SetBase = int (*)(PyObject*, PyObject*);
    PyTypeObject* array_type = nullptr;
    PyTypeObject* descr_type = nullptr;
    NewFromDescr new_from_descr = nullptr;
    SetBase set_base = nullptr;
    PyObject* dtype_fn = nullptr;
    PyObject* empty_fn = nullptr;
    PyObject* zeros_fn = nullptr;
    PyObject* s_itemsize = nullptr;
    PyObject* s_kind = nullptr;
    PyObject* s_base = nullptr;
    bool ready = false;      // numpy.dtype, empty and zeros are at hand
    bool pooled = false;     // the C API checked out: arrays on our buffers

    // The itemsize of the last dtypes seen, and whether they are numbers or bools (kind b, i, u,
    // f or c), each dtype held so that its address names it.  seen_mu guards the slots; no Python
    // code runs while it is held.
    struct Seen {
        PyObject* dtype = nullptr;
        size_t itemsize = 0;
        bool numeric = false;
    };
    static constexpr int kSeen = 16;
    Seen seen[kSeen];
    int seen_next = 0;
    std::mutex seen_mu;

    void dtype_info(PyObject* dtype, size_t& itemsize, bool& numeric) {
        {
            std::lock_guard<std::mutex> lock(seen_mu);
            for (const Seen& e : seen) {
                if (e.dtype == dtype) {
                    itemsize = e.itemsize;
                    numeric = e.numeric;
                    return;
                }
            }
        }
        itemsize = 0;
        numeric = false;
        PyObject* kind = PyObject_GetAttr(dtype, s_kind);
        PyObject* size = kind ? PyObject_GetAttr(dtype, s_itemsize) : nullptr;
        if (size == nullptr) {
            Py_XDECREF(kind);
            PyErr_Clear();
            return;
        }
        Py_ssize_t length = 0;
        const char* k = PyUnicode_Check(kind) ? PyUnicode_AsUTF8AndSize(kind, &length) : nullptr;
        const Py_ssize_t n = PyLong_AsSsize_t(size);
        Py_DECREF(kind);
        Py_DECREF(size);
        PyErr_Clear();
        numeric = k != nullptr && length == 1 && std::strchr("biufc", k[0]) != nullptr && n > 0;
        itemsize = n > 0 ? static_cast<size_t>(n) : 0;
        Py_INCREF(dtype);
        PyObject* replaced = nullptr;
        {
            std::lock_guard<std::mutex> lock(seen_mu);
            Seen& slot = seen[seen_next];
            seen_next = (seen_next + 1) % kSeen;
            replaced = slot.dtype;
            slot = Seen{dtype, itemsize, numeric};
        }
        Py_XDECREF(replaced);   // after the slot holds the new dtype, and outside the lock
    }

    // NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_WRITEABLE.
    static constexpr int kFlags = 0x0001 | 0x0100 | 0x0400;

    static char* data_of(PyObject* array) {
        return *reinterpret_cast<char**>(reinterpret_cast<char*>(array) + sizeof(PyObject));
    }

    // Only unpublished candidates are destroyed. The published API outlives every array.
    ~Api() {
        Py_XDECREF(dtype_fn);
        Py_XDECREF(empty_fn);
        Py_XDECREF(zeros_fn);
        Py_XDECREF(s_itemsize);
        Py_XDECREF(s_kind);
        Py_XDECREF(s_base);
    }

    void init() {
        PyObject* numpy = PyImport_ImportModule("numpy");
        if (numpy == nullptr) {
            PyErr_Clear();
            return;
        }
        dtype_fn = PyObject_GetAttrString(numpy, "dtype");
        empty_fn = PyObject_GetAttrString(numpy, "empty");
        zeros_fn = PyObject_GetAttrString(numpy, "zeros");
        PyObject* ndarray = PyObject_GetAttrString(numpy, "ndarray");
        Py_DECREF(numpy);
        s_itemsize = PyUnicode_InternFromString("itemsize");
        s_kind = PyUnicode_InternFromString("kind");
        s_base = PyUnicode_InternFromString("base");
        if (!(dtype_fn && empty_fn && zeros_fn && ndarray && s_itemsize && s_kind && s_base)) {
            Py_XDECREF(ndarray);
            PyErr_Clear();
            return;
        }
        PyObject* module = PyImport_ImportModule("numpy._core._multiarray_umath");
        if (module == nullptr) {
            PyErr_Clear();
            module = PyImport_ImportModule("numpy.core._multiarray_umath");
        }
        PyObject* capsule = module ? PyObject_GetAttrString(module, "_ARRAY_API") : nullptr;
        Py_XDECREF(module);
        void** api = nullptr;
        if (capsule != nullptr && PyCapsule_CheckExact(capsule))
            api = static_cast<void**>(PyCapsule_GetPointer(capsule, nullptr));
        Py_XDECREF(capsule);
        PyErr_Clear();
        // The type lives as long as NumPy, which sdim holds.
        const bool same = api != nullptr && ndarray == static_cast<PyObject*>(api[2]);
        Py_DECREF(ndarray);
        if (same) {
            array_type = static_cast<PyTypeObject*>(api[2]);
            descr_type = static_cast<PyTypeObject*>(api[3]);
            new_from_descr = reinterpret_cast<NewFromDescr>(api[94]);
            set_base = reinterpret_cast<SetBase>(api[282]);
            pooled = check();
        }
        ready = true;
    }

    // Whether an array made here on a buffer of ours is what new_array promises: an exact ndarray
    // of the dtype and shape asked for, C-contiguous and writeable, on that buffer, with the
    // capsule as base.
    bool check() {
        alignas(64) static unsigned char buffer[64];
        PyObject* name = PyUnicode_FromString("uint16");
        PyObject* dtype = name ? PyObject_CallOneArg(dtype_fn, name) : nullptr;
        Py_XDECREF(name);
        if (dtype == nullptr || !PyObject_TypeCheck(dtype, descr_type)) {
            Py_XDECREF(dtype);
            PyErr_Clear();
            return false;
        }
        PyObject* owner = PyCapsule_New(buffer, "sdim.output_check", nullptr);
        if (owner == nullptr) {
            Py_DECREF(dtype);
            PyErr_Clear();
            return false;
        }
        const Py_ssize_t dims[2] = {4, 8};
        Py_INCREF(dtype);   // stolen
        PyObject* array = new_from_descr(array_type, dtype, 2, dims, nullptr, buffer, kFlags, nullptr);
        bool good = array != nullptr && Py_TYPE(array) == array_type && data_of(array) == reinterpret_cast<char*>(buffer);
        if (good) {
            Py_INCREF(owner);   // stolen
            good = set_base(array, owner) == 0;
        }
        if (good) {
            Py_buffer view;
            good = PyObject_GetBuffer(array, &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) == 0;
            if (good) {
                good = view.buf == buffer && view.len == 64 && view.itemsize == 2 && view.ndim == 2
                       && view.shape[0] == 4 && view.shape[1] == 8;
                PyBuffer_Release(&view);
            }
        }
        PyObject* base = good ? PyObject_GetAttr(array, s_base) : nullptr;
        good = good && base == owner;
        Py_XDECREF(base);
        PyObject* got = good ? PyObject_GetAttrString(array, "dtype") : nullptr;
        good = good && got == dtype;
        Py_XDECREF(got);
        Py_XDECREF(array);
        Py_DECREF(owner);
        Py_DECREF(dtype);
        PyErr_Clear();
        return good;
    }
};

Api* api() {
    // A circuit can load the extension without using NumPy. Import on the first
    // allocation, outside any lock: Python may release and reacquire the GIL.
    static std::atomic<Api*> published{nullptr};
    Api* current = published.load();
    if (current) return current;
    std::unique_ptr<Api> candidate(new (std::nothrow) Api);
    if (!candidate) {
        PyErr_NoMemory();
        return nullptr;
    }
    candidate->init();
    if (!candidate->ready) {
        PyErr_SetString(PyExc_ImportError, "sdim._native needs NumPy");
        return nullptr;
    }
    if (published.compare_exchange_strong(current, candidate.get())) return candidate.release();
    return current;
}

// numpy.empty(shape, dtype) or numpy.zeros(shape, dtype) of the shape dims[0 .. nd).
PyObject* numpy_alloc(Api& np, PyObject* dtype, int nd, const Py_ssize_t* dims, bool zeroed) {
    PyObject* shape = PyTuple_New(nd);
    if (shape == nullptr) return nullptr;
    for (int i = 0; i < nd; ++i) {
        PyObject* n = PyLong_FromSsize_t(dims[i]);
        if (n == nullptr) {
            Py_DECREF(shape);
            return nullptr;
        }
        PyTuple_SET_ITEM(shape, i, n);
    }
    PyObject* args[2] = {shape, dtype};
    PyObject* array = PyObject_Vectorcall(zeroed ? np.zeros_fn : np.empty_fn, args, 2, nullptr);
    Py_DECREF(shape);
    return array;
}

// The shape of numpy.empty's first argument: an integer or a sequence of at most 32 integers, none
// negative.  False with a Python error set otherwise.
bool read_shape(PyObject* shape, Py_ssize_t* dims, int& nd) {
    constexpr int kMaxDims = 32;
    if (PyLong_Check(shape) || !PySequence_Check(shape)) {
        PyObject* index = PyNumber_Index(shape);
        if (index == nullptr) return false;
        dims[0] = PyLong_AsSsize_t(index);
        Py_DECREF(index);
        if (dims[0] == -1 && PyErr_Occurred()) return false;
        nd = 1;
    } else {
        PyObject* seq = PySequence_Fast(shape, "shape must be an integer or a sequence of integers");
        if (seq == nullptr) return false;
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
        if (n > kMaxDims) {
            Py_DECREF(seq);
            PyErr_Format(PyExc_ValueError, "an array has at most %d dimensions, not %zd", kMaxDims, n);
            return false;
        }
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* index = PyNumber_Index(PySequence_Fast_GET_ITEM(seq, i));
            if (index == nullptr) {
                Py_DECREF(seq);
                return false;
            }
            dims[i] = PyLong_AsSsize_t(index);
            Py_DECREF(index);
            if (dims[i] == -1 && PyErr_Occurred()) {
                Py_DECREF(seq);
                return false;
            }
        }
        Py_DECREF(seq);
        nd = static_cast<int>(n);
    }
    for (int i = 0; i < nd; ++i) {
        if (dims[i] < 0) {
            PyErr_SetString(PyExc_ValueError, "negative dimensions are not allowed");
            return false;
        }
    }
    return true;
}

PyObject* new_array_from(PyObject* shape, PyObject* dtype, bool zeroed, bool* warm) {
    if (warm != nullptr) *warm = false;
    Api* current = api();
    if (!current) return nullptr;
    Api& np = *current;
    Py_ssize_t dims[32];
    int nd = 0;
    if (!read_shape(shape, dims, nd)) {
        // A shape read_shape does not take (a dimension beyond Py_ssize_t, more than 32 of them, a
        // negative one or no integer): numpy.empty or numpy.zeros itself, which raises its own
        // error, the one the call raises without the extension.
        PyErr_Clear();
        PyObject* args[2] = {shape, dtype};
        return PyObject_Vectorcall(zeroed ? np.zeros_fn : np.empty_fn, args, 2, nullptr);
    }
    PyObject* descr = nullptr;
    if (np.descr_type != nullptr && PyObject_TypeCheck(dtype, np.descr_type)) {
        descr = dtype;
        Py_INCREF(descr);
    } else {
        descr = PyObject_CallOneArg(np.dtype_fn, dtype);
        if (descr == nullptr) return nullptr;
    }
    PyObject* array = new_array(descr, nd, dims, zeroed, warm);
    Py_DECREF(descr);
    return array;
}

}  // namespace

PyObject* new_array(PyObject* dtype, int nd, const Py_ssize_t* dims, bool zeroed, bool* warm) {
    if (warm != nullptr) *warm = false;
    Api* current = api();
    if (!current) return nullptr;
    Api& np = *current;
    // Only numbers and bools: an array of objects must not start on recycled bytes.
    bool numeric = false;
    size_t itemsize = 0;
    if (np.pooled && PyObject_TypeCheck(dtype, np.descr_type)) np.dtype_info(dtype, itemsize, numeric);
    size_t bytes = numeric ? itemsize : 0;
    for (int i = 0; i < nd && bytes != 0; ++i) {
        const auto n = static_cast<size_t>(dims[i]);
        if (n != 0 && bytes > SIZE_MAX / n) {
            bytes = 0;   // numpy.empty reports it
            numeric = false;
            break;
        }
        bytes *= n;
    }
    if (!numeric) return numpy_alloc(np, dtype, nd, dims, zeroed);
    // Below kMinBytes, with the pool off, and for zeros above kZeroedMaxBytes with the pool on,
    // NumPy allocates the buffer as numpy.empty and numpy.zeros do (numpy.zeros itself for a large
    // array, whose calloc may give lazily zeroed pages).
    int mode = bytes < kMinBytes ? kOff : current_mode();
    if (mode == kOn && zeroed && bytes > kZeroedMaxBytes) mode = kOff;
    if (mode == kOff) {
        if (zeroed && bytes >= kMinBytes) return numpy_alloc(np, dtype, nd, dims, true);
        Py_INCREF(dtype);   // stolen
        PyObject* array = np.new_from_descr(np.array_type, dtype, nd, dims, nullptr, nullptr, 0, nullptr);
        if (array != nullptr && zeroed && bytes != 0) std::memset(Api::data_of(array), 0, bytes);
        return array;
    }
    size_t cls = 0;
    bool reused = false;
    void* p = take(bytes, cls, reused);
    // No memory from the system: NumPy tries, and raises its own MemoryError if it fails too.
    if (p == nullptr) return numpy_alloc(np, dtype, nd, dims, zeroed);
    if (zeroed && reused) {
        std::memset(p, 0, bytes);
    } else if (!zeroed) {
        const int poison = state().poison.load(std::memory_order_relaxed);
        if (poison >= 0) std::memset(p, poison, bytes);
    }
    PyObject* owner = PyCapsule_New(p, kCapsuleName, release_capsule);
    if (owner == nullptr) {
        give(p, cls);
        return nullptr;
    }
    if (PyCapsule_SetContext(owner, reinterpret_cast<void*>(static_cast<uintptr_t>(cls))) != 0) {
        Py_DECREF(owner);   // with no context the destructor leaves the buffer alone
        give(p, cls);
        return nullptr;
    }
    Py_INCREF(dtype);   // stolen
    PyObject* array = np.new_from_descr(np.array_type, dtype, nd, dims, nullptr, p, Api::kFlags, nullptr);
    if (array == nullptr) {
        Py_DECREF(owner);
        return nullptr;
    }
    if (np.set_base(array, owner) != 0) {   // steals owner, also on failure
        Py_DECREF(array);
        return nullptr;
    }
    if (warm != nullptr) *warm = reused;
    return array;
}

void bind_output_pool_impl(nb::module_& m) {
    m.def("output_array", [](nb::handle shape, nb::handle dtype, bool zeroed) {
        PyObject* array = new_array_from(shape.ptr(), dtype.ptr(), zeroed, nullptr);
        if (array == nullptr) throw nb::python_error();
        return nb::steal(array);
    }, "shape"_a, "dtype"_a, "zeroed"_a,
       "sdim._backend.output_empty (zeroed False) or output_zeros (zeroed True): a new C-contiguous array, "
       "from the output pool when it has at least 64 KiB.");

    m.def("output_array_warm", [](nb::handle shape, nb::handle dtype, bool zeroed) {
        bool warm = false;
        PyObject* array = new_array_from(shape.ptr(), dtype.ptr(), zeroed, &warm);
        if (array == nullptr) throw nb::python_error();
        return nb::make_tuple(nb::steal(array), warm);
    }, "shape"_a, "dtype"_a, "zeroed"_a,
       "output_array, and whether every page of its buffer was touched before (a buffer from the pool).");

    // These two copy the state under the lock and make Python objects only after it is released:
    // making one can run the garbage collector, which can free a pooled array, whose capsule then
    // takes the lock in give().
    m.def("_output_pool_stats", [] {
        State& s = state();
        int mode = 0;
        size_t cap = 0, retained = 0, buffers = 0;
        uint64_t counts[6] = {};
        {
            std::lock_guard<std::mutex> lock(*s.mu);
            mode = mode_locked(s);
            cap = s.cap;
            retained = s.retained;
            buffers = s.entries.size();
            const uint64_t now[6] = {s.hits, s.misses, s.kept, s.replaced, s.evicted, s.dropped};
            std::copy(now, now + 6, counts);
        }
        nb::dict out;
        out["mode"] = mode_name(mode);
        out["cap"] = cap;
        out["retained_bytes"] = retained;
        out["retained_buffers"] = buffers;
        out["hits"] = counts[0];
        out["misses"] = counts[1];
        out["kept"] = counts[2];
        out["replaced"] = counts[3];
        out["evicted"] = counts[4];
        out["dropped"] = counts[5];
        out["min_bytes"] = kMinBytes;
        out["zeroed_max_bytes"] = kZeroedMaxBytes;
        return out;
    }, "The output pool's state and counters, for tests: mode, cap, retained bytes and buffers, ...");

    m.def("_output_pool_class", [](size_t bytes) { return class_bytes(bytes); }, "bytes"_a,
          "The size class of a buffer of `bytes` bytes, for tests.");

    m.def("_output_pool_configure", [](nb::handle mode, nb::handle cap) {
        State& s = state();
        int chosen = -1;
        if (!mode.is_none()) {
            const std::string name = nb::cast<std::string>(mode);
            chosen = name == "on" ? kOn : name == "off" ? kOff : name == "fresh" ? kFresh : -1;
            if (chosen < 0) throw nb::value_error("mode must be \"on\", \"off\" or \"fresh\"");
        }
        const bool new_cap = !cap.is_none();
        const size_t cap_bytes = new_cap ? nb::cast<size_t>(cap) : 0;
        int mode_before = 0;
        size_t cap_before = 0, limit = 0;
        {
            std::lock_guard<std::mutex> lock(*s.mu);
            mode_before = mode_locked(s);
            cap_before = s.cap;
            if (chosen >= 0) s.mode = chosen;
            if (new_cap) s.cap = cap_bytes;
            if (s.mode != mode_before || s.cap != cap_before) s.high_water = 0;
            limit = s.mode == kOn ? s.cap : 0;
        }
        trim(limit);
        return nb::make_tuple(mode_name(mode_before), cap_before);
    }, "mode"_a = nb::none(), "cap"_a = nb::none(),
       "For tests: sets the mode (\"on\", \"off\" or \"fresh\", as SDIM_OUTPUT_POOL picks) and the cap in bytes "
       "(None keeps either), releasing what no longer fits; returns the (mode, cap) before.");

    m.def("_output_pool_poison", [](int byte) {
        if (byte < -1 || byte > 255) throw nb::value_error("byte must be in -1 .. 255");
        return state().poison.exchange(byte);
    }, "byte"_a,
       "For tests: fills every pooled array of output_empty with `byte` (0 .. 255) before it is handed out, "
       "pool on or off; -1 stops. Returns the byte before.");

    m.def("_output_pool_after_fork", [] { after_fork(); },
          "Lets go of the kept buffers in a forked child (registered with os.register_at_fork).");

    nb::module_ os = nb::module_::import_("os");
    if (nb::hasattr(os, "register_at_fork"))
        os.attr("register_at_fork")("after_in_child"_a = m.attr("_output_pool_after_fork"));
}

}  // namespace output_pool

void bind_output_pool(nb::module_& m) { output_pool::bind_output_pool_impl(m); }

}  // namespace sdim_native
