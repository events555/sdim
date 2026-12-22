// Reads a whole xdem file, or a plain Stim DEM, into flat arrays.
//
// Only the canonical spelling is read here: ASCII, one space between tokens, no detector shift,
// repeat block, tag or separator. Anything else, and every file that the reader of
// sdim/_magic_xdem.py would refuse, returns None, so that reader reports it in its own words.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "numpy_out.hpp"
#include "xdem_read.hpp"
#include "xdem_text.hpp"

namespace nb = nanobind;

namespace {

using sdim_native::XdemProbabilities;
using sdim_native::xdem_index;
using sdim_native::xdem_probability;

// Rows of indices, one after another.
struct Csr {
    std::vector<int64_t> ptr{0}, val;
    void close() { ptr.push_back(static_cast<int64_t>(val.size())); }
};

struct Axis {
    int sign = 0;
    std::vector<int64_t> img, gauge, hidden;
};

struct Parsed {
    bool extended = false;
    int nd = 0, no = 0, gauge = 0, hidden = 0, tc = 0;
    std::vector<Axis> axes;
    std::vector<double> p;
    Csr targets;
    // The lines with an x, rot or late field: their indices and the three fields. A rotation is
    // 2 * axis + (1 for a minus sign).
    std::vector<int64_t> special;
    Csr x, rot, late;
    std::vector<std::string_view> comments;           // the lines with "xdem absorbed"
    std::vector<std::pair<int64_t, std::string>> coords;  // of a plain DEM, in file order
    int64_t max_det = -1, max_obs = -1;
};

bool starts(const char* at, const char* end, std::string_view word) {
    return std::string_view(at, static_cast<size_t>(end - at)).starts_with(word);
}

bool header_count(const char*& at, const char* end, std::string_view name, int& value) {
    if (!starts(at, end, name)) return false;
    at += name.size();
    return xdem_index(at, end, INT32_MAX, value);
}

bool header(const char* at, const char* end, Parsed& out) {
    if (!header_count(at, end, "xdem 1 detectors ", out.nd) || !header_count(at, end, " observables ", out.no) ||
        !header_count(at, end, " gauge ", out.gauge) || !header_count(at, end, " hidden ", out.hidden) ||
        !header_count(at, end, " tc ", out.tc))
        return false;
    out.extended = true;
    return at == end && out.no <= INT32_MAX - out.nd;
}

bool axis(const char* at, const char* end, Parsed& out) {
    int id;
    if (!xdem_index(at, end, INT32_MAX, id) || static_cast<size_t>(id) != out.axes.size()) return false;
    Axis row;
    if (starts(at, end, " sign -")) {
        row.sign = 1;
        at += 7;
    }
    int field = 0;
    int64_t prev = -1;
    while (at < end) {
        if (*at++ != ' ' || at == end) return false;
        const int next = starts(at, end, "img ") ? 1 : starts(at, end, "gauge ") ? 2
                       : starts(at, end, "hidden ") ? 3 : 0;
        if (next) {
            if (next <= field || (field && prev < 0)) return false;
            field = next;
            prev = -1;
            at += field == 1 ? 3 : field == 2 ? 5 : 6;
            continue;
        }
        const char kind = *at++;
        int64_t column;
        int j;
        if (field == 1 && (kind == 'D' || kind == 'L')) {
            if (!xdem_index(at, end, kind == 'D' ? out.nd : out.no, j)) return false;
            column = kind == 'L' ? int64_t{out.nd} + j : j;
        } else if ((field == 2 && kind == 'g') || (field == 3 && kind == 'h')) {
            if (!xdem_index(at, end, field == 2 ? out.gauge : out.hidden, j)) return false;
            column = j;
        } else {
            return false;
        }
        if (column <= prev) return false;
        (field == 1 ? row.img : field == 2 ? row.gauge : row.hidden).push_back(column);
        prev = column;
    }
    if (prev < 0) return false;
    out.axes.push_back(std::move(row));
    return true;
}

// The observables of a plain DEM take their columns after the last detector, which is known
// only at the end of the file. Until then they are kept above every detector.
constexpr int64_t kLogical = int64_t{1} << 40;

bool error(const char* at, const char* end, Parsed& out, XdemProbabilities& cache, const XdemProbabilities* use,
           std::vector<int64_t>& row) {
    double p;
    at = xdem_probability(std::string_view(at, static_cast<size_t>(end - at)), p,
                          use ? &cache : nullptr);
    if (!at) return false;
    row.clear();
    bool sorted = true;
    while (end - at >= 3 && at[0] == ' ' && (at[1] == 'D' || at[1] == 'L')) {
        const bool det = at[1] == 'D';
        at += 2;
        int j;
        if (!xdem_index(at, end, !out.extended ? INT32_MAX : det ? out.nd : out.no, j)) return false;
        int64_t column = j;
        if (!out.extended) {
            int64_t& top = det ? out.max_det : out.max_obs;
            top = std::max<int64_t>(top, j);
            if (!det) column += kLogical;
        } else if (!det) {
            column += out.nd;
        }
        if (!row.empty() && column <= row.back()) sorted = false;
        row.push_back(column);
    }
    if (!sorted) {   // a repeated target cancels
        std::sort(row.begin(), row.end());
        size_t kept = 0;
        for (size_t i = 0; i < row.size();) {
            size_t j = i + 1;
            while (j < row.size() && row[j] == row[i]) ++j;
            if ((j - i) % 2) row[kept++] = row[i];
            i = j;
        }
        row.resize(kept);
    }
    if (at != end) {
        const int n_axes = static_cast<int>(out.axes.size());
        if (!out.extended) return false;
        int field = 0;
        int64_t prev = -1;
        while (at < end) {
            if (*at++ != ' ' || at == end) return false;
            const int next = starts(at, end, "x ") ? 1 : starts(at, end, "rot ") ? 2
                           : starts(at, end, "late ") ? 3 : 0;
            if (next) {
                if (next <= field || (field && prev < 0)) return false;
                field = next;
                prev = -1;
                at += field == 1 ? 1 : field == 2 ? 3 : 4;
                continue;
            }
            if (!field) return false;
            int minus = 0;
            if (field != 1) {
                if (*at != '+' && *at != '-') return false;
                minus = *at++ == '-';
            }
            int j;
            if (at == end || *at++ != 'Q' || !xdem_index(at, end, n_axes, j) || j <= prev) return false;
            if (field == 1) out.x.val.push_back(j);
            else (field == 2 ? out.rot : out.late).val.push_back(2 * int64_t{j} + minus);
            prev = j;
        }
        if (prev < 0) return false;
        out.special.push_back(static_cast<int64_t>(out.p.size()));
        out.x.close();
        out.rot.close();
        out.late.close();
    }
    out.p.push_back(p);
    out.targets.val.insert(out.targets.val.end(), row.begin(), row.end());
    out.targets.close();
    return true;
}

// [+-]?(digits[.digits*] | .digits)([eE][+-]?digits)?, the whole of [at, end).
bool real_number(const char* at, const char* end) {
    auto digits = [&] {
        const char* first = at;
        while (at != end && *at >= '0' && *at <= '9') ++at;
        return at != first;
    };
    if (at != end && (*at == '+' || *at == '-')) ++at;
    const bool whole = digits();
    if (at != end && *at == '.') {
        ++at;
        if (!digits() && !whole) return false;
    } else if (!whole) {
        return false;
    }
    if (at != end && (*at == 'e' || *at == 'E')) {
        ++at;
        if (at != end && (*at == '+' || *at == '-')) ++at;
        if (!digits()) return false;
    }
    return at == end;
}

// The arguments of a detector line as Stim prints coordinates: "%.19g" of each, joined by ", ".
bool coordinates(const char* at, const char* end, std::string& out) {
    out.clear();
    if (std::string_view(at, static_cast<size_t>(end - at)).find_first_not_of(' ') == std::string_view::npos)
        return true;
    std::string number;
    while (true) {
        const char* comma = std::find(at, end, ',');
        const char* first = at;
        const char* last = comma;
        while (first != last && *first == ' ') ++first;
        while (last != first && last[-1] == ' ') --last;
        if (!real_number(first, last)) return false;
        number.assign(first, last);
        const double value = PyOS_string_to_double(number.c_str(), nullptr, nullptr);
        if (PyErr_Occurred()) throw nb::python_error();
        char* text = PyOS_double_to_string(value + 0.0, 'g', 19, 0, nullptr);
        if (!text) throw nb::python_error();
        if (!out.empty()) out += ", ";
        out += text;
        PyMem_Free(text);
        if (comma == end) return true;
        at = comma + 1;
    }
}

bool detector(const char* at, const char* end, Parsed& out, std::string& text) {
    text.clear();
    if (at != end && *at == '(') {
        const char* close = std::find(at + 1, end, ')');
        if (close == end || !coordinates(at + 1, close, text)) return false;
        at = close + 1;
    }
    if (end - at < 3 || at[0] != ' ' || at[1] != 'D') return false;
    at += 2;
    int j;
    if (!xdem_index(at, end, out.extended ? out.nd : INT32_MAX, j) || at != end) return false;
    out.max_det = std::max<int64_t>(out.max_det, j);
    if (!out.extended && !text.empty()) out.coords.emplace_back(j, text);
    return true;
}

bool observable(const char* at, const char* end, Parsed& out) {
    int j;
    if (!xdem_index(at, end, out.extended ? out.no : INT32_MAX, j) || at != end) return false;
    out.max_obs = std::max<int64_t>(out.max_obs, j);
    return true;
}

// No byte outside ASCII and no control character but the newline. Whole blocks are tested at
// once, so the loop over a block has no branch.
bool plain_bytes(std::string_view data) {
    unsigned bad = 0;
    size_t i = 0;
    for (; i + 64 <= data.size(); i += 64)
        for (size_t j = 0; j < 64; ++j) {
            const unsigned char c = static_cast<unsigned char>(data[i + j]);
            bad |= static_cast<unsigned>((static_cast<unsigned char>(c - 0x20) >= 0x60) & (c != '\n'));
        }
    for (; i < data.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(data[i]);
        bad |= static_cast<unsigned>((static_cast<unsigned char>(c - 0x20) >= 0x60) & (c != '\n'));
    }
    return !bad;
}

bool parse(std::string_view data, Parsed& out) {
    if (!plain_bytes(data)) return false;
    XdemProbabilities cache;
    const XdemProbabilities* use = data.size() >= 1024 ? &cache : nullptr;
    std::vector<int64_t> row;
    std::string text;
    bool significant = false;
    const char* at = data.data();
    const char* const stop = at + data.size();
    while (at != stop) {
        const char* end = static_cast<const char*>(std::memchr(at, '\n', static_cast<size_t>(stop - at)));
        if (!end) end = stop;
        const char* line = at;
        at = end == stop ? stop : end + 1;
        if (out.p.size() == 512 && data.size() >= (size_t{1} << 20)) {
            // Room for the rest, at the sizes of the lines so far, so the columns are not moved.
            const size_t expected = data.size() / (static_cast<size_t>(line - data.data()) / 512 + 1) + 512;
            out.p.reserve(expected);
            out.targets.ptr.reserve(expected + 1);
            out.targets.val.reserve(expected * (out.targets.val.size() / 512 + 1));
        }
        const char* body = line;
        while (body != end && *body == ' ') ++body;
        if (body == end) continue;
        if (*body == '#') {
            if (std::string_view(line, static_cast<size_t>(end - line)).find("xdem absorbed") != std::string_view::npos)
                out.comments.emplace_back(line, static_cast<size_t>(end - line));
            continue;
        }
        const bool first = !significant;
        significant = true;
        if (starts(line, end, "error(")) {
            // A file of mostly distinct probabilities does not pay for a hash on every line.
            if (out.p.size() == 512 && cache.hits < 64) use = nullptr;
            if (!error(line, end, out, cache, use, row)) return false;
        } else if (starts(line, end, "axis Q")) {
            if (!out.extended || !out.p.empty() || !axis(line + 6, end, out)) return false;
        } else if (starts(line, end, "detector(") || starts(line, end, "detector ")) {
            if (!detector(line + 8, end, out, text)) return false;
        } else if (starts(line, end, "logical_observable L")) {
            if (!observable(line + 20, end, out)) return false;
        } else if (!first || !header(line, end, out)) {
            return false;
        }
    }
    return significant;
}

// out ^= other, both strictly increasing.
void add(std::vector<int64_t>& out, const std::vector<int64_t>& other, std::vector<int64_t>& scratch) {
    scratch.clear();
    std::set_symmetric_difference(out.begin(), out.end(), other.begin(), other.end(), std::back_inserter(scratch));
    out.swap(scratch);
}

// The reader's two checks on a whole file (xtim's check_header_rank and check_operators): no
// relation of the gauge rows keeps a readout image, and every x field has an even overlap with
// each relation of the gauge and hidden rows.
bool operators_ok(const Parsed& out) {
    const size_t n = out.axes.size();
    if (!n) return true;
    const size_t words = (n + 63) / 64;
    struct Row {
        std::vector<int64_t> gauge, hidden, img;
        std::vector<uint64_t> comb;
    };
    std::map<int64_t, Row> gauge, hidden;
    std::vector<std::vector<uint64_t>> kernel;
    std::vector<int64_t> scratch;
    auto combine = [words](std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
        for (size_t i = 0; i < words; ++i) a[i] ^= b[i];
    };
    for (size_t a = 0; a < n; ++a) {
        Row row{out.axes[a].gauge, out.axes[a].hidden, out.axes[a].img, std::vector<uint64_t>(words)};
        row.comb[a >> 6] = uint64_t{1} << (a & 63);
        bool stored = false;
        while (!row.gauge.empty()) {
            auto found = gauge.find(row.gauge.front());
            if (found == gauge.end()) {
                const int64_t pivot = row.gauge.front();
                gauge.emplace(pivot, std::move(row));
                stored = true;
                break;
            }
            add(row.gauge, found->second.gauge, scratch);
            add(row.hidden, found->second.hidden, scratch);
            add(row.img, found->second.img, scratch);
            combine(row.comb, found->second.comb);
        }
        if (stored) continue;
        if (!row.img.empty()) return false;
        while (!row.hidden.empty()) {
            auto found = hidden.find(row.hidden.front());
            if (found == hidden.end()) {
                const int64_t pivot = row.hidden.front();
                hidden.emplace(pivot, std::move(row));
                stored = true;
                break;
            }
            add(row.hidden, found->second.hidden, scratch);
            combine(row.comb, found->second.comb);
        }
        if (!stored) kernel.push_back(std::move(row.comb));
    }
    if (kernel.empty()) return true;
    // Transposed: one word per 64 relations for every axis.
    const size_t width = (kernel.size() + 63) / 64;
    std::vector<uint64_t> columns(n * width);
    for (size_t k = 0; k < kernel.size(); ++k)
        for (size_t a = 0; a < n; ++a)
            if ((kernel[k][a >> 6] >> (a & 63)) & 1) columns[a * width + (k >> 6)] |= uint64_t{1} << (k & 63);
    std::vector<uint64_t> syndrome(width);
    for (size_t s = 0; s < out.special.size(); ++s) {
        std::fill(syndrome.begin(), syndrome.end(), 0);
        for (int64_t i = out.x.ptr[s]; i < out.x.ptr[s + 1]; ++i)
            for (size_t w = 0; w < width; ++w) syndrome[w] ^= columns[out.x.val[i] * width + w];
        for (uint64_t word : syndrome)
            if (word) return false;
    }
    return true;
}

nb::object steal(PyObject* object) {
    if (!object) throw nb::python_error();
    return nb::steal(object);
}

// The axes as one run of int64: for each, the sign, then the length and values of img, gauge
// and hidden.
nb::bytes pack_axes(const std::vector<Axis>& axes) {
    std::vector<int64_t> flat;
    for (const Axis& row : axes) {
        flat.push_back(row.sign);
        for (const auto* set : {&row.img, &row.gauge, &row.hidden}) {
            flat.push_back(static_cast<int64_t>(set->size()));
            flat.insert(flat.end(), set->begin(), set->end());
        }
    }
    return nb::bytes(flat.data(), flat.size() * sizeof(int64_t));
}

// The XdemAxis objects of pack_axes, filled without a call of their constructor.
nb::list xdem_axes(nb::bytes packed, nb::handle type) {
    if (!PyType_Check(type.ptr()) || packed.size() % sizeof(int64_t))
        throw nb::value_error("xdem_axes: inconsistent arguments");
    std::vector<int64_t> flat(packed.size() / sizeof(int64_t));
    if (!flat.empty()) std::memcpy(flat.data(), packed.c_str(), packed.size());
    PyTypeObject* cls = reinterpret_cast<PyTypeObject*>(type.ptr());
    nb::str sign("sign"), img("img"), gauge("gauge"), hidden("hidden");
    auto set = [](nb::handle object, nb::handle name, nb::handle value) {
        if (PyObject_GenericSetAttr(object.ptr(), name.ptr(), value.ptr()) < 0) throw nb::python_error();
    };
    size_t at = 0;
    auto next = [&] {
        if (at == flat.size()) throw nb::value_error("xdem_axes: truncated axes");
        return flat[at++];
    };
    auto group = [&] {
        nb::object made = steal(PyFrozenSet_New(nullptr));
        for (int64_t count = next(); count > 0; --count) {
            nb::object number = steal(PyLong_FromLongLong(next()));
            if (PySet_Add(made.ptr(), number.ptr()) < 0) throw nb::python_error();
        }
        return made;
    };
    nb::list axes;
    while (at != flat.size()) {
        nb::object made = steal(cls->tp_alloc(cls, 0));
        set(made, sign, nb::int_(next()));
        set(made, img, group());
        set(made, gauge, group());
        set(made, hidden, group());
        axes.append(made);
    }
    return axes;
}

nb::object array(std::vector<int64_t>& values) { return sdim_native::numpy_array(std::move(values)); }

// None, or (header, axes, comments, p, ptr, idx, special, coords): header is
// (extended, nd, no, gauge, hidden, tc), axes is (their number, pack_axes), and special is None or
// (lines, x_ptr, x, rot_ptr, rot, late_ptr, late).
nb::object xdem_read(nb::bytes data) {
    Parsed out;
    if (!parse(std::string_view(data.c_str(), data.size()), out)) return nb::none();
    if (out.extended) {
        if (static_cast<size_t>(out.tc) > out.p.size() || !operators_ok(out)) return nb::none();
    } else {
        const int64_t nd = out.max_det + 1, no = out.max_obs + 1;
        if (nd + no > INT32_MAX) return nb::none();
        out.nd = static_cast<int>(nd);
        out.no = static_cast<int>(no);
        for (int64_t& column : out.targets.val)
            if (column >= kLogical) column += nd - kLogical;
    }
    nb::tuple head = nb::make_tuple(out.extended, out.nd, out.no, out.gauge, out.hidden, out.tc);
    nb::tuple axes = nb::make_tuple(out.axes.size(), pack_axes(out.axes));
    nb::list comments;
    for (std::string_view line : out.comments) comments.append(nb::str(line.data(), line.size()));
    nb::dict coords;
    for (const auto& [detector, text] : out.coords)
        coords[nb::int_(detector)] = nb::str(text.data(), text.size());
    nb::object special = nb::none();
    if (!out.special.empty())
        special = nb::make_tuple(array(out.special), array(out.x.ptr), array(out.x.val), array(out.rot.ptr),
                                 array(out.rot.val), array(out.late.ptr), array(out.late.val));
    nb::object p = sdim_native::numpy_array(std::move(out.p));
    return nb::make_tuple(head, axes, comments, p, array(out.targets.ptr), array(out.targets.val), special, coords);
}

using Indices = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Weights = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// The arrays of xdem_read as XdemLine objects: every line in a list, or, with `lines` false, only
// the special lines in a dict {line index: XdemLine}. The arrays must be those that xdem_read gave.
nb::object xdem_lines(Weights p, Indices ptr, Indices idx, nb::object special, nb::handle line_type, bool lines) {
    const size_t n = p.shape(0);
    if (ptr.shape(0) != n + 1) throw nb::value_error("xdem_lines: inconsistent buffer sizes");
    Indices where, x_ptr, x, rot_ptr, rot, late_ptr, late;
    size_t count = 0;
    if (!special.is_none()) {
        nb::tuple row = nb::cast<nb::tuple>(special);
        where = nb::cast<Indices>(row[0]);
        x_ptr = nb::cast<Indices>(row[1]);
        x = nb::cast<Indices>(row[2]);
        rot_ptr = nb::cast<Indices>(row[3]);
        rot = nb::cast<Indices>(row[4]);
        late_ptr = nb::cast<Indices>(row[5]);
        late = nb::cast<Indices>(row[6]);
        count = where.shape(0);
        if (x_ptr.shape(0) != count + 1 || rot_ptr.shape(0) != count + 1 || late_ptr.shape(0) != count + 1)
            throw nb::value_error("xdem_lines: inconsistent buffer sizes");
    }
    auto check = [](int64_t first, int64_t last, size_t size) {
        if (first < 0 || last < first || static_cast<uint64_t>(last) > size)
            throw nb::value_error("xdem_lines: invalid range");
    };
    // Column numbers are shared between the rows.
    std::vector<nb::object> numbers;
    auto number = [&numbers](int64_t value) -> nb::object {
        if (value < 0 || value >= 65536) return steal(PyLong_FromLongLong(value));
        if (static_cast<size_t>(value) >= numbers.size()) numbers.resize(static_cast<size_t>(value) + 1);
        nb::object& slot = numbers[static_cast<size_t>(value)];
        if (!slot.is_valid()) slot = steal(PyLong_FromLongLong(value));
        return slot;
    };
    auto set = [&](const int64_t* values, int64_t first, int64_t last) {
        nb::object made = steal(PyFrozenSet_New(nullptr));
        for (int64_t i = first; i < last; ++i)
            if (PySet_Add(made.ptr(), number(values[i]).ptr()) < 0) throw nb::python_error();
        return made;
    };
    auto signs = [&](const Indices& offsets, const Indices& values, size_t s) {
        const int64_t first = offsets.data()[s], last = offsets.data()[s + 1];
        check(first, last, values.shape(0));
        nb::object made = steal(PyDict_New());
        for (int64_t i = first; i < last; ++i) {
            const int64_t value = values.data()[i];
            nb::object sign = steal(PyLong_FromLong(value & 1 ? -1 : 1));
            if (PyDict_SetItem(made.ptr(), number(value >> 1).ptr(), sign.ptr()) < 0) throw nb::python_error();
        }
        return made;
    };
    nb::list every;
    nb::dict some;
    size_t s = 0;
    for (size_t i = 0; i < n; ++i) {
        const bool extra = s < count && where.data()[s] == static_cast<int64_t>(i);
        if (!extra && !lines) continue;
        const int64_t first = ptr.data()[i], last = ptr.data()[i + 1];
        check(first, last, idx.shape(0));
        nb::object weight = steal(PyFloat_FromDouble(p.data()[i]));
        nb::object targets = set(idx.data(), first, last);
        nb::object made;
        if (extra) {
            const int64_t a = x_ptr.data()[s], b = x_ptr.data()[s + 1];
            check(a, b, x.shape(0));
            nb::object flips = set(x.data(), a, b);
            nb::object plus = signs(rot_ptr, rot, s), after = signs(late_ptr, late, s);
            PyObject* args[] = {weight.ptr(), targets.ptr(), flips.ptr(), plus.ptr(), after.ptr()};
            made = steal(PyObject_Vectorcall(line_type.ptr(), args, 5, nullptr));
            ++s;
        } else {
            PyObject* args[] = {weight.ptr(), targets.ptr()};
            made = steal(PyObject_Vectorcall(line_type.ptr(), args, 2, nullptr));
        }
        if (lines) every.append(made);
        else some[nb::int_(i)] = made;
    }
    if (lines) return every;
    return some;
}

// (e_ptr, e_axis, e_val, x_ptr, x) of XdemModel._kernel_tables from the special arrays of
// xdem_read: the nonzero E_a = rot + late mod 4 of each of the n lines, by increasing axis, and
// the x fields of every line.
nb::object xdem_exponents(size_t n, nb::tuple special) {
    const Indices where = nb::cast<Indices>(special[0]), x_ptr = nb::cast<Indices>(special[1]),
                  x = nb::cast<Indices>(special[2]), rot_ptr = nb::cast<Indices>(special[3]),
                  rot = nb::cast<Indices>(special[4]), late_ptr = nb::cast<Indices>(special[5]),
                  late = nb::cast<Indices>(special[6]);
    const size_t count = where.shape(0);
    if (x_ptr.shape(0) != count + 1 || rot_ptr.shape(0) != count + 1 || late_ptr.shape(0) != count + 1)
        throw nb::value_error("xdem_exponents: inconsistent buffer sizes");
    auto check = [](const Indices& ptr, const Indices& values, size_t s) {
        const int64_t first = ptr.data()[s], last = ptr.data()[s + 1];
        if (first < 0 || last < first || static_cast<uint64_t>(last) > values.shape(0))
            throw nb::value_error("xdem_exponents: invalid range");
    };
    std::vector<int64_t> e_ptr(n + 1), e_axis, e_val, flips(n + 1);
    int64_t previous = -1;
    for (size_t s = 0; s < count; ++s) {
        const int64_t line = where.data()[s];
        if (line <= previous || static_cast<uint64_t>(line) >= n)
            throw nb::value_error("xdem_exponents: invalid line");
        previous = line;
        check(x_ptr, x, s);
        check(rot_ptr, rot, s);
        check(late_ptr, late, s);
        flips[line + 1] = x_ptr.data()[s + 1] - x_ptr.data()[s];
        int64_t i = rot_ptr.data()[s], k = late_ptr.data()[s];
        const int64_t i_end = rot_ptr.data()[s + 1], k_end = late_ptr.data()[s + 1];
        const size_t before = e_axis.size();
        while (i < i_end || k < k_end) {
            const int64_t a = i < i_end ? rot.data()[i] >> 1 : INT64_MAX;
            const int64_t b = k < k_end ? late.data()[k] >> 1 : INT64_MAX;
            const int64_t axis = std::min(a, b);
            int64_t total = 0;
            if (a == axis) total += rot.data()[i++] & 1 ? -1 : 1;
            if (b == axis) total += late.data()[k++] & 1 ? -1 : 1;
            total &= 3;
            if (total) {
                e_axis.push_back(axis);
                e_val.push_back(total);
            }
        }
        e_ptr[line + 1] = static_cast<int64_t>(e_axis.size() - before);
    }
    for (size_t i = 0; i < n; ++i) {
        e_ptr[i + 1] += e_ptr[i];
        flips[i + 1] += flips[i];
    }
    std::vector<int64_t> x_copy(x.data(), x.data() + x.shape(0));
    return nb::make_tuple(array(e_ptr), array(e_axis), array(e_val), array(flips), array(x_copy));
}

}  // namespace

void register_xdem_read(nb::module_& m) {
    m.def("xdem_exponents", &xdem_exponents);
    m.def("xdem_read", &xdem_read);
    m.def("xdem_axes", &xdem_axes);
    m.def("xdem_lines", &xdem_lines, nb::arg("p").noconvert(), nb::arg("ptr").noconvert(), nb::arg("idx").noconvert(),
          nb::arg("special").none(), nb::arg("line_type"), nb::arg("lines"));
}
