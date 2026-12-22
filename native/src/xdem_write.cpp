// The axis and error lines of XdemModel.to_text, byte for byte.
//
// It takes the values a file holds: exact ints, floats, sets and dicts. For anything else it
// returns None and to_text writes the lines itself.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "xdem_write.hpp"

namespace nb = nanobind;

namespace {

using Indices = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Weights = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

struct Writer {
    std::string out;
    int64_t nd = 0;
    // For a plain DEM: which columns some line targets. Empty otherwise.
    uint8_t* touched = nullptr;
    size_t width = 0;
    std::vector<int64_t> values;
    std::vector<std::pair<int64_t, bool>> signs;

    void number(int64_t value) {
        char text[24];
        out.append(text, std::to_chars(text, text + sizeof(text), value).ptr);
    }

    // "%.17g", and "0" for either zero.
    void probability(double p) {
        if (p == 0) {
            out += '0';
            return;
        }
        char* text = PyOS_double_to_string(p, 'g', 17, 0, nullptr);
        if (!text) throw nb::python_error();
        out += text;
        PyMem_Free(text);
    }

    static bool integer(PyObject* object, int64_t& value) {
        if (!PyLong_CheckExact(object)) return false;
        int overflow;
        value = PyLong_AsLongLongAndOverflow(object, &overflow);
        return !overflow;
    }

    // The members of an exact set or frozenset of ints, sorted, into values.
    bool sorted(nb::handle set) {
        if (!PyFrozenSet_CheckExact(set.ptr()) && !PySet_CheckExact(set.ptr())) return false;
        values.clear();
        nb::object members = nb::steal(PyObject_GetIter(set.ptr()));
        if (!members.is_valid()) throw nb::python_error();
        while (PyObject* member = PyIter_Next(members.ptr())) {
            int64_t value;
            const bool ok = integer(member, value);
            Py_DECREF(member);
            if (!ok) return false;
            values.push_back(value);
        }
        if (PyErr_Occurred()) throw nb::python_error();
        std::sort(values.begin(), values.end());
        return true;
    }

    // D or L names of readout columns, each after a space.
    void column(int64_t t) {
        if (t < nd) {
            out += " D";
            number(t);
        } else {
            out += " L";
            number(t - nd);
        }
    }

    void target(int64_t t) {
        column(t);
        if (touched && t >= 0 && static_cast<uint64_t>(t) < width) touched[t] = 1;
    }

    void group(const char* head, const char* name, const int64_t* first, const int64_t* last) {
        if (first == last) return;
        out += head;
        for (; first != last; ++first) {
            out += name;
            number(*first);
        }
    }

    bool axis(nb::handle row, int64_t index) {
        nb::object sign = nb::getattr(row, "sign"), img = nb::getattr(row, "img");
        nb::object gauge = nb::getattr(row, "gauge"), hidden = nb::getattr(row, "hidden");
        out += "axis Q";
        number(index);
        const int minus = PyObject_IsTrue(sign.ptr());
        if (minus < 0) throw nb::python_error();
        if (minus) out += " sign -";
        if (!sorted(img)) return false;
        if (!values.empty()) out += " img";
        for (int64_t t : values) column(t);
        if (!sorted(gauge)) return false;
        group(" gauge", " g", values.data(), values.data() + values.size());
        if (!sorted(hidden)) return false;
        group(" hidden", " h", values.data(), values.data() + values.size());
        out += '\n';
        return true;
    }

    void rotations(const char* head) {
        if (signs.empty()) return;
        out += head;
        for (const auto& [axis, plus] : signs) {
            out += plus ? " +Q" : " -Q";
            number(axis);
        }
    }

    bool rotations(const char* head, nb::handle dict) {
        if (!PyDict_CheckExact(dict.ptr())) return false;
        signs.clear();
        Py_ssize_t at = 0;
        PyObject *key, *value;
        while (PyDict_Next(dict.ptr(), &at, &key, &value)) {
            int64_t axis, sign;
            if (!integer(key, axis) || !integer(value, sign)) return false;
            signs.emplace_back(axis, sign > 0);
        }
        std::sort(signs.begin(), signs.end());
        rotations(head);
        return true;
    }

    bool start(nb::handle p) {
        if (!PyFloat_CheckExact(p.ptr())) return false;
        out += "error(";
        probability(PyFloat_AS_DOUBLE(p.ptr()));
        out += ')';
        return true;
    }

    // One XdemLine of exactly the class line_type.
    bool line(nb::handle row, nb::handle line_type) {
        if (reinterpret_cast<PyObject*>(Py_TYPE(row.ptr())) != line_type.ptr()) return false;
        if (!start(nb::getattr(row, "p")) || !sorted(nb::getattr(row, "targets"))) return false;
        for (int64_t t : values) target(t);
        if (!sorted(nb::getattr(row, "x"))) return false;
        group(" x", " Q", values.data(), values.data() + values.size());
        if (!rotations(" rot", nb::getattr(row, "rot")) || !rotations(" late", nb::getattr(row, "late")))
            return false;
        out += '\n';
        return true;
    }
};

// The lines of the reader's arrays. special is None, the reader's tuple of arrays for the lines
// with fields, or a dict of those lines as objects.
bool flat_lines(Writer& w, nb::tuple lines, nb::handle line_type) {
    const Weights p = nb::cast<Weights>(lines[0]);
    const Indices ptr = nb::cast<Indices>(lines[1]), idx = nb::cast<Indices>(lines[2]);
    nb::handle special = lines[3];
    const size_t n = p.shape(0);
    if (ptr.shape(0) != n + 1) throw nb::value_error("xdem_write: inconsistent buffer sizes");
    Indices where, x_ptr, x, rot_ptr, rot, late_ptr, late;
    size_t count = 0;
    if (PyTuple_CheckExact(special.ptr())) {
        nb::tuple row = nb::borrow<nb::tuple>(special);
        where = nb::cast<Indices>(row[0]);
        x_ptr = nb::cast<Indices>(row[1]);
        x = nb::cast<Indices>(row[2]);
        rot_ptr = nb::cast<Indices>(row[3]);
        rot = nb::cast<Indices>(row[4]);
        late_ptr = nb::cast<Indices>(row[5]);
        late = nb::cast<Indices>(row[6]);
        count = where.shape(0);
        if (x_ptr.shape(0) != count + 1 || rot_ptr.shape(0) != count + 1 || late_ptr.shape(0) != count + 1)
            throw nb::value_error("xdem_write: inconsistent buffer sizes");
    } else if (!special.is_none() && !PyDict_CheckExact(special.ptr())) {
        return false;
    }
    auto check = [](int64_t first, int64_t last, size_t size) {
        if (first < 0 || last < first || static_cast<uint64_t>(last) > size)
            throw nb::value_error("xdem_write: invalid range");
    };
    auto signs = [&](const char* head, const Indices& offsets, const Indices& packed, size_t s) {
        const int64_t first = offsets.data()[s], last = offsets.data()[s + 1];
        check(first, last, packed.shape(0));
        w.signs.clear();
        for (int64_t i = first; i < last; ++i) w.signs.emplace_back(packed.data()[i] >> 1, !(packed.data()[i] & 1));
        w.rotations(head);
    };
    size_t s = 0;
    for (size_t i = 0; i < n; ++i) {
        if (PyDict_CheckExact(special.ptr()) && PyDict_Size(special.ptr())) {
            nb::int_ key(i);
            if (PyObject* made = PyDict_GetItemWithError(special.ptr(), key.ptr())) {
                if (!w.line(made, line_type)) return false;
                continue;
            }
            if (PyErr_Occurred()) throw nb::python_error();
        }
        const int64_t first = ptr.data()[i], last = ptr.data()[i + 1];
        check(first, last, idx.shape(0));
        w.out += "error(";
        w.probability(p.data()[i]);
        w.out += ')';
        for (int64_t k = first; k < last; ++k) w.target(idx.data()[k]);
        if (s < count && where.data()[s] == static_cast<int64_t>(i)) {
            const int64_t a = x_ptr.data()[s], b = x_ptr.data()[s + 1];
            check(a, b, x.shape(0));
            w.group(" x", " Q", x.data() + a, x.data() + b);
            signs(" rot", rot_ptr, rot, s);
            signs(" late", late_ptr, late, s);
            ++s;
        }
        w.out += '\n';
    }
    return true;
}

// The text of the axis and error lines, each with its newline, or None. lines is a list of
// XdemLine, or (p, ptr, idx, special) of flat_lines. touched is None, or a writable uint8 array
// over the readout columns that gets a 1 for every target of a line.
nb::object xdem_write(int64_t nd, nb::object axes, nb::object lines, nb::handle line_type, nb::object touched) {
    Writer w;
    w.nd = nd;
    if (!touched.is_none()) {
        auto marks = nb::cast<nb::ndarray<uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(touched, false);
        w.touched = marks.data();
        w.width = marks.shape(0);
    }
    if (!PyList_CheckExact(axes.ptr())) return nb::none();
    for (Py_ssize_t a = 0; a < PyList_GET_SIZE(axes.ptr()); ++a)
        if (!w.axis(nb::borrow(PyList_GET_ITEM(axes.ptr(), a)), a)) return nb::none();
    if (PyList_CheckExact(lines.ptr())) {
        for (size_t i = 0; i < static_cast<size_t>(PyList_GET_SIZE(lines.ptr())); ++i) {
            nb::object row = nb::borrow(PyList_GET_ITEM(lines.ptr(), i));
            if (!w.line(row, line_type)) return nb::none();
        }
    } else if (PyTuple_CheckExact(lines.ptr()) && PyTuple_GET_SIZE(lines.ptr()) == 4) {
        if (!flat_lines(w, nb::borrow<nb::tuple>(lines), line_type)) return nb::none();
    } else {
        return nb::none();
    }
    return nb::steal(PyUnicode_DecodeASCII(w.out.data(), static_cast<Py_ssize_t>(w.out.size()), nullptr));
}

}  // namespace

void register_xdem_write(nb::module_& m) {
    m.def("xdem_write", &xdem_write, nb::arg("nd"), nb::arg("axes"), nb::arg("lines"), nb::arg("line_type"),
          nb::arg("touched").none());
}
