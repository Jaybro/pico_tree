#include "def_darray.hpp"

#include <cstddef>
//
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "core.hpp"
#include "darray.hpp"

namespace pyco_tree {

void def_darray(py::module& m) {
  py::class_<darray>(
      m,
      "DArray",
      R"ptdoc(
A class whose instance represents a dynamic array of numpy arrays.
Resizing an array and its contents is not possible but the values of
the numpy arrays may be modified. The numpy arrays always have a single
dimension and they don't have to be of equal size.
)ptdoc")
      .def(
          py::init([](py::object dtype) {
            return darray(py::dtype::from_args(dtype));
          }),
          py::arg("dtype").none(false),
          R"ptdoc(
Create a darray from any object that can be used to construct a numpy
dtype.
)ptdoc")
      .def(
          "__iter__",
          [](darray& a) {
            return py::make_iterator(
                a.begin(), a.end(), py::keep_alive<0, 1>());
          },
          py::keep_alive<0, 1>(),
          "Return an iterator over the contained ndarrays.")
      // Workaround for a pybind11 segfault (observed in 3.1.0) where
      // py::keep_alive<0, 1>() runs in postcall with PYBIND11_TRY_NEXT_OVERLOAD
      // when argument conversion fails (fixed upstream in
      // https://github.com/pybind/pybind11/pull/6183, superseding
      // https://github.com/pybind/pybind11/pull/6154). Using a single overload
      // taking py::object (without .none(false)) lets load_args succeed on
      // subscript calls so that path is avoided.
      //
      // Consequence: keep_alive<0, 1>() also applies to the slice branch,
      // so slicing keeps the source DArray alive until the returned copy is
      // destroyed (and repeated slicing chains those lifetimes).
      .def(
          "__getitem__",
          [](darray& a, py::object s) -> py::object {
            if (py::isinstance<py::slice>(s)) {
              py::ssize_t start = 0, stop = 0, step = 0, slice_length = 0;
              if (!s.cast<py::slice>().compute(
                      static_cast<py::ssize_t>(a.size()),
                      &start,
                      &stop,
                      &step,
                      &slice_length)) {
                throw py::error_already_set();
              }

              if (slice_length == 0) {
                return py::cast(a.copy(0, 1, 0));
              }

              return py::cast(a.copy(
                  static_cast<darray::size_type>(start),
                  static_cast<darray::difference_type>(step),
                  static_cast<darray::size_type>(slice_length)));
            } else {
              if (!py::isinstance<py::int_>(s) &&
                  !py::hasattr(s, "__index__")) {
                throw py::type_error(
                    "DArray indices must be integers or slices");
              }

              darray::difference_type i = 0;
              try {
                i = s.cast<darray::difference_type>();
              } catch (py::cast_error const&) {
                throw py::index_error();
              }

              if (i < 0) {
                i += static_cast<darray::difference_type>(a.size());
              }
              if (i < 0 || static_cast<darray::size_type>(i) >= a.size()) {
                throw py::index_error();
              }

              return a[static_cast<darray::size_type>(i)];
            }
          },
          py::arg("s"),
          py::keep_alive<0, 1>(),
          "x.__getitem__(y) <==> x[y].")
      .def("__len__", &darray::size, "Return len(self).")
      .def_property_readonly(
          "dtype",
          &darray::dtype,
          "Get the dtype of neighbors returned by this array.");
}

}  // namespace pyco_tree
