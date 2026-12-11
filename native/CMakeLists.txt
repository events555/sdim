# The optional C++ extension sdim._native.
#
# scikit-build-core runs this file when sdim is installed from source. The extension is optional:
# when it cannot be built (no C++ compiler, no C++20 support, no Python headers, or
# SDIM_NATIVE=OFF), this file builds nothing and the install still succeeds. sdim then runs its
# numba kernels, which give the same output.
cmake_minimum_required(VERSION 3.18...3.31)

# No language yet: the C++ compiler is looked for below, so that its absence is not an error.
project(sdim_native LANGUAGES NONE)

option(SDIM_NATIVE "Build the optional C++ extension sdim._native" ON)

function(sdim_without_extension reason)
  message(WARNING "sdim: building without the C++ extension sdim._native (${reason}). "
                  "sdim runs its numba kernels instead, with the same output.")
endfunction()

if(NOT SDIM_NATIVE)
  message(STATUS "sdim: SDIM_NATIVE is OFF, so sdim._native is not built")
  return()
endif()

include(CheckLanguage)
check_language(CXX)
if(NOT CMAKE_CXX_COMPILER)
  sdim_without_extension("no C++ compiler found")
  return()
endif()
enable_language(CXX)

if(NOT "cxx_std_20" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
  sdim_without_extension("the C++ compiler ${CMAKE_CXX_COMPILER} has no C++20 mode")
  return()
endif()

find_package(Python 3.11 COMPONENTS Interpreter Development.Module)
if(NOT Python_FOUND)
  sdim_without_extension("no Python development headers found")
  return()
endif()

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT RESULT_VARIABLE nanobind_found)
if(NOT nanobind_found EQUAL 0)
  sdim_without_extension("nanobind is not installed in ${Python_EXECUTABLE}")
  return()
endif()
find_package(nanobind CONFIG)
if(NOT nanobind_FOUND)
  sdim_without_extension("nanobind's CMake files were not found")
  return()
endif()

# NOMINSIZE: optimize the kernels for speed, not for size (nanobind's default is -Os).
nanobind_add_module(_native NB_STATIC NOMINSIZE
  src/module.cpp
  src/cpu.cpp
  src/axpy_mod.cpp)
target_compile_features(_native PRIVATE cxx_std_20)
set_target_properties(_native PROPERTIES CXX_EXTENSIONS OFF)
# No -march: the extension targets the baseline of its architecture, and the kernels choose
# their instruction set at run time (see src/cpu.cpp).

install(TARGETS _native LIBRARY DESTINATION sdim)
