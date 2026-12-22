# The optional C++ extension sdim._native.
#
# scikit-build-core runs this file when sdim is installed from source. The extension is optional:
# when it cannot be built (no C++ compiler, no C++20 support, no Python headers or no nanobind),
# or SDIM_NO_NATIVE is set, this file builds nothing and the install still succeeds. sdim then runs
# its numba kernels, which give the same output. With SDIM_REQUIRE_NATIVE set, a missing piece is
# an error instead (the CI jobs that must ship the extension set it).
cmake_minimum_required(VERSION 3.18...3.31)

# No language yet: the C++ compiler is looked for below, so that its absence is not an error.
project(sdim_native LANGUAGES NONE)

get_filename_component(SDIM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

# An editable install (pip install -e .) puts the checkout on sys.path with a plain .pth file, as
# flit's editable installs did, so that a copy of sdim earlier on PYTHONPATH still takes
# precedence, and builds the extension next to the sources (below). pyproject.toml gives
# scikit-build-core no packages to install in this state: it still writes its own .pth file and
# import hook, but the hook maps no module, so sdim is imported through the plain path entry.
# The file is written before the compiler is looked for, so the install works without one.
if(SKBUILD_STATE STREQUAL "editable")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/_sdim_checkout.pth" "${SDIM_ROOT}\n")
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_sdim_checkout.pth" DESTINATION .)
endif()

function(sdim_env_true name out)
  string(TOLOWER "$ENV{${name}}" value)
  if(value MATCHES "^(1|true|yes|on)$")
    set(${out} TRUE PARENT_SCOPE)
  else()
    set(${out} FALSE PARENT_SCOPE)
  endif()
endfunction()

sdim_env_true(SDIM_REQUIRE_NATIVE SDIM_REQUIRED)
sdim_env_true(SDIM_NO_NATIVE SDIM_SKIP)

function(sdim_without_extension reason)
  if(SDIM_REQUIRED)
    message(FATAL_ERROR "sdim: SDIM_REQUIRE_NATIVE is set, but sdim._native cannot be built: ${reason}")
  endif()
  message(WARNING "sdim: building without the C++ extension sdim._native (${reason}). "
                  "sdim runs its numba kernels instead, with the same output.")
endfunction()

if(SDIM_SKIP)
  sdim_without_extension("SDIM_NO_NATIVE is set")
  return()
endif()

include(CheckLanguage)
check_language(CXX)
if(NOT CMAKE_CXX_COMPILER)
  sdim_without_extension("no C++ compiler found")
  return()
endif()
enable_language(CXX)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-fstack-protector-strong)
endif()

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

set(SDIM_SOURCES src/module.cpp src/cpu.cpp src/axpy_mod.cpp src/tableau_run.cpp src/compile.cpp src/dem_walk.cpp src/dem_chain.cpp src/dem_edges.cpp
    src/frame_events.cpp src/frame_events_q.cpp src/frame_packed.cpp src/dem_build.cpp src/dem_core.cpp
    src/frame_prep.cpp src/first_call.cpp src/circuit_append.cpp src/circuit_store.cpp src/dem_fused.cpp src/dem_sampler.cpp
    src/frame_fused.cpp
    src/frame_detectors.cpp
    src/frame_packed_setup.cpp
    src/frame_packed_out.cpp
    src/cache_checks.cpp
    src/store_checks.cpp
    src/frame_first.cpp
    src/decode_growth.cpp
    src/decode_match.cpp
    src/decode_presolve.cpp
    src/decode_tables.cpp
    src/output_pool.cpp
    src/phase_space.cpp src/xdem_one.cpp src/xdem_read.cpp
    src/xdem_write.cpp)

# A build that fails is retried without CMake (pyproject.toml), and for an editable install that
# retry has no .pth file, so it falls back to scikit-build-core's own import hook, which imports
# the checkout ahead of PYTHONPATH. An editable install therefore compiles the sources once on
# their own first (a static library, nothing linked) and skips the extension if they do not
# compile, so that the .pth file stays. Other installs do not need the check: their retry is a
# plain pure-Python wheel.
if(SKBUILD_STATE STREQUAL "editable")
  set(sdim_check_includes "${NB_DIR}/include" "${NB_DIR}/ext/robin_map/include" ${Python_INCLUDE_DIRS})
  string(REPLACE ";" "\\;" sdim_check_includes "${sdim_check_includes}")
  list(TRANSFORM SDIM_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/" OUTPUT_VARIABLE sdim_check_sources)
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  unset(SDIM_SOURCES_COMPILE CACHE)
  try_compile(SDIM_SOURCES_COMPILE "${CMAKE_CURRENT_BINARY_DIR}/source_check"
    SOURCES ${sdim_check_sources}
    CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${sdim_check_includes}"
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
    OUTPUT_VARIABLE sdim_check_log)
  unset(CMAKE_TRY_COMPILE_TARGET_TYPE)
  if(NOT SDIM_SOURCES_COMPILE)
    message(STATUS "sdim: compiler output of the source check:\n${sdim_check_log}")
    sdim_without_extension("the C++ sources do not compile with ${CMAKE_CXX_COMPILER}; the compiler output is above")
    return()
  endif()
endif()

# NOMINSIZE: optimize the kernels for speed, not for size (nanobind's default is -Os).
# MSVC: the C and C++ runtimes are linked statically (/MT), so the extension imports neither
# MSVCP140.dll, which python.org's Python does not ship, nor VCRUNTIME140*.dll. Set before
# nanobind_add_module, which creates nanobind's static library too: both must use the same
# runtime, or the link fails (LNK2038). nanobind keeps the internals of a /MT module apart from
# those of /MD modules (NB_BUILD_ABI in nanobind/nb_platform.h).
if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
nanobind_add_module(_native NB_STATIC NOMINSIZE PROTECT_STACK ${SDIM_SOURCES})
target_compile_features(_native PRIVATE cxx_std_20)
# On macOS the extension does not link libpython: ld accepts an undefined CPython symbol only when a
# -U option names it, and nanobind passes one for each name in its cmake/darwin-ld-cpython.sym. The
# CPython functions below are called by the sources but missing from that list; any other is an
# "Undefined symbols" link error on macOS alone. tests/test_native.py checks the list.
set(SDIM_DARWIN_UNDEFINED PyDict_AddWatcher PyDict_Unwatch PyDict_Watch PyFunction_GetGlobals
    PyFunction_Type PyObject_CallOneArg PyUnicode_FromKindAndData PyUnicode_New _PyByteArray_empty_string)
if(APPLE)
  foreach(sdim_sym IN LISTS SDIM_DARWIN_UNDEFINED)
    target_link_options(_native PRIVATE "LINKER:-U,_${sdim_sym}")
  endforeach()
endif()
# The DEM walk, the frame sampler's geometric skips and the decoder's certificates must round every
# binary64 operation on its own, as numba and sdim._geometric do: no fused multiply-add.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(src/dem_walk.cpp src/dem_chain.cpp src/dem_edges.cpp src/frame_events.cpp src/frame_events_q.cpp src/dem_build.cpp src/dem_core.cpp src/dem_sampler.cpp src/frame_packed_setup.cpp src/frame_packed.cpp src/decode_tables.cpp src/phase_space.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
elseif(MSVC)
  set_source_files_properties(src/dem_walk.cpp src/dem_chain.cpp src/dem_edges.cpp src/frame_events.cpp src/frame_events_q.cpp src/dem_build.cpp src/dem_core.cpp src/dem_sampler.cpp src/frame_packed_setup.cpp src/frame_packed.cpp src/decode_tables.cpp src/phase_space.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
endif()
# The decoder's exact solver and tables compute in int64 as numba does, where + and * wrap around
# (APPEND keeps decode_tables.cpp's -ffp-contract=off above).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(src/decode_presolve.cpp PROPERTIES COMPILE_OPTIONS "-fwrapv")
  set_property(SOURCE src/decode_tables.cpp APPEND PROPERTY COMPILE_OPTIONS "-fwrapv")
endif()
set_target_properties(_native PROPERTIES CXX_EXTENSIONS OFF)
# No -march: the extension targets the baseline of its architecture, and the kernels choose
# their instruction set at run time (see src/cpu.cpp).

if(SKBUILD_STATE STREQUAL "editable")
  # Next to the sources. $<1:> keeps multi-config generators (Visual Studio) from adding a
  # directory per configuration.
  set_target_properties(_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "$<1:${SDIM_ROOT}/sdim>"
    RUNTIME_OUTPUT_DIRECTORY "$<1:${SDIM_ROOT}/sdim>")
else()
  install(TARGETS _native LIBRARY DESTINATION sdim)
endif()
