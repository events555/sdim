# sdim's optional C++ extension, sdim._native, built by scikit-build-core (see pyproject.toml).
# Without it sdim runs its numba kernels; sdim/_backend.py makes the choice.
cmake_minimum_required(VERSION 3.18...3.31)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

# One translation unit per instruction set. GCC and Clang get the target from an attribute in
# the source (kernels.hpp); MSVC has no such attribute and takes /arch per file instead.
set(SDIM_KERNEL_SOURCES
    native/axpy_scalar.cpp
    native/axpy_sse2.cpp
    native/axpy_avx2.cpp
    native/axpy_avx512.cpp
    native/axpy_neon.cpp)

nanobind_add_module(_native NB_STATIC NOMINSIZE
    native/module.cpp
    native/cpu.cpp
    ${SDIM_KERNEL_SOURCES})

if(MSVC AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(x64|X86)$")
    set_source_files_properties(native/axpy_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(native/axpy_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
endif()

if(SKBUILD_STATE STREQUAL "editable")
    # The extension goes next to the sources ($<1:> keeps multi-config generators from adding a
    # per-configuration directory), and a plain .pth file puts the checkout on sys.path.
    set_target_properties(_native PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_SOURCE_DIR}/sdim>"
        RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_SOURCE_DIR}/sdim>")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/_sdim_checkout.pth" "${CMAKE_CURRENT_SOURCE_DIR}\n")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_sdim_checkout.pth" DESTINATION .)
else()
    install(TARGETS _native LIBRARY DESTINATION sdim)
endif()
