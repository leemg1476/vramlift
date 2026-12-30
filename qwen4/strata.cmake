# SPDX-License-Identifier: MIT
# Included last by the Qwen4-only checkout created by install.py.
if(NOT STRATA_GEOMETRY STREQUAL "q4_lite" OR STRATA_GEOMETRY_FILE OR
   NOT STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP OR NOT STRATA_OWN_CPU_QUANT OR
   NOT STRATA_NATIVE_EXPERTS OR NOT TARGET strata_engine OR NOT TARGET strata)
  message(FATAL_ERROR "VRAMLift requires q4_lite, CUDA, native experts and Strata CPU quant")
endif()
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" OR
   (WIN32 AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC"))
  message(FATAL_ERROR "VRAMLift Qwen4 requires x86-64 AVX2/FMA and, on Windows, native MSVC")
endif()

set(_vl_inc "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/vramlift_q4")
set(_vl_src "${CMAKE_CURRENT_SOURCE_DIR}/src/vramlift_q4")
target_sources(strata_kernels_cpu PRIVATE "${_vl_src}/down.cpp")
target_include_directories(strata_kernels_cpu PRIVATE "${_vl_inc}")
add_library(vramlift_qwen4_gpu STATIC "${_vl_src}/device.cu")
if(MSVC)
  # Strata's Q5_K min accumulator uses a scalar expression. MSVC rounds the
  # product separately. Its vector dot accumulators still use explicit FMA.
  set_source_files_properties("${_vl_src}/down.cpp" PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
  set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/quant/x86/dot_avx2.cpp"
               APPEND PROPERTY COMPILE_OPTIONS "/fp:precise")
  target_compile_definitions(strata_kernels_cpu PUBLIC VL_Q5_SEPARATE_MIN=1)
  target_compile_definitions(vramlift_qwen4_gpu PRIVATE VL_Q5_SEPARATE_MIN=1)
else()
  set_source_files_properties("${_vl_src}/down.cpp" PROPERTIES
                              COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
endif()
target_include_directories(vramlift_qwen4_gpu PRIVATE "${_vl_inc}")
set_target_properties(vramlift_qwen4_gpu PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
target_compile_options(vramlift_qwen4_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_sources(strata_engine PRIVATE "${_vl_src}/cache.cpp")
target_include_directories(strata_engine PRIVATE "${_vl_inc}")
target_link_libraries(strata_engine PUBLIC vramlift_qwen4_gpu)

foreach(_check IN ITEMS vramlift_host vramlift_cuda)
  add_executable(${_check} EXCLUDE_FROM_ALL "${_vl_src}/parity.cpp")
  target_include_directories(${_check} PRIVATE "${_vl_inc}")
  target_link_libraries(${_check} PRIVATE strata_kernels_cpu)
endforeach()
target_compile_definitions(vramlift_cuda PRIVATE VL_TEST_CUDA=1)
target_link_libraries(vramlift_cuda PRIVATE vramlift_qwen4_gpu CUDA::cudart)

add_executable(vramlift_pool EXCLUDE_FROM_ALL "${_vl_src}/integration.cpp" "${_vl_src}/cache.cpp")
target_include_directories(vramlift_pool PRIVATE "${_vl_inc}")
target_link_libraries(vramlift_pool PRIVATE strata_kernels_cpu)

# Windows desktop host. Use the exact same engine, feature definitions and
# link inputs as the CLI. Renaming main is private to this target.
if(MSVC)
  add_library(vramlift_native SHARED EXCLUDE_FROM_ALL
              src/program/generate.cpp "${_vl_src}/windows.cpp")
  target_compile_definitions(vramlift_native PRIVATE main=vl_strata_generate
                             $<TARGET_PROPERTY:strata,COMPILE_DEFINITIONS>)
  target_compile_options(vramlift_native PRIVATE /bigobj /utf-8)
  target_include_directories(vramlift_native PRIVATE $<TARGET_PROPERTY:strata,INCLUDE_DIRECTORIES>)
  target_link_libraries(vramlift_native PRIVATE $<TARGET_PROPERTY:strata,LINK_LIBRARIES>)
  set_target_properties(vramlift_native PROPERTIES OUTPUT_NAME "VRAMLift.Native")
endif()
