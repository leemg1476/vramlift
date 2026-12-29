# SPDX-License-Identifier: MIT
# Included last by the Qwen4-only checkout created by install.py.
if(NOT STRATA_GEOMETRY STREQUAL "q4_lite" OR STRATA_GEOMETRY_FILE OR
   NOT STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP OR NOT STRATA_OWN_CPU_QUANT OR
   NOT STRATA_NATIVE_EXPERTS OR NOT TARGET strata_engine OR NOT TARGET strata)
  message(FATAL_ERROR "VRAMLift requires q4_lite, CUDA, native experts and Strata CPU quant")
endif()
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" OR MSVC)
  message(FATAL_ERROR "VRAMLift Qwen4 targets the x86-64 Linux AVX2/FMA contract")
endif()

set(_vl_inc "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/vramlift_q4")
set(_vl_src "${CMAKE_CURRENT_SOURCE_DIR}/src/vramlift_q4")
target_sources(strata_kernels_cpu PRIVATE "${_vl_src}/down.cpp")
target_include_directories(strata_kernels_cpu PRIVATE "${_vl_inc}")
set_source_files_properties("${_vl_src}/down.cpp" PROPERTIES
                            COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
add_library(vramlift_qwen4_gpu STATIC "${_vl_src}/device.cu")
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
