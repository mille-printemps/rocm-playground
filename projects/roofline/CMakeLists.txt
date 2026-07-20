if(HIP_PLATFORM_NVIDIA)
    message(STATUS "Skipping roofline project (requires ROCm: hipBLAS + rocprof)")
    return()
endif()

if(NOT hipblas_FOUND)
    message(STATUS "Skipping roofline project (hipblas package not found)")
    return()
endif()

add_hip_executable(gemm_bench gemm_bench.hip)

target_link_libraries(gemm_bench PRIVATE roc::hipblas)

add_hip_executable(bandwidth_bench bandwidth_bench.hip)
