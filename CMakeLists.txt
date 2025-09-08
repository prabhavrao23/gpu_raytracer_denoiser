
cmake_minimum_required(VERSION 3.14)
project(GPU_RayTracer_Denoiser LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Try to enable OpenMP for CPU baseline
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  message(STATUS "OpenMP found")
  set(OPENMP_FLAG OpenMP::OpenMP_CXX)
else()
  message(STATUS "OpenMP not found; building CPU without it")
  set(OPENMP_FLAG "")
endif()

# CPU executable
add_executable(raytrace_cpu
  src/main_cpu.cpp
  src/bvh.cpp
)
target_include_directories(raytrace_cpu PRIVATE include)
target_link_libraries(raytrace_cpu PRIVATE ${OPENMP_FLAG})

# CUDA optional
enable_language(CUDA)
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  message(STATUS "CUDA compiler found; building GPU target")
  add_executable(raytrace_cuda
    src/main_cuda.cu
    src/bvh.cpp
  )
  set_target_properties(raytrace_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  target_include_directories(raytrace_cuda PRIVATE include)
else()
  message(STATUS "CUDA compiler not found; skipping GPU target")
endif()
