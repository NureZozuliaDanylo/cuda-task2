# Рішення Visual Studio з окремим проєктом на кожен приклад:
#   cmake -S . -B vs -G "Visual Studio 17 2022" -A x64
#   cmake --build vs --config Release
cmake_minimum_required(VERSION 3.25)
project(cuda_task2 LANGUAGES CXX CUDA)

# CUDA 13 не генерує код для GPU, старіших за Turing (sm_75).
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
  set(default_archs "75-real;86-real;89-real;120")
else()
  set(default_archs "61-real;70-real;75-real;86-real;89-real;120")
endif()
set(GPU_ARCHS "${default_archs}" CACHE STRING "CUDA architectures")

find_package(OpenMP REQUIRED)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

foreach(name ex0_info ex1_saxpy ex2_matrix ex3_mandelbrot ex4_histogram)
  add_executable(${name} src/${name}/main.cu src/common/bench.h)
  target_compile_features(${name} PRIVATE cuda_std_17)
  set_property(TARGET ${name} PROPERTY CUDA_ARCHITECTURES ${GPU_ARCHS})
  target_link_libraries(${name} PRIVATE OpenMP::OpenMP_CXX)
  if(MSVC)
    target_compile_options(${name} PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp;-Xcompiler=/utf-8>")
  else()
    target_compile_options(${name} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>")
  endif()
endforeach()

set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT ex1_saxpy)
