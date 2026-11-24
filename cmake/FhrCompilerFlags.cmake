add_library(fhr_compile_options INTERFACE)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(fhr_compile_options INTERFACE
    -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Wconversion -Wno-sign-conversion
    $<$<BOOL:${FHR_WARNINGS_AS_ERRORS}>:-Werror>)
elseif(MSVC)
  target_compile_options(fhr_compile_options INTERFACE /W4 /permissive-
    $<$<BOOL:${FHR_WARNINGS_AS_ERRORS}>:/WX>)
endif()

# Eigen: avoid alignment surprises when mixing translation units built with
# different SIMD flags (COLMAP is typically built with -march=native off).
target_compile_definitions(fhr_compile_options INTERFACE
  EIGEN_MPL2_ONLY
  $<$<CONFIG:Release>:EIGEN_NO_DEBUG>)
