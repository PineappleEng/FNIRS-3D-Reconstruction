# Captures build provenance (git revision, compiler, dependency versions) into a
# generated header so every run can log exactly what produced its outputs.

find_package(Git QUIET)
set(FHR_GIT_REVISION "unknown")
set(FHR_GIT_DIRTY "unknown")
if(GIT_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short=12 HEAD
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE FHR_GIT_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  execute_process(COMMAND ${GIT_EXECUTABLE} status --porcelain --untracked-files=no
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE _fhr_git_status OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(_fhr_git_status)
    set(FHR_GIT_DIRTY "true")
  else()
    set(FHR_GIT_DIRTY "false")
  endif()
endif()

set(FHR_COLMAP_VERSION_STR "${colmap_VERSION}")
set(FHR_OPENCV_VERSION_STR "${OpenCV_VERSION}")
set(FHR_CUDA_TOOLKIT_VERSION_STR "${CUDAToolkit_VERSION}")

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_info.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/fhr/build_info.hpp
  @ONLY)
