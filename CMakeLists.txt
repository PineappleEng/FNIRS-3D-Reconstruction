cmake_minimum_required(VERSION 3.24)

project(fnirs_head_recon
  VERSION 0.1.0
  DESCRIPTION "Stage 1: metric multi-view 3D reconstruction of the head surface + camera pose export"
  LANGUAGES C CXX)

# -----------------------------------------------------------------------------
# Options
# -----------------------------------------------------------------------------
option(FHR_WITH_COLMAP  "Build the COLMAP backend (features, matching, SfM, undistortion, PatchMatch, Poisson)" ON)
option(FHR_WITH_OPENCV  "Build the OpenCV backend (ArUco/ChArUco detection, image QA)" ON)
option(FHR_WITH_CUDA    "Query CUDA devices at runtime via the CUDA runtime API" ON)
option(FHR_WITH_YAML    "Accept YAML config files (yaml-cpp); JSON is always supported" ON)
option(FHR_BUILD_TESTS  "Build GoogleTest unit tests" ON)
option(FHR_FETCH_MISSING_DEPS "Use FetchContent for header-only/small deps (nlohmann_json, spdlog, GTest) if not found" ON)
option(FHR_ENABLE_CLANG_TIDY "Run clang-tidy during the build" OFF)
option(FHR_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Installed binaries keep the RPATH of dependencies outside system dirs (e.g. a
# user-prefix COLMAP/METIS build in ~/opt/fhr-deps), so no LD_LIBRARY_PATH needed.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FhrDependencies)
include(FhrCompilerFlags)
include(FhrVersion)

if(FHR_ENABLE_CLANG_TIDY)
  find_program(CLANG_TIDY_EXE NAMES clang-tidy REQUIRED)
  set(CMAKE_CXX_CLANG_TIDY "${CLANG_TIDY_EXE}")
endif()

add_subdirectory(src)
add_subdirectory(apps)

if(FHR_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

message(STATUS "--------------------------------------------------------------")
message(STATUS "fnirs_head_recon ${PROJECT_VERSION}")
message(STATUS "  COLMAP backend : ${FHR_HAVE_COLMAP} (${colmap_VERSION})")
message(STATUS "  OpenCV backend : ${FHR_HAVE_OPENCV} (${OpenCV_VERSION})")
message(STATUS "  CUDA runtime   : ${FHR_HAVE_CUDA} (${CUDAToolkit_VERSION})")
message(STATUS "  YAML configs   : ${FHR_HAVE_YAML}")
message(STATUS "  Tests          : ${FHR_BUILD_TESTS}")
message(STATUS "--------------------------------------------------------------")
