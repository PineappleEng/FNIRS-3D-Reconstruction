# Dependency resolution.
#
# Strategy: find_package() first (system packages, vcpkg toolchain, or a
# CMAKE_PREFIX_PATH pointing at a source build). Small header-mostly libraries
# may fall back to FetchContent at *configure* time if FHR_FETCH_MISSING_DEPS
# is ON. The produced binaries never perform network access.
#
# Heavy dependencies (COLMAP, OpenCV, CUDA) are never fetched: build them
# explicitly (see scripts/build_deps.sh and docker/Dockerfile) so that the
# CUDA architectures and versions are under your control.

include(FetchContent)

# ---- Eigen (required) -------------------------------------------------------
# No version in find_package(): Eigen 5.x config files reject a "3.4" request
# (SameMajorVersion), but 5.x is API-compatible for our use.
find_package(Eigen3 REQUIRED NO_MODULE)
if(Eigen3_VERSION VERSION_LESS 3.4)
  message(FATAL_ERROR "Eigen >= 3.4 required, found ${Eigen3_VERSION}")
endif()

# ---- nlohmann_json (required) -------------------------------------------------
find_package(nlohmann_json 3.11 QUIET)
if(NOT nlohmann_json_FOUND)
  if(NOT FHR_FETCH_MISSING_DEPS)
    message(FATAL_ERROR "nlohmann_json not found and FHR_FETCH_MISSING_DEPS=OFF")
  endif()
  message(STATUS "nlohmann_json: fetching v3.11.3")
  # For air-gapped clusters, pre-populate with FETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON.
  FetchContent_Declare(nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(nlohmann_json)
endif()

# ---- spdlog (required) ------------------------------------------------------
find_package(spdlog 1.10 QUIET)
if(NOT spdlog_FOUND)
  if(NOT FHR_FETCH_MISSING_DEPS)
    message(FATAL_ERROR "spdlog not found and FHR_FETCH_MISSING_DEPS=OFF")
  endif()
  message(STATUS "spdlog: fetching v1.14.1")
  set(SPDLOG_BUILD_SHARED OFF CACHE BOOL "" FORCE)
  set(SPDLOG_FMT_EXTERNAL OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(spdlog
    GIT_REPOSITORY https://github.com/gabime/spdlog.git
    GIT_TAG v1.14.1
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(spdlog)
endif()

# ---- yaml-cpp (optional) ----------------------------------------------------
set(FHR_HAVE_YAML OFF)
if(FHR_WITH_YAML)
  find_package(yaml-cpp QUIET)
  if(yaml-cpp_FOUND)
    set(FHR_HAVE_YAML ON)
    # yaml-cpp >= 0.8 exports yaml-cpp::yaml-cpp, older versions export yaml-cpp.
    if(TARGET yaml-cpp::yaml-cpp)
      set(FHR_YAML_TARGET yaml-cpp::yaml-cpp)
    else()
      set(FHR_YAML_TARGET yaml-cpp)
    endif()
  else()
    message(WARNING "yaml-cpp not found: only JSON config files will be accepted")
  endif()
endif()

# ---- CUDA runtime (optional, for device query only) -------------------------
# This project has no kernels of its own; COLMAP's SiftGPU / PatchMatch are the
# GPU consumers. We link cudart only to enumerate devices and fail early with a
# clear message. COLMAP must itself be built with CUDA (CUDA_ENABLED=ON).
set(FHR_HAVE_CUDA OFF)
if(FHR_WITH_CUDA)
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND)
    set(FHR_HAVE_CUDA ON)
  else()
    message(WARNING "CUDA toolkit not found: GPU device queries disabled")
  endif()
endif()

# ---- OpenCV (optional) ------------------------------------------------------
set(FHR_HAVE_OPENCV OFF)
if(FHR_WITH_OPENCV)
  # ArUco/ChArUco live in 'objdetect' since OpenCV 4.7 (ArucoDetector /
  # CharucoDetector API). Older 4.x versions need opencv_contrib 'aruco' with a
  # different API, which is NOT supported here.
  find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs objdetect)
  if(OpenCV_FOUND AND OpenCV_VERSION VERSION_GREATER_EQUAL 4.7)
    set(FHR_HAVE_OPENCV ON)
  else()
    message(WARNING "OpenCV >= 4.7 (objdetect) not found: marker-based scale disabled")
  endif()
endif()

# ---- COLMAP (optional but needed for a functional pipeline) -----------------
# COLMAP >= 3.12 installs a CMake package exporting colmap::colmap.
# This code was written against the COLMAP 4.2 headers; 3.x differs in the
# feature extraction/matching option structs (see TODOs in
# src/backends/colmap/*.cpp).
set(FHR_HAVE_COLMAP OFF)
if(FHR_WITH_COLMAP)
  find_package(colmap QUIET)
  if(colmap_FOUND)
    set(FHR_HAVE_COLMAP ON)
  else()
    message(WARNING
      "COLMAP not found: building core library + tests only. The reconstruction "
      "app will refuse to run SfM/MVS stages. Set CMAKE_PREFIX_PATH to the COLMAP install.")
  endif()
endif()

# ---- GoogleTest -------------------------------------------------------------
if(FHR_BUILD_TESTS)
  find_package(GTest QUIET)
  if(NOT GTest_FOUND)
    if(NOT FHR_FETCH_MISSING_DEPS)
      message(FATAL_ERROR "GTest not found and FHR_FETCH_MISSING_DEPS=OFF")
    endif()
    message(STATUS "GTest: fetching v1.15.2")
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(googletest
      GIT_REPOSITORY https://github.com/google/googletest.git
      GIT_TAG v1.15.2
      GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(googletest)
  endif()
endif()
