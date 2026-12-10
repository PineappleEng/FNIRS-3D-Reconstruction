# ---------------------------------------------------------------------------
# fhr_core: geometry, config, checkpointing, I/O, scale estimation, export,
# QA. Depends only on Eigen / nlohmann_json / spdlog (+ optional yaml-cpp,
# CUDA runtime for device queries). Fully unit-testable without COLMAP.
# ---------------------------------------------------------------------------
add_library(fhr_core STATIC
  core/checkpoint.cpp
  core/config.cpp
  core/gpu.cpp
  core/logging.cpp
  core/process.cpp
  core/sparse_model.cpp
  geometry/alignment.cpp
  geometry/camera_model.cpp
  geometry/robust_stats.cpp
  geometry/transforms.cpp
  geometry/triangulation.cpp
  io/colmap_text_io.cpp
  io/file_utils.cpp
  io/image_metadata.cpp
  io/ply_io.cpp
  mesh/mesh_processing.cpp
  scale/manual_scale_estimator.cpp
  scale/marker_scale_estimator.cpp
  scale/rig_scale_estimator.cpp
  scale/scale_common.cpp
  export/exporters.cpp
  export/pose_io.cpp
  qa/qa_report.cpp)
add_library(fhr::core ALIAS fhr_core)
target_include_directories(fhr_core PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/generated>)
target_link_libraries(fhr_core
  PUBLIC Eigen3::Eigen nlohmann_json::nlohmann_json spdlog::spdlog
  PRIVATE fhr_compile_options)
if(FHR_HAVE_YAML)
  target_link_libraries(fhr_core PRIVATE ${FHR_YAML_TARGET})
  target_compile_definitions(fhr_core PRIVATE FHR_HAVE_YAML)
endif()
if(FHR_HAVE_CUDA)
  target_link_libraries(fhr_core PRIVATE CUDA::cudart)
  target_compile_definitions(fhr_core PRIVATE FHR_HAVE_CUDA)
endif()

# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
add_library(fhr_backend_openmvs STATIC backends/openmvs/openmvs_backend.cpp)
target_link_libraries(fhr_backend_openmvs PUBLIC fhr_core PRIVATE fhr_compile_options)

if(FHR_HAVE_COLMAP)
  add_library(fhr_backend_colmap STATIC backends/colmap/colmap_backend.cpp)
  # COLMAP headers trigger many warnings; keep our flags off this TU.
  target_link_libraries(fhr_backend_colmap PUBLIC fhr_core colmap::colmap)
endif()

if(FHR_HAVE_OPENCV)
  add_library(fhr_backend_opencv STATIC backends/opencv/opencv_backend.cpp)
  target_link_libraries(fhr_backend_opencv
    PUBLIC fhr_core
    PRIVATE fhr_compile_options opencv_core opencv_imgproc opencv_imgcodecs opencv_objdetect)
  target_include_directories(fhr_backend_opencv PRIVATE ${OpenCV_INCLUDE_DIRS})
endif()

# ---------------------------------------------------------------------------
# fhr_pipeline: stage orchestration, ingest, backend factory, provenance
# ---------------------------------------------------------------------------
add_library(fhr_pipeline STATIC
  pipeline/factory.cpp
  pipeline/ingest.cpp
  pipeline/pipeline.cpp
  pipeline/provenance.cpp)
add_library(fhr::pipeline ALIAS fhr_pipeline)
target_link_libraries(fhr_pipeline PUBLIC fhr_core fhr_backend_openmvs PRIVATE fhr_compile_options)
if(FHR_HAVE_COLMAP)
  target_link_libraries(fhr_pipeline PUBLIC fhr_backend_colmap)
  target_compile_definitions(fhr_pipeline PRIVATE FHR_HAVE_COLMAP)
endif()
if(FHR_HAVE_OPENCV)
  target_link_libraries(fhr_pipeline PUBLIC fhr_backend_opencv)
  target_compile_definitions(fhr_pipeline PRIVATE FHR_HAVE_OPENCV)
  target_include_directories(fhr_pipeline PRIVATE ${OpenCV_INCLUDE_DIRS})
endif()
if(FHR_HAVE_YAML)
  target_compile_definitions(fhr_pipeline PRIVATE FHR_HAVE_YAML)
endif()
