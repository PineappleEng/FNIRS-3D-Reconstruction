include(GoogleTest)

set(FHR_TEST_SOURCES
  test_checkpoint.cpp
  test_config.cpp
  test_alignment.cpp
  test_geometry.cpp
  test_io.cpp
  test_mesh.cpp
  test_pose_export.cpp
  test_scale_estimation.cpp
  test_pipeline.cpp)

add_executable(fhr_tests ${FHR_TEST_SOURCES})
target_link_libraries(fhr_tests PRIVATE fhr_pipeline GTest::gtest GTest::gtest_main)
target_compile_definitions(fhr_tests PRIVATE FHR_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
if(FHR_HAVE_YAML)
  target_compile_definitions(fhr_tests PRIVATE FHR_HAVE_YAML)
endif()
gtest_discover_tests(fhr_tests DISCOVERY_TIMEOUT 60)
