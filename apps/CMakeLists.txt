add_executable(fhr_reconstruct fhr_reconstruct/main.cpp)
target_link_libraries(fhr_reconstruct PRIVATE fhr_pipeline fhr_compile_options)

# Minimal example for downstream consumers: load poses JSON, project a point.
add_executable(fhr_pose_reader fhr_pose_reader/main.cpp)
target_link_libraries(fhr_pose_reader PRIVATE fhr_core fhr_compile_options)

# Anonymise + strip metadata from a photo folder before it leaves this machine.
add_executable(fhr_sanitize fhr_sanitize/main.cpp)
target_link_libraries(fhr_sanitize PRIVATE fhr_core fhr_compile_options)

install(TARGETS fhr_reconstruct fhr_pose_reader fhr_sanitize RUNTIME DESTINATION bin)
install(DIRECTORY ${PROJECT_SOURCE_DIR}/configs/ DESTINATION share/fhr/configs)
