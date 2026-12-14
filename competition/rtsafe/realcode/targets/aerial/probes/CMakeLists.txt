cmake_minimum_required(VERSION 3.16)
project(rtsafe_realcode_probes LANGUAGES C CXX)

# Census probe for the Aerial mining image (targets/aerial/Dockerfile). The guard header, the probe report and librtplus
# come from the kernel scorer (RTSAFE_SCORER, mounted by census.sh, coverage.sh and scripts/evaluate.sh), as for the ROS
# probes. The package installs its libraries without a CMake config, so the probe names them.
set(RTSAFE_SCORER /rtsafe/scorer CACHE PATH "competition/rtsafe/scorer, for librtplus and the R+ guard header")
set(AERIAL /ws CACHE PATH "Workspace of the mining image")
set(DEPENDENCIES /opt/aerial-deps)

find_package(malloc_guard REQUIRED)
find_package(Threads REQUIRED)
include(${RTSAFE_SCORER}/rtplus/rtplus.cmake)

file(GLOB SOURCES src/*.cpp)
foreach(source ${SOURCES})
  get_filename_component(probe ${source} NAME_WE)
  add_executable(${probe} ${source})
  target_compile_features(${probe} PRIVATE cxx_std_20)
  target_compile_definitions(${probe} PRIVATE TASK_STATIC_DEFINE RT_LOG_STATIC_DEFINE)
  target_include_directories(${probe} PRIVATE ${RTSAFE_SCORER}/include
    ${AERIAL}/src/aerial/framework/task/lib/include ${AERIAL}/src/aerial/framework/log/lib/include
    ${AERIAL}/build/aerial_task/framework/task/lib/include ${AERIAL}/build/aerial_task/framework/log/lib/include)
  target_include_directories(${probe} SYSTEM PRIVATE ${DEPENDENCIES}/quill/include ${DEPENDENCIES}/wise_enum
    ${DEPENDENCIES}/parallel-hashmap ${DEPENDENCIES}/gsl-lite/include)
  target_link_libraries(${probe} rtplus ${AERIAL}/install/aerial_task/lib/libtask.a ${AERIAL}/install/aerial_task/lib/librt_log.a
    Threads::Threads malloc_guard::malloc_guard ${CMAKE_DL_LIBS})
  install(TARGETS ${probe} DESTINATION lib/${PROJECT_NAME})
endforeach()
