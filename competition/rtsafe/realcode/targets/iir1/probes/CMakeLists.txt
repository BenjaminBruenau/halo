cmake_minimum_required(VERSION 3.16)
project(rtsafe_realcode_probes LANGUAGES C CXX)

# Census probe for the iir1 mining image (targets/iir1/Dockerfile). The guard header, the probe report and librtplus
# come from the kernel scorer (RTSAFE_SCORER, mounted by census.sh, coverage.sh and scripts/evaluate.sh), as for the
# ROS probes.
set(RTSAFE_SCORER /rtsafe/scorer CACHE PATH "competition/rtsafe/scorer, for librtplus and the R+ guard header")

find_package(malloc_guard REQUIRED)
find_package(iir REQUIRED)
include(${RTSAFE_SCORER}/rtplus/rtplus.cmake)

add_executable(iir1_probe src/iir1_probe.cpp)
target_compile_features(iir1_probe PRIVATE cxx_std_20)
target_include_directories(iir1_probe PRIVATE ${RTSAFE_SCORER}/include)
target_link_libraries(iir1_probe rtplus iir::iir malloc_guard::malloc_guard ${CMAKE_DL_LIBS})
install(TARGETS iir1_probe DESTINATION lib/${PROJECT_NAME})
