cmake_minimum_required(VERSION 3.16)
project(rtsafe_realcode_probes LANGUAGES C CXX)

# Census probe for the Ruckig mining image (targets/ruckig/Dockerfile). The guard header, the probe report and
# librtplus come from the kernel scorer (RTSAFE_SCORER, mounted by census.sh, coverage.sh and scripts/evaluate.sh), as
# for the ROS probes.
set(RTSAFE_SCORER /rtsafe/scorer CACHE PATH "competition/rtsafe/scorer, for librtplus and the R+ guard header")

find_package(malloc_guard REQUIRED)
find_package(ruckig REQUIRED)
include(${RTSAFE_SCORER}/rtplus/rtplus.cmake)

add_executable(ruckig_probe src/ruckig_probe.cpp)
target_compile_features(ruckig_probe PRIVATE cxx_std_20)
target_include_directories(ruckig_probe PRIVATE ${RTSAFE_SCORER}/include)
target_link_libraries(ruckig_probe rtplus ruckig::ruckig malloc_guard::malloc_guard ${CMAKE_DL_LIBS})
install(TARGETS ruckig_probe DESTINATION lib/${PROJECT_NAME})
