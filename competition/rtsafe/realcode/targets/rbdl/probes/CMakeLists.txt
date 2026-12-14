cmake_minimum_required(VERSION 3.16)
project(rtsafe_realcode_probes LANGUAGES C CXX)

# Census probe for the RBDL mining image (targets/rbdl/Dockerfile). The guard header, the probe report and librtplus
# come from the kernel scorer (RTSAFE_SCORER, mounted by census.sh, coverage.sh and scripts/evaluate.sh), as for the
# ROS probes.
set(RTSAFE_SCORER /rtsafe/scorer CACHE PATH "competition/rtsafe/scorer, for librtplus and the R+ guard header")

find_package(malloc_guard REQUIRED)
find_package(Eigen3 REQUIRED)
include(${RTSAFE_SCORER}/rtplus/rtplus.cmake)

add_executable(rbdl_probe src/rbdl_probe.cpp)
target_compile_features(rbdl_probe PRIVATE cxx_std_20)
target_include_directories(rbdl_probe PRIVATE ${RTSAFE_SCORER}/include /ws/install/RBDL/include)
target_link_libraries(rbdl_probe rtplus /ws/install/RBDL/lib/librbdl.so Eigen3::Eigen malloc_guard::malloc_guard ${CMAKE_DL_LIBS})
install(TARGETS rbdl_probe DESTINATION lib/${PROJECT_NAME})
