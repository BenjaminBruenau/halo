cmake_minimum_required(VERSION 3.16)
project(rtsafe_realcode_probes LANGUAGES C CXX)

# Census probe for the Q mining image (targets/q/Dockerfile). The guard header, the probe report and librtplus come from
# the kernel scorer (RTSAFE_SCORER, mounted by census.sh, coverage.sh and scripts/evaluate.sh), as for the ROS probes.
# Q installs no CMake package, so the probe compiles against Q's source headers, which a patch changes directly.
set(RTSAFE_SCORER /rtsafe/scorer CACHE PATH "competition/rtsafe/scorer, for librtplus and the R+ guard header")
set(Q_SOURCE /ws/src/q CACHE PATH "Q's source folder in the mining image")

find_package(malloc_guard REQUIRED)
include(${RTSAFE_SCORER}/rtplus/rtplus.cmake)

add_executable(q_probe src/q_probe.cpp)
target_compile_features(q_probe PRIVATE cxx_std_20)
target_include_directories(q_probe PRIVATE ${RTSAFE_SCORER}/include ${Q_SOURCE}/q_lib/include ${Q_SOURCE}/infra/include)
target_link_libraries(q_probe rtplus malloc_guard::malloc_guard ${CMAKE_DL_LIBS})
install(TARGETS q_probe DESTINATION lib/${PROJECT_NAME})
