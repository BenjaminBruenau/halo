cmake_minimum_required(VERSION 3.16)
project(rtsafe_realcode_probes LANGUAGES C CXX)

# Census probe for the RTNeural mining image (targets/rtneural/Dockerfile). The guard header, the probe report and
# librtplus come from the kernel scorer (RTSAFE_SCORER, mounted by census.sh, coverage.sh and scripts/evaluate.sh), as
# for the ROS probes. RTNeural installs nothing and its layers are headers, so the probe compiles against its sources,
# which a patch changes directly.
set(RTSAFE_SCORER /rtsafe/scorer CACHE PATH "competition/rtsafe/scorer, for librtplus and the R+ guard header")
set(RTNEURAL_SOURCE /ws/src/rtneural CACHE PATH "RTNeural's source folder in the mining image")

find_package(malloc_guard REQUIRED)
include(${RTSAFE_SCORER}/rtplus/rtplus.cmake)

add_executable(rtneural_probe src/rtneural_probe.cpp)
target_compile_features(rtneural_probe PRIVATE cxx_std_20)
target_include_directories(rtneural_probe PRIVATE ${RTSAFE_SCORER}/include ${RTNEURAL_SOURCE}
  ${RTNEURAL_SOURCE}/modules/json)
target_compile_definitions(rtneural_probe PRIVATE RTNEURAL_NAMESPACE=RTNeural
  RTNEURAL_MODELS="${RTNEURAL_SOURCE}/models/")
target_link_libraries(rtneural_probe rtplus malloc_guard::malloc_guard ${CMAKE_DL_LIBS})
install(TARGETS rtneural_probe DESTINATION lib/${PROJECT_NAME})
