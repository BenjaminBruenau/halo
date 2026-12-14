cmake_minimum_required(VERSION 3.16)
project(rtsafe_realcode_probes LANGUAGES C CXX)

# Census probe for the NeuralAmpModelerCore mining image (targets/nam/Dockerfile). The guard header, the probe report and
# librtplus come from the kernel scorer (RTSAFE_SCORER, mounted by census.sh, coverage.sh and scripts/evaluate.sh), as
# for the ROS probes. The library has no library target of its own, so the probe compiles its sources, which a patch
# changes directly.
set(RTSAFE_SCORER /rtsafe/scorer CACHE PATH "competition/rtsafe/scorer, for librtplus and the R+ guard header")
set(NAM_SOURCE /ws/src/nam CACHE PATH "NeuralAmpModelerCore's source folder in the mining image")

find_package(malloc_guard REQUIRED)
include(${RTSAFE_SCORER}/rtplus/rtplus.cmake)

file(GLOB_RECURSE NAM_SOURCES CONFIGURE_DEPENDS ${NAM_SOURCE}/NAM/*.cpp)
add_library(nam STATIC ${NAM_SOURCES})
target_compile_features(nam PUBLIC cxx_std_20)
target_include_directories(nam PUBLIC ${NAM_SOURCE} ${NAM_SOURCE}/NAM)
target_include_directories(nam SYSTEM PUBLIC ${NAM_SOURCE}/Dependencies/eigen ${NAM_SOURCE}/Dependencies/nlohmann)
target_compile_definitions(nam PUBLIC NAM_ENABLE_A2_FAST)

add_executable(nam_probe src/nam_probe.cpp)
target_include_directories(nam_probe PRIVATE ${RTSAFE_SCORER}/include)
target_compile_definitions(nam_probe PRIVATE NAM_MODELS="${NAM_SOURCE}/example_models/")
# The model types register themselves in static objects, which a plain static link would leave out.
target_link_libraries(nam_probe rtplus $<LINK_LIBRARY:WHOLE_ARCHIVE,nam> malloc_guard::malloc_guard ${CMAKE_DL_LIBS})
install(TARGETS nam_probe DESTINATION lib/${PROJECT_NAME})
