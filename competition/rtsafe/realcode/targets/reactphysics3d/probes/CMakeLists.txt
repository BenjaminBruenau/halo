cmake_minimum_required(VERSION 3.16)
project(rtsafe_realcode_probes LANGUAGES C CXX)

# Census probe for the ReactPhysics3D mining image (targets/reactphysics3d/Dockerfile). The guard header, the probe report and librtplus
# come from the kernel scorer (RTSAFE_SCORER, mounted by census.sh, coverage.sh and scripts/evaluate.sh), as for the
# ROS probes.
set(RTSAFE_SCORER /rtsafe/scorer CACHE PATH "competition/rtsafe/scorer, for librtplus and the R+ guard header")

find_package(malloc_guard REQUIRED)
find_package(ReactPhysics3D REQUIRED)
include(${RTSAFE_SCORER}/rtplus/rtplus.cmake)

add_executable(reactphysics3d_probe src/reactphysics3d_probe.cpp)
target_compile_features(reactphysics3d_probe PRIVATE cxx_std_20)
target_include_directories(reactphysics3d_probe PRIVATE ${RTSAFE_SCORER}/include)
target_link_libraries(reactphysics3d_probe rtplus ReactPhysics3D::ReactPhysics3D malloc_guard::malloc_guard ${CMAKE_DL_LIBS})
install(TARGETS reactphysics3d_probe DESTINATION lib/${PROJECT_NAME})
