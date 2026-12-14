cmake_minimum_required(VERSION 3.16)
project(rtsafe_realcode_probes LANGUAGES C CXX)

# Probe for the PX4 mining images (targets/px4/Dockerfile). The guard header, the probe report and librtplus come from
# the kernel scorer (RTSAFE_SCORER, mounted by scripts/evaluate.sh), as for the ROS probes. PX4 installs no libraries, so
# the probe is built like the test program in like_test.txt.
set(RTSAFE_SCORER /rtsafe/scorer CACHE PATH "competition/rtsafe/scorer, for librtplus and the R+ guard header")

find_package(malloc_guard REQUIRED)
include(${RTSAFE_SCORER}/rtplus/rtplus.cmake)
include(${RTSAFE_SCORER}/like_test/like_test.cmake)

add_like_test(px4_probe src/px4_probe.cpp /ws/build/px4)
