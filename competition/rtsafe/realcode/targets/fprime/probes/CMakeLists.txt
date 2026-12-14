cmake_minimum_required(VERSION 3.16)
project(rtsafe_realcode_probes LANGUAGES C CXX)

# Probe for the F Prime mining images (targets/fprime/Dockerfile). The guard header, the probe report and librtplus come
# from the kernel scorer (RTSAFE_SCORER, mounted by scripts/evaluate.sh), as for the ROS probes. F Prime's components are
# generated in part, so the probe is built like the test program in like_test.txt.
set(RTSAFE_SCORER /rtsafe/scorer CACHE PATH "competition/rtsafe/scorer, for librtplus and the R+ guard header")

find_package(malloc_guard REQUIRED)
include(${RTSAFE_SCORER}/rtplus/rtplus.cmake)
include(${RTSAFE_SCORER}/like_test/like_test.cmake)

add_like_test(fprime_probe src/fprime_probe.cpp /ws/build/FPrime)
