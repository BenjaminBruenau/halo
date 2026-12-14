# Mining image for NeuralAmpModelerCore (MIT, Steven Atkinson: neural networks that model guitar amplifiers inside an
# audio callback) on the shared base of the real-code mining images (competition/rtsafe/realcode/Dockerfile), so
# malloc-guard, the compiler and colcon are the same. All tests of the library are one program without a test framework,
# which stops at the first failed assertion, so the image adds the one line that makes it known to ctest.
#   docker build -t rtsafe-realcode-nam:a17870c competition/rtsafe/realcode/targets/nam
FROM rtsafe-realcode:jazzy

WORKDIR /ws
# Version 0.7.0, 11 December 2026, with its submodules Eigen and AudioDSPTools.
RUN git clone --quiet https://github.com/sdatkinson/NeuralAmpModelerCore.git src/nam \
 && git -C src/nam checkout --quiet a17870c \
 && git -C src/nam submodule update --init --quiet

RUN printf '\nenable_testing()\nadd_test(NAME run_tests COMMAND run_tests WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})\n' \
      >> src/nam/CMakeLists.txt \
 && git -C src/nam -c user.name=rtsafe -c user.email=rtsafe@localhost commit --quiet -am "Tell ctest about the tests"

# The other programs of the folder tools/ treat warnings as errors and no task needs them.
RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select NAM --event-handlers console_direct- console_stderr- status- \
      --cmake-target run_tests --cmake-target-skip-unavailable \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=ON \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      || { tail -60 log/latest_build/NAM/stdout_stderr.log; exit 1; }

RUN printf 'nam=%s\n' "$(git -C src/nam rev-parse HEAD~1)" >> /opt/rtswe/realcode-source-manifest.txt
