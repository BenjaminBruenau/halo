# Mining image for RBDL (zlib licence, Martin Felis: rigid body dynamics for robot control) on the shared base of the real-code mining images
# (competition/rtsafe/realcode/Dockerfile), so malloc-guard, the compiler and colcon are the same.
#   docker build -t rtsafe-realcode-rbdl:d30180d competition/rtsafe/realcode/targets/rbdl
FROM rtsafe-realcode:jazzy

# RBDL's tests are written for the second version of Catch2, Ubuntu ships the third.
RUN git clone --quiet --depth 1 --branch v2.13.10 https://github.com/catchorg/Catch2.git /tmp/catch2 \
 && cmake -S /tmp/catch2 -B /tmp/catch2/build -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX=/opt/catch2 > /dev/null \
 && cmake --install /tmp/catch2/build > /dev/null && rm -rf /tmp/catch2

WORKDIR /ws
RUN git clone --quiet --filter=blob:none https://github.com/rbdl/rbdl.git src/rbdl \
 && git -C src/rbdl checkout --quiet d30180db66eb395f1fc768ecd0beab6554f2c927

# Tell ctest about the tests.
RUN printf '\nENABLE_TESTING ()\nADD_TEST (NAME rbdl_tests COMMAND rbdl_tests)\n' >> src/rbdl/tests/CMakeLists.txt && sed -i '0,/^PROJECT/s//ENABLE_TESTING ()\nPROJECT/' src/rbdl/CMakeLists.txt \
 && git -C src/rbdl -c user.name=rtsafe -c user.email=rtsafe@localhost commit --quiet -am "Tell ctest about the tests"

RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select RBDL --event-handlers console_direct- console_stderr- status- \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=ON \
        -DRBDL_BUILD_TESTS=ON \
        -DRBDL_BUILD_EXECUTABLES=OFF \
        -DCatch2_DIR=/opt/catch2/lib/cmake/Catch2 \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      || { tail -60 log/latest_build/RBDL/stdout_stderr.log; exit 1; }

RUN printf 'rbdl=%s\n' d30180db66eb395f1fc768ecd0beab6554f2c927 >> /opt/rtswe/realcode-source-manifest.txt
