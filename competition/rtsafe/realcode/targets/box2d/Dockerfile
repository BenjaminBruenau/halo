# Mining image for Box2D 2.4.1 (MIT, Erin Catto: physics in 2D) on the shared base of the real-code mining images
# (competition/rtsafe/realcode/Dockerfile), so malloc-guard, the compiler and colcon are the same.
#   docker build -t rtsafe-realcode-box2d:9ebbbcd competition/rtsafe/realcode/targets/box2d
FROM rtsafe-realcode:jazzy

WORKDIR /ws
RUN git clone --quiet --filter=blob:none https://github.com/erincatto/box2d.git src/box2d \
 && git -C src/box2d checkout --quiet 9ebbbcd960ad424e03e5de6e66a40764c16f51bc

# Tell ctest about the tests.
RUN printf '\nadd_test(NAME unit_test COMMAND unit_test)\n' >> src/box2d/unit-test/CMakeLists.txt && sed -i 's/^\tadd_subdirectory(unit-test)/\tenable_testing()\n\tadd_subdirectory(unit-test)/' src/box2d/CMakeLists.txt \
 && git -C src/box2d -c user.name=rtsafe -c user.email=rtsafe@localhost commit --quiet -am "Tell ctest about the tests"

# Its copy of doctest does not compile with today's C library unless it leaves signals alone.
RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select box2d --event-handlers console_direct- console_stderr- status- \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=ON \
        -DBOX2D_BUILD_UNIT_TESTS=ON \
        -DBOX2D_BUILD_TESTBED=OFF \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DCMAKE_CXX_FLAGS=-DDOCTEST_CONFIG_NO_POSIX_SIGNALS \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      || { tail -60 log/latest_build/box2d/stdout_stderr.log; exit 1; }

RUN printf 'box2d=%s\n' 9ebbbcd960ad424e03e5de6e66a40764c16f51bc >> /opt/rtswe/realcode-source-manifest.txt
