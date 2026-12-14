# Mining images for PX4 (BSD-3-Clause, the flight controller of many drones) on the shared base of the real-code mining
# images (competition/rtsafe/realcode/Dockerfile), so malloc-guard, the compiler and colcon are the same. PX4 is large
# and changes every day, so every task gets an image of its own at the commit right before its change. They share the
# first stage with the tools, the history since 20 January 2026 and the submodules.
#   docker build -t rtsafe-realcode-px4:<change> --build-arg CHANGE=<change> --build-arg TESTS="<test programs>" \
#     competition/rtsafe/realcode/targets/px4
FROM rtsafe-realcode:jazzy AS history

RUN apt-get update -qq && apt-get install -y -qq python3-venv > /dev/null && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/px4-venv
WORKDIR /ws
RUN git clone --quiet --single-branch --shallow-since=2026-01-20 https://github.com/PX4/PX4-Autopilot src/px4 \
 && git -C src/px4 submodule update --quiet --init --recursive --depth 1 --jobs 8 \
 && /opt/px4-venv/bin/pip install --quiet --no-cache-dir -r src/px4/Tools/setup/requirements.txt

FROM history
ARG CHANGE
ARG TESTS
ARG BUILD_JOBS=12
# PX4 names its version after the newest tag, which this short history does not have. Its tests build without fuzztest,
# which no test of a task uses and which does not compile beside the abseil of malloc-guard.
RUN git -C src/px4 checkout --quiet "${CHANGE}~1" \
 && git -C src/px4 submodule update --quiet --init --recursive --depth 1 --jobs 8 \
 && sed -i '1s/.*/if(TRUE)/' src/px4/test/CMakeLists.txt \
 && git -C src/px4 -c user.name=rtsafe -c user.email=rtsafe@localhost commit --quiet -am "Build the tests without fuzztest" \
 && git -C src/px4 -c user.name=rtsafe -c user.email=rtsafe@localhost tag -a v1.17.0 -m "start of the task"

# Only the test programs of the task and what they need. A test that comes with the change is not there yet. The install
# step, which the scorer runs, wants the flight program itself, which no task needs.
RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select px4 --cmake-target uorb_headers --event-handlers console_direct- \
      --cmake-args -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCONFIG=px4_sitl_test -DBUILD_TESTING=ON -DINSTALL_GTEST=OFF \
        -DPYTHON_EXECUTABLE=/opt/px4-venv/bin/python -DPython3_EXECUTABLE=/opt/px4-venv/bin/python \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
 && cmake -DFETCHCONTENT_FULLY_DISCONNECTED=ON build/px4 > /dev/null \
 && mkdir -p build/px4/bin && touch build/px4/bin/px4 && cmake --install build/px4 > /dev/null \
 && for test in ${TESTS}; do \
      if ninja -C build/px4 -t query "${test}" > /dev/null 2>&1; then ninja -C build/px4 -j ${BUILD_JOBS} "${test}" > /tmp/build.log 2>&1 \
        || { grep -E "error|FAILED" /tmp/build.log | head -20; exit 1; }; \
      else echo "comes with the change: ${test}"; fi; done

RUN printf 'px4=%s\n' "$(git -C src/px4 rev-parse HEAD~1)" >> /opt/rtswe/realcode-source-manifest.txt
