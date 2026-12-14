# Mining images for F Prime (Apache-2.0, NASA's flight software framework for small spacecraft) on the shared base of the
# real-code mining images (competition/rtsafe/realcode/Dockerfile). As for PX4 every task gets an image of its own at the
# commit right before its change, over a shared first stage with the history since 20 January 2026 and the tools.
#   docker build -t rtsafe-realcode-fprime:<change> --build-arg CHANGE=<change> --build-arg TESTS="<test programs>" \
#     competition/rtsafe/realcode/targets/fprime
FROM rtsafe-realcode:jazzy AS history

RUN apt-get update -qq && apt-get install -y -qq python3-venv > /dev/null && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/fprime-venv
WORKDIR /ws
RUN git clone --quiet --single-branch --shallow-since=2026-01-20 https://github.com/nasa/fprime src/fprime \
 && git -C src/fprime submodule update --quiet --init --depth 1 \
 && /opt/fprime-venv/bin/pip install --quiet --no-cache-dir -r src/fprime/requirements.txt

FROM history
ARG CHANGE
ARG TESTS
ARG BUILD_JOBS=12
# The tools are pinned per commit. F Prime's code generator fpp comes from the virtual environment, CMake from the system.
# Its tests build without coverage counters and sanitizers, which would change what malloc-guard sees in the loop. Each
# test folder would also search the whole build folder for old coverage files, 35 seconds per run, so that step is out.
ENV PATH=${PATH}:/opt/fprime-venv/bin
RUN git -C src/fprime checkout --quiet "${CHANGE}~1" \
 && git -C src/fprime submodule update --quiet --init --depth 1 \
 && /opt/fprime-venv/bin/pip install --quiet --no-cache-dir -r src/fprime/requirements.txt \
 && sed -i '/file(GLOB_RECURSE GCDA_FILES/d' src/fprime/cmake/target/ut.cmake \
 && git -C src/fprime -c user.name=rtsafe -c user.email=rtsafe@localhost commit --quiet -am "Test without a search for old coverage files"

# Only the test programs of the task and what they need. A test that comes with the change is not there yet.
RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select FPrime --cmake-target help --event-handlers console_direct- \
      --cmake-args -G Ninja -DCMAKE_BUILD_TYPE=Testing -DBUILD_TESTING=ON -DINSTALL_GTEST=OFF -DFPRIME_ENABLE_UT_COVERAGE=OFF \
        -DENABLE_SANITIZER_ADDRESS=OFF -DENABLE_SANITIZER_LEAK=OFF -DENABLE_SANITIZER_UNDEFINED_BEHAVIOR=OFF \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
 && for test in ${TESTS}; do \
      if ninja -C build/FPrime -t query "${test}" > /dev/null 2>&1; then ninja -C build/FPrime -j ${BUILD_JOBS} "${test}" > /tmp/build.log 2>&1 \
        || { grep -E "error|FAILED" /tmp/build.log | head -20; exit 1; }; \
      else echo "comes with the change: ${test}"; fi; done

RUN printf 'fprime=%s\n' "$(git -C src/fprime rev-parse HEAD)" >> /opt/rtswe/realcode-source-manifest.txt
