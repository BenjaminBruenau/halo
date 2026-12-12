# Mining image for Ruckig (MIT, Lars Berscheid: online trajectory generation for real-time control) on the shared
# base of the real-code mining images (competition/rtsafe/realcode/Dockerfile), so malloc-guard, the compiler and
# colcon are the same. Ruckig is built with its tests (test-target, doctest) and without its examples and cloud client.
#   docker build -t rtsafe-realcode-ruckig:a8db97a competition/rtsafe/realcode/targets/ruckig
FROM rtsafe-realcode:jazzy

WORKDIR /ws
# Release v0.19.4.
RUN git clone --quiet --filter=blob:none https://github.com/pantor/ruckig.git src/ruckig \
 && git -C src/ruckig checkout --quiet a8db97a4e9c55e5160a3855f739fa3b270df8e4c

RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select ruckig --event-handlers console_direct- console_stderr- status- \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=ON \
        -DBUILD_TESTS=ON \
        -DBUILD_EXAMPLES=OFF \
        -DBUILD_CLOUD_CLIENT=OFF \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache

RUN printf 'ruckig=%s\n' "$(git -C src/ruckig rev-parse HEAD)" >> /opt/rtswe/realcode-source-manifest.txt
