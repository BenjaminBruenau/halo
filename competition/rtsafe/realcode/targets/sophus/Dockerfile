# Mining image for Sophus (MIT, Hauke Strasdat and Steven Lovegrove: Lie groups for 2D and 3D geometry, used in state
# estimation and control) on the shared base of the real-code mining images (competition/rtsafe/realcode/Dockerfile), so
# malloc-guard, the compiler and colcon are the same. Sophus is header-only and is built with its tests.
#   docker build -t rtsafe-realcode-sophus:1.24.6 competition/rtsafe/realcode/targets/sophus
FROM rtsafe-realcode:jazzy

WORKDIR /ws
# Release 1.24.6.
RUN git clone --quiet --filter=blob:none https://github.com/strasdat/Sophus.git src/sophus \
 && git -C src/sophus checkout --quiet d0b7315a0d90fc6143defa54596a3a95d9fa10ec

RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select Sophus --event-handlers console_direct- console_stderr- status- \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=ON \
        -DBUILD_SOPHUS_TESTS=ON \
        -DBUILD_SOPHUS_EXAMPLES=OFF \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    || { tail -60 log/latest_build/Sophus/stdout_stderr.log; exit 1; }

RUN printf 'sophus=%s\n' "$(git -C src/sophus rev-parse HEAD)" >> /opt/rtswe/realcode-source-manifest.txt
