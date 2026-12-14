# Mining image for qpmad (Apache-2.0, Alexander Sherikov: quadratic programs for model predictive control) on the shared base of the real-code mining images
# (competition/rtsafe/realcode/Dockerfile), so malloc-guard, the compiler and colcon are the same.
#   docker build -t rtsafe-realcode-qpmad:11602ec competition/rtsafe/realcode/targets/qpmad
FROM rtsafe-realcode:jazzy

WORKDIR /ws
RUN git clone --quiet --filter=blob:none https://github.com/asherikov/qpmad.git src/qpmad \
 && git -C src/qpmad checkout --quiet 11602ec9f87a62a97ba8318ebd81da6646f3c631

RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select qpmad --event-handlers console_direct- console_stderr- status- \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=ON \
        -DQPMAD_BUILD_TESTS=ON \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      || { tail -60 log/latest_build/qpmad/stdout_stderr.log; exit 1; }

RUN printf 'qpmad=%s\n' 11602ec9f87a62a97ba8318ebd81da6646f3c631 >> /opt/rtswe/realcode-source-manifest.txt
