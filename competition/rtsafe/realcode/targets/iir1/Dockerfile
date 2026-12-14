# Mining image for iir1 (MIT, Bernd Porr: recursive filters for sample by sample processing) on the shared base of the real-code mining images
# (competition/rtsafe/realcode/Dockerfile), so malloc-guard, the compiler and colcon are the same.
#   docker build -t rtsafe-realcode-iir1:164c12e competition/rtsafe/realcode/targets/iir1
FROM rtsafe-realcode:jazzy

WORKDIR /ws
RUN git clone --quiet --filter=blob:none https://github.com/berndporr/iir1.git src/iir1 \
 && git -C src/iir1 checkout --quiet 164c12e7c7979dd016629adcfa188374caad3233

RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select iir --event-handlers console_direct- console_stderr- status- \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=ON \
        -DIIR1_BUILD_TESTING=ON \
        -DIIR1_BUILD_DEMO=OFF \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      || { tail -60 log/latest_build/iir/stdout_stderr.log; exit 1; }

RUN printf 'iir1=%s\n' 164c12e7c7979dd016629adcfa188374caad3233 >> /opt/rtswe/realcode-source-manifest.txt
