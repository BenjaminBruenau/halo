# Mining image for RTNeural (BSD-3-Clause, Jatin Chowdhury: neural network layers for real-time audio) on the shared base
# of the real-code mining images (competition/rtsafe/realcode/Dockerfile), so malloc-guard, the compiler and colcon are
# the same. RTNeural is built with its tests (GoogleTest, outputs of TensorFlow and PyTorch as references) and its STL
# backend, whose layers are plain C++ loops. CPM fetches GoogleTest while the image is built and keeps it in its cache,
# so a rebuild at scoring time needs no network.
#   docker build -t rtsafe-realcode-rtneural:c74c295 competition/rtsafe/realcode/targets/rtneural
FROM rtsafe-realcode:jazzy

ENV CPM_SOURCE_CACHE=/opt/cpm
WORKDIR /ws
# The main branch on 6 December 2026, without the submodules, which only the other backends need.
RUN git clone --quiet https://github.com/jatinchowdhury18/RTNeural.git src/rtneural \
 && git -C src/rtneural checkout --quiet c74c295cf3701df121fe940e6d5071248fe2bb92

RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select RTNeural --event-handlers console_direct- console_stderr- status- \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DCMAKE_CXX_STANDARD=20 \
        -DBUILD_TESTING=ON \
        -DBUILD_TESTS=ON \
        -DRTNEURAL_STL=ON \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      || { tail -60 log/latest_build/RTNeural/stdout_stderr.log; exit 1; }

RUN printf 'rtneural=%s\n' "$(git -C src/rtneural rev-parse HEAD)" >> /opt/rtswe/realcode-source-manifest.txt
