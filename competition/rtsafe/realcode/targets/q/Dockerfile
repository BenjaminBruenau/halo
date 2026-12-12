# Mining image for Q (MIT, Joel de Guzman: audio DSP for real-time processing) on the shared base of the real-code
# mining images (competition/rtsafe/realcode/Dockerfile), so malloc-guard, the compiler and colcon are the same. Q is
# built with its tests (Catch, golden files). The tests read WAV files through q_io, which fetches RtAudio (MIT-style
# license) and libremidi (BSD-2-Clause) while the image is built, so a rebuild at scoring time needs no network. The probe
# compiles against Q's source headers.
#   docker build -t rtsafe-realcode-q:b813c79 competition/rtsafe/realcode/targets/q
FROM rtsafe-realcode:jazzy

RUN apt-get update \
 && apt-get install -y --no-install-recommends libasound2-dev \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /ws
# The main branch on 24 November 2026, with its infra submodule.
RUN git clone --quiet https://github.com/cycfi/q.git src/q \
 && git -C src/q checkout --quiet b813c798bd0c12e02c7b8f0abe4944fb17cb8458 \
 && git -C src/q submodule update --init --quiet

# RtAudio's install rule looks for its generated RtAudioConfig files in the top build folder, but inside Q's build it
# writes them into its own. The first build stops before the install step (a target is named), the copy puts the
# files where the rule looks, and they stay in the build folder for every rebuild at scoring time.
RUN . /opt/ros/jazzy/setup.sh \
 && build() { colcon build --packages-select q --event-handlers console_direct- console_stderr- status- "$@" \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=ON \
        -DQ_BUILD_TEST=ON \
        -DQ_BUILD_EXAMPLES=OFF \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      || { tail -60 log/latest_build/q/stdout_stderr.log; exit 1; }; } \
 && build --cmake-target all \
 && cp build/q/_deps/rtaudio-build/RtAudioConfig*.cmake build/q/ \
 && build

RUN printf 'q=%s\n' "$(git -C src/q rev-parse HEAD)" >> /opt/rtswe/realcode-source-manifest.txt
