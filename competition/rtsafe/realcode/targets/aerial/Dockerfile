# Mining image for the task library of the NVIDIA Aerial framework (Apache-2.0: task graphs, a scheduler for real-time
# worker threads, lock-free queues and timed triggers, used to run 5G radio code) on the shared base of the real-code
# mining images (competition/rtsafe/realcode/Dockerfile). The framework's own build needs CUDA, its log and task libraries
# do not, so the CMakeLists.txt beside this file takes the place of the top one and builds only these two with their tests.
#   docker build -t rtsafe-realcode-aerial:v0.1.0 competition/rtsafe/realcode/targets/aerial
FROM rtsafe-realcode:jazzy

# The versions that cmake/Dependencies.cmake of the framework names. All but googletest are header-only.
RUN clone() { git clone --quiet --depth 1 -c advice.detachedHead=false --branch "$2" "https://github.com/$1" "/opt/aerial-deps/$3"; } \
 && clone google/googletest v1.15.2 googletest \
 && clone odygrd/quill v10.0.1 quill \
 && clone quicknir/wise_enum 3.1.0 wise_enum \
 && clone greg7mdp/parallel-hashmap v2.0.0 parallel-hashmap \
 && clone gsl-lite/gsl-lite v1.0.1 gsl-lite \
 && clone NVIDIA/NVTX v3.2.1 nvtx

WORKDIR /ws
# Release 0.1.0.
RUN git clone --quiet https://github.com/NVIDIA/aerial-framework src/aerial \
 && git -C src/aerial checkout --quiet ec862e6
COPY CMakeLists.txt src/aerial/CMakeLists.txt
RUN git -C src/aerial -c user.name=rtsafe -c user.email=rtsafe@localhost commit --quiet -am "Build the log and task libraries without CUDA"

RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select aerial_task --event-handlers console_direct- console_stderr- status- \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=ON \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    || { grep -E "error|Error" -A4 log/latest_build/aerial_task/stdout_stderr.log | head -60; exit 1; }

RUN printf 'aerial=%s\n' "$(git -C src/aerial rev-parse HEAD)" >> /opt/rtswe/realcode-source-manifest.txt
