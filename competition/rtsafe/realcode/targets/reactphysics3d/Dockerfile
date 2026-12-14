# Mining image for ReactPhysics3D 0.10.2 (zlib licence, Daniel Chappuis: physics in 3D) on the shared base of the real-code mining images
# (competition/rtsafe/realcode/Dockerfile), so malloc-guard, the compiler and colcon are the same.
#   docker build -t rtsafe-realcode-reactphysics3d:cd958bb competition/rtsafe/realcode/targets/reactphysics3d
FROM rtsafe-realcode:jazzy

WORKDIR /ws
RUN git clone --quiet --filter=blob:none https://github.com/DanielChappuis/reactphysics3d.git src/reactphysics3d \
 && git -C src/reactphysics3d checkout --quiet cd958bbc0c6e84a869388cba6613f10cc645b3cb

RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select ReactPhysics3D --event-handlers console_direct- console_stderr- status- \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=ON \
        -DRP3D_COMPILE_TESTS=ON \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      || { tail -60 log/latest_build/ReactPhysics3D/stdout_stderr.log; exit 1; }

RUN printf 'reactphysics3d=%s\n' cd958bbc0c6e84a869388cba6613f10cc645b3cb >> /opt/rtswe/realcode-source-manifest.txt
