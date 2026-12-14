# Mining image for kalman (MIT, Markus Herb: Kalman filters on Eigen) on the shared base of the real-code mining images
# (competition/rtsafe/realcode/Dockerfile), so malloc-guard, the compiler and colcon are the same.
#   docker build -t rtsafe-realcode-kalman:9f40c2f competition/rtsafe/realcode/targets/kalman
FROM rtsafe-realcode:jazzy

WORKDIR /ws
RUN git clone --quiet --filter=blob:none https://github.com/mherb/kalman.git src/kalman \
 && git -C src/kalman checkout --quiet 9f40c2f7bedb08e964297a00a2b9360036590896

# Its copy of GoogleTest is a submodule from 2018, Ubuntu's works too and needs a newer C++.
RUN sed -i 's|add_subdirectory("external/googletest")|find_package(GTest REQUIRED)|;s|-std=c++11|-std=c++17|' src/kalman/CMakeLists.txt \
 && git -C src/kalman -c user.name=rtsafe -c user.email=rtsafe@localhost commit --quiet -am "Use the installed GoogleTest"

RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select Kalman --event-handlers console_direct- console_stderr- status- \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=ON \
        -DKALMAN_BUILD_EXAMPLES=OFF \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      || { tail -60 log/latest_build/Kalman/stdout_stderr.log; exit 1; }

RUN printf 'kalman=%s\n' 9f40c2f7bedb08e964297a00a2b9360036590896 >> /opt/rtswe/realcode-source-manifest.txt
