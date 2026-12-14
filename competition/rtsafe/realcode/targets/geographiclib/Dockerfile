# Mining image for GeographicLib (MIT, Charles Karney: geodesy for navigation) on the shared base of the real-code mining images
# (competition/rtsafe/realcode/Dockerfile), so malloc-guard, the compiler and colcon are the same.
#   docker build -t rtsafe-realcode-geographiclib:48959df competition/rtsafe/realcode/targets/geographiclib
FROM rtsafe-realcode:jazzy

WORKDIR /ws
RUN git clone --quiet --filter=blob:none https://github.com/geographiclib/geographiclib.git src/geographiclib \
 && git -C src/geographiclib checkout --quiet 48959dfc4a581ad29f76b526726a801473767c98

# Build the test programs with everything else.
RUN sed -i 's/ EXCLUDE_FROM_ALL / /' src/geographiclib/tests/CMakeLists.txt \
 && git -C src/geographiclib -c user.name=rtsafe -c user.email=rtsafe@localhost commit --quiet -am "Build the test programs with everything else"

RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select GeographicLib --event-handlers console_direct- console_stderr- status- \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=ON \
        -DBUILD_MANPAGES=OFF \
        -DCONVERT_WARNINGS_TO_ERRORS=OFF \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      || { tail -60 log/latest_build/GeographicLib/stdout_stderr.log; exit 1; }

RUN printf 'geographiclib=%s\n' 48959dfc4a581ad29f76b526726a801473767c98 >> /opt/rtswe/realcode-source-manifest.txt
