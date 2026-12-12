# Real-code mining image: RT-SWE-Bench's base image (ROS 2 Jazzy, ros2_controllers at
# d71703b, malloc-guard at cb7c445) plus the sources of more permissively licensed real-time C++ repositories, built
# with their tests, so a patch recompiles only what it touches and the package tests give F.
# ros2_controllers itself is never mined (its real tasks are RT-SWE-Bench's).
#   docker build -t rtsafe-realcode:jazzy competition/rtsafe/realcode
# The base image comes from RT-SWE-Bench's docker/build.sh.
FROM rt-swe-bench/base:jazzy-d71703b

ARG BUILD_JOBS=8
ARG PARALLEL_WORKERS=4

WORKDIR /ws
# Libraries at the versions the base image installs from apt (/opt/rtswe/apt-manifest.txt), so the overlay keeps the
# ABI that ros2_controllers was built against. The UR driver at its Jazzy branch commit of 8 December 2026.
# Licenses: control_toolbox, ros2_control and kinematics_interface Apache-2.0, realtime_tools and the UR driver
# BSD-3-Clause.
RUN clone() { git clone --quiet --filter=blob:none "https://github.com/$1.git" "src/$2" && git -C "src/$2" checkout --quiet "$3"; } \
 && clone ros-controls/control_toolbox control_toolbox 4.11.1 \
 && clone ros-controls/realtime_tools realtime_tools 3.13.0 \
 && clone ros-controls/ros2_control ros2_control 4.48.1 \
 && clone ros-controls/kinematics_interface kinematics_interface 1.7.1 \
 && clone UniversalRobots/Universal_Robots_ROS2_Driver ur_driver 950f5caeca7523b46332c7f6549a530d1940929d \
 && touch src/ros2_control/ros2_control/COLCON_IGNORE src/ros2_control/ros2controlcli/COLCON_IGNORE \
          src/ros2_control/rqt_controller_manager/COLCON_IGNORE \
          src/ur_driver/ur/COLCON_IGNORE src/ur_driver/ur_calibration/COLCON_IGNORE \
          src/ur_driver/ur_moveit_config/COLCON_IGNORE src/ur_driver/ur_robot_driver/COLCON_IGNORE

# Build and test dependencies only: the runtime dependencies of the left-out packages include rviz2 and MoveIt.
RUN apt-get update \
 && rosdep update --rosdistro jazzy \
 && rosdep install --from-paths src --ignore-src -y --rosdistro jazzy \
      -t build -t buildtool -t build_export -t buildtool_export -t test \
 && rm -rf /var/lib/apt/lists/*

ENV MINED_PACKAGES="control_toolbox realtime_tools hardware_interface hardware_interface_testing controller_interface \
controller_manager joint_limits transmission_interface kinematics_interface kinematics_interface_kdl ur_controllers"

# Packages that the base image built (ros2_controllers) are skipped, so their build trees stay as they are.
RUN . /opt/ros/jazzy/setup.sh \
 && MAKEFLAGS=-j${BUILD_JOBS} colcon build --packages-up-to ${MINED_PACKAGES} \
      --packages-skip-build-finished \
      --parallel-workers ${PARALLEL_WORKERS} \
      --event-handlers console_direct- console_stderr- status- \
      --cmake-args -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DBUILD_TESTING=ON \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
 && ccache --show-stats

RUN for d in src/*/; do printf '%s=%s\n' "$(basename "$d")" "$(git -C "$d" rev-parse HEAD)"; done \
      > /opt/rtswe/realcode-source-manifest.txt
