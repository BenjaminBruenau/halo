#!/usr/bin/env bash
# Make Halo's trainer image ready to score the real-code tasks of one family of libraries without Docker: a workspace
# at the tasks' commits, /workspaces/sophus or /workspaces/ros (control_toolbox, kinematics_interface and the UR
# driver's controllers on ROS 2 Jazzy). It is built at the path /ws, because CMake's build folders hold absolute paths.
# scripts/evaluate_in_image.sh puts a copy there again for every patch it scores. Sophus takes about half a minute and
# ROS about two minutes. Both need the internet. A workspace that exists is kept. CMAKE_BUILD_PARALLEL_LEVEL limits the
# compilers per package, of which up to four build at once (a compiler takes up to 1.5 GB).
#   bash prepare_workspaces.sh <sophus | ros>      (as root, inside the image)
set -euo pipefail
FAMILY=$1
[[ ! -d /workspaces/$FAMILY ]] || exit 0
RTSAFE=$(cd "$(dirname "$0")/../.." && pwd)
SOPHUS=d0b7315a0d90fc6143defa54596a3a95d9fa10ec
UR_DRIVER=950f5caeca7523b46332c7f6549a530d1940929d
# ROS's package server keeps only the newest versions. Its snapshots never change, and this one holds the versions that
# the tasks were checked with.
ROS_SNAPSHOT=2026-11-16
ROS_KEY=4B63CF8FDE49746E98FA01DDAD19BAB3CBF125EA
ROS_PACKAGES=(ament-cmake ament-cmake-gmock angles backward-ros control-msgs controller-interface controller-manager
  eigen3-cmake-module filters generate-parameter-library geometry-msgs hardware-interface hardware-interface-testing
  joint-trajectory-controller kdl-parser lifecycle-msgs pluginlib rclcpp rclcpp-lifecycle rcutils realtime-tools
  ros2-control-cmake ros2-control-test-assets rosidl-default-generators rsl std-msgs std-srvs tf2 tf2-eigen-kdl
  tf2-geometry-msgs tf2-ros trajectory-msgs ur-msgs)
CMAKE_ARGS=(-G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=ON)
export DEBIAN_FRONTEND=noninteractive

# The package servers sometimes accept a connection and never answer: three tries of two minutes each.
update() { timeout 120 apt-get update -qq || timeout 120 apt-get update -qq || timeout 120 apt-get update -qq; }
install() { apt-get install -y -qq --no-install-recommends -o Acquire::Retries=3 "$@" > /dev/null; }
clone() {
  git clone --quiet --filter=blob:none "https://github.com/$1.git" "/ws/src/$2"
  git -C "/ws/src/$2" checkout --quiet "$3"
}

mkdir -p /rtsafe /workspaces
ln -sfn "$RTSAFE/scorer" /rtsafe/scorer
update
install curl gnupg libeigen3-dev=3.4.0-4build0.1 libfmt-dev=9.1.0+ds1-2
pip install --quiet --no-cache-dir --root-user-action=ignore colcon-common-extensions==0.3.0
[[ -d /opt/malloc_guard ]] || bash "$RTSAFE/scorer/build_malloc_guard.sh" /opt/malloc_guard

rm -rf /ws  # what an earlier try left behind
if [[ $FAMILY == sophus ]]; then
  mkdir -p /ws/src/rtsafe_realcode_probes && cd /ws
  clone strasdat/Sophus sophus "$SOPHUS"
  cat > env.sh <<'EOF'
export BUILD_NAMED_TESTS=1 CMAKE_PREFIX_PATH=/opt/malloc_guard:/ws/install/Sophus LD_LIBRARY_PATH=/opt/malloc_guard/lib
EOF
  # Configured only: each patch builds the tests that its task names.
  CMAKE_PREFIX_PATH=/opt/malloc_guard colcon build --packages-select Sophus --cmake-target help \
    --cmake-args "${CMAKE_ARGS[@]}" -DBUILD_SOPHUS_TESTS=ON -DBUILD_SOPHUS_EXAMPLES=OFF
else
  curl -sSf --retry 3 --max-time 60 "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x$ROS_KEY" \
    | gpg --dearmor --yes -o /usr/share/keyrings/ros-snapshots.gpg
  echo "deb [signed-by=/usr/share/keyrings/ros-snapshots.gpg]" \
    "http://snapshots.ros.org/jazzy/$ROS_SNAPSHOT/ubuntu noble main" > /etc/apt/sources.list.d/ros-snapshot.list
  update
  install libexpected-dev "${ROS_PACKAGES[@]/#/ros-jazzy-}"
  # A test of the UR driver uses the states of a lifecycle node and gets their header through this one. The packaged
  # version no longer includes it, the version that the tasks were made with does.
  sed -i '0,/^#include "/s//#include "lifecycle_msgs\/msg\/state.hpp"\n&/' \
    /opt/ros/jazzy/include/controller_interface/controller_interface/controller_interface_base.hpp
  mkdir -p /ws/src/rtsafe_realcode_probes && cd /ws
  clone ros-controls/control_toolbox control_toolbox 4.11.1
  clone ros-controls/kinematics_interface kinematics_interface 1.7.1
  clone UniversalRobots/Universal_Robots_ROS2_Driver ur_driver "$UR_DRIVER"
  cat > env.sh <<'EOF'
source /opt/ros/jazzy/setup.bash
export CMAKE_PREFIX_PATH=/opt/malloc_guard:$CMAKE_PREFIX_PATH LD_LIBRARY_PATH=/opt/malloc_guard/lib:$LD_LIBRARY_PATH
EOF
  set +u  # ROS's setup scripts read unset variables
  source env.sh
  set -u
  build() { colcon build --packages-ignore kinematics_interface_pinocchio "$@" --cmake-args "${CMAKE_ARGS[@]}"; }
  build --packages-up-to control_toolbox kinematics_interface_kdl ur_controllers --packages-skip ur_controllers
  # The CMake file of ur_controllers does not say that one of its sources needs this generated header. With few compilers
  # the source comes first and fails, so the header is made before the rest.
  build --packages-select ur_controllers --cmake-target twist_controller_parameters
  build --packages-select ur_controllers
fi
cd / && mv /ws "/workspaces/$FAMILY" && mkdir /ws
