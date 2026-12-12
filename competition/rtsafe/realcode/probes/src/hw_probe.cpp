// Census probe for ros2_control's hardware path: a ResourceManager with
// mock_components/GenericSystem hardware (rtsafe_realcode/robot.hpp), all components active. One guarded cycle is
// read() and write(), the hardware half of ros2_control_node's loop, without the controller manager.
//   hw_probe <cycles> <calculate_dynamics 0|1> <joint name>...

#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "hardware_interface/resource_manager.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rtsafe_realcode/robot.hpp"
#include "rtswe_eval/probe.hpp"

namespace
{

constexpr double kPeriodSeconds = 0.002;

}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 4) {
    std::cerr << "usage: hw_probe <cycles> <calculate_dynamics 0|1> <joint name>...\n";
    return 2;
  }
  const int cycles = std::atoi(argv[1]);
  const bool calculate_dynamics = std::string(argv[2]) == "1";
  const std::vector<std::string> joints(argv + 3, argv + argc);
  rclcpp::init(1, argv);

  const auto node = std::make_shared<rclcpp::Node>("hw_probe");
  hardware_interface::ResourceManager rm(
    rtsafe_realcode::generic_system_robot(joints, calculate_dynamics), node->get_node_clock_interface(),
    node->get_node_logging_interface(), true, 500);
  const auto cycle = [&](const rclcpp::Time & time, const rclcpp::Duration & p) {
      const bool ok = rm.read(time, p).result == hardware_interface::return_type::OK &&
        rm.write(time, p).result == hardware_interface::return_type::OK;
      return ok ? controller_interface::return_type::OK : controller_interface::return_type::ERROR;
    };
  const auto period = rclcpp::Duration::from_seconds(kPeriodSeconds);
  // After setup: the middleware loads libraries with dlopen, and with librtplus's free first in the search order
  // malloc-guard rejects a dlopen while its hooks are installed.
  rtswe_eval::install_hooks();
  const auto start = rtswe_eval::warm_up(cycle, rclcpp::Time(0, 0, RCL_ROS_TIME), period);
  if (!start) {
    std::cerr << "hw_probe: an unguarded warm-up cycle failed\n";
    return 1;
  }
  const auto r = rtswe_eval::run_probe(
    "resource_manager", "GenericSystem with " + std::to_string(joints.size()) + " joints, calculate_dynamics " +
    (calculate_dynamics ? "on" : "off") + ", read+write", cycles, cycle, kPeriodSeconds, *start);
  rtswe_eval::print(r);
  rclcpp::shutdown();
  return 0;
}
