// Census probe for ros2_control's own real-time loop: a ControllerManager on a robot with
// mock_components/GenericSystem hardware and joint limits (rtsafe_realcode/robot.hpp), running joint_state_broadcaster
// and forward_command_controller. One guarded cycle is read(), update() and write(), as ros2_control_node runs them.
//   cm_probe <cycles> <calculate_dynamics 0|1> <joint name>...
// Allocations inside the two controllers belong to ros2_controllers, which is never mined, so the census
// keeps only sites in ros2_control.

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "controller_manager/controller_manager.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rtsafe_realcode/robot.hpp"
#include "rtswe_eval/probe.hpp"

namespace
{

constexpr double kPeriodSeconds = 0.002;

int fail(const std::string & what)
{
  std::cerr << "cm_probe: " << what << "\n";
  rclcpp::shutdown();
  return 1;
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 4) {
    std::cerr << "usage: cm_probe <cycles> <calculate_dynamics 0|1> <joint name>...\n";
    return 2;
  }
  const int cycles = std::atoi(argv[1]);
  const bool calculate_dynamics = std::string(argv[2]) == "1";
  const std::vector<std::string> joints(argv + 3, argv + argc);
  rclcpp::init(1, argv);

  const auto executor = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
  const auto cm = std::make_shared<controller_manager::ControllerManager>(
    executor, rtsafe_realcode::generic_system_robot(joints, calculate_dynamics), true);
  const auto period = rclcpp::Duration::from_seconds(kPeriodSeconds);
  rclcpp::Time t(0, 0, cm->get_trigger_clock()->get_clock_type());
  const auto cycle = [&](const rclcpp::Time & time, const rclcpp::Duration & p) {
      cm->read(time, p);
      const auto ret = cm->update(time, p);
      cm->write(time, p);
      return ret;
    };

  // The manager starts controller nodes without the process's parameter files, so the parameters are set on the
  // controller's node after loading, before it is configured.
  const std::vector<std::tuple<std::string, std::string, std::vector<rclcpp::Parameter>>> controllers = {
    {"joint_state_broadcaster", "joint_state_broadcaster/JointStateBroadcaster", {}},
    {"forward_position_controller", "forward_command_controller/ForwardCommandController",
     {rclcpp::Parameter("joints", joints),
      rclcpp::Parameter("interface_name", "position")}},
  };
  for (const auto & [name, type, parameters] : controllers) {
    const auto controller = cm->load_controller(name, type);
    if (!controller) {return fail("cannot load " + name);}
    for (const auto & parameter : parameters) {controller->get_node()->set_parameter(parameter);}
    if (cm->configure_controller(name) != controller_interface::return_type::OK) {
      return fail("cannot configure " + name);
    }
  }
  // The manager switches controllers inside update(), so the loop runs while switch_controller waits.
  std::atomic<bool> run{true};
  std::thread loop([&] {
      rclcpp::Time time = t;
      while (run) {
        cycle(time, period);
        time = time + period;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    });
  const auto switched = cm->switch_controller(
    {"joint_state_broadcaster", "forward_position_controller"}, {},
    controller_manager_msgs::srv::SwitchController::Request::STRICT, true, rclcpp::Duration::from_seconds(5.0));
  run = false;
  loop.join();
  if (switched != controller_interface::return_type::OK) {return fail("cannot activate the controllers");}

  t = t + rclcpp::Duration::from_seconds(10.0);
  // After setup: the middleware loads libraries with dlopen, and with librtplus's free first in the search order
  // malloc-guard rejects a dlopen while its hooks are installed.
  rtswe_eval::install_hooks();
  const auto start = rtswe_eval::warm_up(cycle, t, period);
  if (!start) {return fail("an unguarded warm-up cycle failed");}
  const auto r = rtswe_eval::run_probe(
    "controller_manager", "GenericSystem with " + std::to_string(joints.size()) + " joints, calculate_dynamics " +
    (calculate_dynamics ? "on" : "off") + ", joint_state_broadcaster and forward_command_controller, "
    "read+update+write", cycles, cycle, kPeriodSeconds, *start);
  rtswe_eval::print(r);
  rclcpp::shutdown();
  return 0;
}
