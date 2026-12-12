// Census probe for any ros2_control controller: loads the controller from its plugin, gives it
// every interface it asks for, backed by plain doubles, activates it and runs guarded update() cycles. Prints the
// report of RT-SWE-Bench's census probes: [rtswe] lines and one [rtswe-json] line.
//   controller_probe <plugin> <controller name> <params file> <cycles> [interface=value ...]
// The params file holds the controller's parameters under its name. An interface not given a value starts at 0.

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "controller_interface/chainable_controller_interface.hpp"
#include "controller_interface/controller_interface.hpp"
#include "hardware_interface/handle.hpp"
#include "hardware_interface/loaned_command_interface.hpp"
#include "hardware_interface/loaned_state_interface.hpp"
#include "lifecycle_msgs/msg/state.hpp"
#include "pluginlib/class_loader.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rtswe_eval/probe.hpp"

namespace
{

constexpr double kPeriodSeconds = 0.002;  // 500 Hz, the UR driver's update rate

// The loaders own the controller's library, so they live until the process ends.
std::shared_ptr<controller_interface::ControllerInterfaceBase> load(const std::string & plugin)
{
  static pluginlib::ClassLoader<controller_interface::ControllerInterface> plain(
    "controller_interface", "controller_interface::ControllerInterface");
  static pluginlib::ClassLoader<controller_interface::ChainableControllerInterface> chainable(
    "controller_interface", "controller_interface::ChainableControllerInterface");
  if (plain.isClassAvailable(plugin)) {return plain.createSharedInstance(plugin);}
  return chainable.createSharedInstance(plugin);
}

hardware_interface::InterfaceDescription describe(const std::string & full_name, double value)
{
  const auto slash = full_name.rfind('/');
  hardware_interface::InterfaceInfo info;
  info.name = full_name.substr(slash + 1);
  info.initial_value = std::to_string(value);
  return hardware_interface::InterfaceDescription(full_name.substr(0, slash), info);
}

int fail(const std::string & what)
{
  std::cerr << "controller_probe: " << what << "\n";
  rclcpp::shutdown();
  return 1;
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 5) {
    std::cerr << "usage: controller_probe <plugin> <controller name> <params file> <cycles> [interface=value ...]\n";
    return 2;
  }
  const std::string plugin = argv[1];
  const std::string name = argv[2];
  const std::string params_file = argv[3];
  const int cycles = std::atoi(argv[4]);
  std::map<std::string, double> initial;
  for (int i = 5; i < argc; ++i) {
    const std::string pair = argv[i];
    const auto eq = pair.find('=');
    initial[pair.substr(0, eq)] = std::stod(pair.substr(eq + 1));
  }
  rclcpp::init(1, argv);

  const auto controller = load(plugin);
  controller_interface::ControllerInterfaceParams params;
  params.controller_name = name;
  params.update_rate = 500;
  params.controller_manager_update_rate = 500;
  params.node_options = controller->define_custom_node_options();
  params.node_options.arguments({"--ros-args", "--params-file", params_file});
  if (controller->init(params) != controller_interface::return_type::OK) {return fail("init failed");}
  if (controller->configure().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE) {
    return fail("configure failed");
  }

  const auto command_config = controller->command_interface_configuration();
  const auto state_config = controller->state_interface_configuration();
  if (command_config.type == controller_interface::interface_configuration_type::ALL ||
      state_config.type == controller_interface::interface_configuration_type::ALL)
  {
    return fail("the controller asks for all interfaces, give it a list in its parameters");
  }
  std::vector<hardware_interface::CommandInterface::SharedPtr> commands;
  std::vector<hardware_interface::LoanedCommandInterface> loaned_commands;
  for (const auto & n : command_config.names) {
    commands.push_back(std::make_shared<hardware_interface::CommandInterface>(describe(n, initial[n])));
    loaned_commands.emplace_back(commands.back(), nullptr);
  }
  std::vector<hardware_interface::StateInterface::SharedPtr> states;
  std::vector<hardware_interface::LoanedStateInterface> loaned_states;
  for (const auto & n : state_config.names) {
    states.push_back(std::make_shared<hardware_interface::StateInterface>(describe(n, initial[n])));
    loaned_states.emplace_back(states.back());
  }
  controller->assign_interfaces(std::move(loaned_commands), std::move(loaned_states));
  if (controller->get_node()->activate().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
    return fail("activate failed");
  }

  const auto update = [&](const rclcpp::Time & t, const rclcpp::Duration & p) {return controller->update(t, p);};
  const auto period = rclcpp::Duration::from_seconds(kPeriodSeconds);
  // After setup: the middleware loads libraries with dlopen, and with librtplus's free first in the search order
  // malloc-guard rejects a dlopen while its hooks are installed.
  rtswe_eval::install_hooks();
  const auto start = rtswe_eval::warm_up(update, rclcpp::Time(0, 0, RCL_ROS_TIME), period);
  if (!start) {return fail("an unguarded warm-up update failed");}
  const auto config = plugin + ", " + std::filesystem::path(params_file).filename().string() + ", " +
    std::to_string(command_config.names.size()) + " command and " + std::to_string(state_config.names.size()) +
    " state interfaces";
  const auto r = rtswe_eval::run_probe(name, config, cycles, update, kPeriodSeconds, *start);
  rtswe_eval::print(r);

  controller->get_node()->deactivate();
  controller->release_interfaces();
  rclcpp::shutdown();
  return 0;
}
