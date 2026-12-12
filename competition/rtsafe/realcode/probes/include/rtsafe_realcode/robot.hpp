// A serial robot with mock_components/GenericSystem hardware for the census probes: one revolute joint per name, with
// limits, a position command interface and position and velocity state interfaces.

#ifndef RTSAFE_REALCODE__ROBOT_HPP_
#define RTSAFE_REALCODE__ROBOT_HPP_

#include <string>
#include <vector>

namespace rtsafe_realcode
{

inline std::string generic_system_robot(const std::vector<std::string> & joints, bool calculate_dynamics)
{
  std::string links = "  <link name=\"world\"/>\n";
  std::string chain;
  std::string hardware;
  std::string parent = "world";
  for (const auto & joint : joints) {
    const std::string child = joint + "_link";
    links += "  <link name=\"" + child + "\"/>\n";
    chain += "  <joint name=\"" + joint + "\" type=\"revolute\">\n    <parent link=\"" + parent +
      "\"/>\n    <child link=\"" + child + "\"/>\n    <axis xyz=\"0 0 1\"/>\n"
      "    <limit lower=\"-3.0\" upper=\"3.0\" effort=\"10.0\" velocity=\"2.0\"/>\n  </joint>\n";
    hardware += "    <joint name=\"" + joint + "\">\n      <command_interface name=\"position\"/>\n"
      "      <state_interface name=\"position\"><param name=\"initial_value\">0.1</param></state_interface>\n"
      "      <state_interface name=\"velocity\"/>\n    </joint>\n";
    parent = child;
  }
  return "<?xml version=\"1.0\"?>\n<robot name=\"probe_robot\">\n" + links + chain +
         "  <ros2_control name=\"probe_system\" type=\"system\">\n    <hardware>\n"
         "      <plugin>mock_components/GenericSystem</plugin>\n      <param name=\"calculate_dynamics\">" +
         (calculate_dynamics ? "true" : "false") + "</param>\n    </hardware>\n" + hardware +
         "  </ros2_control>\n</robot>\n";
}

}  // namespace rtsafe_realcode

#endif  // RTSAFE_REALCODE__ROBOT_HPP_
