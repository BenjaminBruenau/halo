// Census probes for library code that controllers call once per cycle: control_toolbox's Pid, PidROS and its
// control_filters, and the KDL plugin of kinematics_interface. Each probe sets the object up the way the package's own
// tests do, then calls its real-time method in guarded cycles. Prints the report of RT-SWE-Bench's census probes.
//   lib_probe <probe name> <cycles>
// Probe names: pid_ros, pid_conditional_integration, pid_back_calculation, low_pass_double, low_pass_wrench,
// exponential_double, rate_limiter_double, gravity_compensation, kdl_<method> for each method of
// kinematics_interface_kdl and kinematics_vector_overloads (see kdl_probes).

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "control_filters/exponential_filter.hpp"
#include "control_filters/gravity_compensation.hpp"
#include "control_filters/low_pass_filter.hpp"
#include "control_filters/rate_limiter.hpp"
#include "control_toolbox/pid.hpp"
#include "control_toolbox/pid_ros.hpp"
#include "geometry_msgs/msg/wrench_stamped.hpp"
#include "kinematics_interface/kinematics_interface.hpp"
#include "pluginlib/class_loader.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"
#include "ros2_control_test_assets/descriptions.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rtswe_eval/probe.hpp"

namespace
{

constexpr double kPeriodSeconds = 0.001;
// Longer than the 15 characters std::string keeps without the heap, as a namespaced multi-robot frame is.
const char * const kLongFrame = "robot_1/tool0_force_sensor";

using Step = std::function<void(int)>;  // one real-time call; the argument is the cycle number

rclcpp::Node::SharedPtr node_with(const std::string & name, const std::vector<rclcpp::Parameter> & parameters)
{
  return std::make_shared<rclcpp::Node>(name, rclcpp::NodeOptions().parameter_overrides(parameters));
}

template <typename T>
std::shared_ptr<filters::FilterBase<T>> configured(
  std::shared_ptr<filters::FilterBase<T>> filter, const rclcpp::Node::SharedPtr & node)
{
  if (!filter->configure("", node->get_name(), node->get_node_logging_interface(),
                         node->get_node_parameters_interface()))
  {
    std::cerr << "lib_probe: cannot configure the filter of " << node->get_name() << "\n";
    std::exit(1);
  }
  return filter;
}

geometry_msgs::msg::WrenchStamped wrench(const std::string & frame)
{
  geometry_msgs::msg::WrenchStamped w;
  w.header.frame_id = frame;
  w.wrench.force.x = 1.0;
  w.wrench.force.z = -9.0;
  w.wrench.torque.y = 0.3;
  return w;
}

// The KDL plugin on the 3-joint arm of kinematics_interface's own tests (ros2_control_test_assets' urdf_head and
// urdf_tail, tip link3), with the same parameters.
std::shared_ptr<kinematics_interface::KinematicsInterface> kdl()
{
  static pluginlib::ClassLoader<kinematics_interface::KinematicsInterface> loader(
    "kinematics_interface", "kinematics_interface::KinematicsInterface");
  static auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("kdl_probe");
  const std::string urdf =
    std::string(ros2_control_test_assets::urdf_head) + std::string(ros2_control_test_assets::urdf_tail);
  node->declare_parameter("verbose", false);
  node->declare_parameter("robot_description", urdf);
  node->declare_parameter("tip", std::string("link3"));
  node->declare_parameter("base", std::string(""));
  node->declare_parameter("alpha", 0.005);
  auto ik = loader.createSharedInstance("kinematics_interface_kdl/KinematicsInterfaceKDL");
  if (!ik->initialize(urdf, node->get_node_parameters_interface(), "")) {
    std::cerr << "lib_probe: the KDL plugin does not initialize\n";
    std::exit(1);
  }
  return ik;
}

// A kinematics plugin whose Eigen methods do not allocate, so a probe of the std::vector overloads sees only what
// the KinematicsInterface base class itself does.
class FixedKinematics : public kinematics_interface::KinematicsInterface
{
public:
  using KinematicsInterface::calculate_jacobian;
  using KinematicsInterface::calculate_jacobian_inverse;
  using KinematicsInterface::calculate_link_transform;
  using KinematicsInterface::convert_cartesian_deltas_to_joint_deltas;
  using KinematicsInterface::convert_joint_deltas_to_cartesian_deltas;

  bool initialize(
    const std::string &, std::shared_ptr<rclcpp::node_interfaces::NodeParametersInterface>,
    const std::string &) override
  {
    return true;
  }
  bool convert_cartesian_deltas_to_joint_deltas(
    const Eigen::VectorXd & joint_pos, const Eigen::Matrix<double, 6, 1> & delta_x, const std::string &,
    Eigen::VectorXd & delta_theta) override
  {
    delta_theta.setConstant(delta_x[0] + joint_pos[0]);
    return true;
  }
  bool convert_joint_deltas_to_cartesian_deltas(
    const Eigen::VectorXd & joint_pos, const Eigen::VectorXd & delta_theta, const std::string &,
    Eigen::Matrix<double, 6, 1> & delta_x) override
  {
    delta_x.setConstant(delta_theta[0] + joint_pos[0]);
    return true;
  }
  bool calculate_link_transform(
    const Eigen::VectorXd & joint_pos, const std::string &, Eigen::Isometry3d & transform) override
  {
    transform = Eigen::Isometry3d::Identity();
    transform.translation().x() = joint_pos[0];
    return true;
  }
  bool calculate_jacobian(
    const Eigen::VectorXd & joint_pos, const std::string &,
    Eigen::Matrix<double, 6, Eigen::Dynamic> & jacobian) override
  {
    jacobian.setConstant(joint_pos[0]);
    return true;
  }
  bool calculate_jacobian_inverse(
    const Eigen::VectorXd & joint_pos, const std::string &,
    Eigen::Matrix<double, Eigen::Dynamic, 6> & jacobian_inverse) override
  {
    jacobian_inverse.setConstant(joint_pos[0]);
    return true;
  }
};

// One probe per method, with the Eigen and the std::vector overloads.
std::map<std::string, std::function<Step()>> kdl_probes()
{
  const std::string tip = "link3";
  return {
    {"kdl_link_transform", [tip] {
        auto ik = kdl();
        auto q = std::make_shared<Eigen::VectorXd>(Eigen::VectorXd::Zero(3));
        auto x = std::make_shared<Eigen::Isometry3d>();
        return Step([ik, q, x, tip](int k) {(*q)[0] = 0.001 * k; ik->calculate_link_transform(*q, tip, *x);});
      }},
    {"kdl_jacobian", [tip] {
        auto ik = kdl();
        auto q = std::make_shared<Eigen::VectorXd>(Eigen::VectorXd::Zero(3));
        auto j = std::make_shared<Eigen::Matrix<double, 6, Eigen::Dynamic>>(6, 3);
        return Step([ik, q, j, tip](int k) {(*q)[0] = 0.001 * k; ik->calculate_jacobian(*q, tip, *j);});
      }},
    {"kdl_jacobian_inverse", [tip] {
        auto ik = kdl();
        auto q = std::make_shared<Eigen::VectorXd>(Eigen::VectorXd::Zero(3));
        auto j = std::make_shared<Eigen::Matrix<double, Eigen::Dynamic, 6>>(3, 6);
        return Step([ik, q, j, tip](int k) {(*q)[0] = 0.001 * k; ik->calculate_jacobian_inverse(*q, tip, *j);});
      }},
    {"kdl_cartesian_to_joint", [tip] {
        auto ik = kdl();
        auto q = std::make_shared<Eigen::VectorXd>(Eigen::VectorXd::Zero(3));
        auto dx = std::make_shared<Eigen::Matrix<double, 6, 1>>(Eigen::Matrix<double, 6, 1>::Zero());
        auto dq = std::make_shared<Eigen::VectorXd>(Eigen::VectorXd::Zero(3));
        return Step([ik, q, dx, dq, tip](int k) {
            (*dx)[0] = 0.001 * k;
            ik->convert_cartesian_deltas_to_joint_deltas(*q, *dx, tip, *dq);
          });
      }},
    {"kdl_joint_to_cartesian", [tip] {
        auto ik = kdl();
        auto q = std::make_shared<Eigen::VectorXd>(Eigen::VectorXd::Zero(3));
        auto dq = std::make_shared<Eigen::VectorXd>(Eigen::VectorXd::Zero(3));
        auto dx = std::make_shared<Eigen::Matrix<double, 6, 1>>();
        return Step([ik, q, dq, dx, tip](int k) {
            (*dq)[0] = 0.001 * k;
            ik->convert_joint_deltas_to_cartesian_deltas(*q, *dq, tip, *dx);
          });
      }},
    {"kinematics_vector_overloads", [tip] {
        // All five std::vector overloads of the base class, one after the other in each cycle.
        auto ik = std::make_shared<FixedKinematics>();
        auto q = std::make_shared<std::vector<double>>(3, 0.0);
        auto dx = std::make_shared<std::vector<double>>(6, 0.0);
        auto dq = std::make_shared<std::vector<double>>(3, 0.0);
        auto x = std::make_shared<Eigen::Isometry3d>();
        auto j = std::make_shared<Eigen::Matrix<double, 6, Eigen::Dynamic>>(6, 3);
        auto ji = std::make_shared<Eigen::Matrix<double, Eigen::Dynamic, 6>>(3, 6);
        return Step([ik, q, dx, dq, x, j, ji, tip](int k) {
            (*q)[0] = 0.001 * k;
            ik->convert_cartesian_deltas_to_joint_deltas(*q, *dx, tip, *dq);
            ik->convert_joint_deltas_to_cartesian_deltas(*q, *dq, tip, *dx);
            ik->calculate_link_transform(*q, tip, *x);
            ik->calculate_jacobian(*q, tip, *j);
            ik->calculate_jacobian_inverse(*q, tip, *ji);
          });
      }},
    {"kdl_cartesian_to_joint_vector", [tip] {
        auto ik = kdl();
        auto q = std::make_shared<std::vector<double>>(3, 0.0);
        auto dx = std::make_shared<std::vector<double>>(6, 0.0);
        auto dq = std::make_shared<std::vector<double>>(3, 0.0);
        return Step([ik, q, dx, dq, tip](int k) {
            (*dx)[0] = 0.001 * k;
            ik->convert_cartesian_deltas_to_joint_deltas(*q, *dx, tip, *dq);
          });
      }},
    {"kdl_joint_to_cartesian_vector", [tip] {
        auto ik = kdl();
        auto q = std::make_shared<std::vector<double>>(3, 0.0);
        auto dq = std::make_shared<std::vector<double>>(3, 0.0);
        auto dx = std::make_shared<std::vector<double>>(6, 0.0);
        return Step([ik, q, dq, dx, tip](int k) {
            (*dq)[0] = 0.001 * k;
            ik->convert_joint_deltas_to_cartesian_deltas(*q, *dq, tip, *dx);
          });
      }},
  };
}

// control_toolbox::Pid alone, without PidROS's node and publisher, with the output limited so the anti-windup acts.
Step pid_step(control_toolbox::AntiWindupStrategy::Value type)
{
  control_toolbox::AntiWindupStrategy antiwindup;
  antiwindup.type = type;
  antiwindup.i_max = 5.0;
  antiwindup.i_min = -5.0;
  antiwindup.tracking_time_constant = 0.1;
  auto pid = std::make_shared<control_toolbox::Pid>(2.0, 1.0, 0.05, 3.0, -3.0, antiwindup);
  return Step([pid](int k) {pid->compute_command(4.0 * std::sin(0.01 * k), kPeriodSeconds);});
}

// Each entry builds its object and returns the step. Objects live in the closures.
std::map<std::string, std::function<Step()>> probes()
{
  return {
    {"pid_ros", [] {
        // State publishing is on, as in the package's publisher tests.
        auto node = node_with("pid_ros_probe", {});
        auto pid = std::make_shared<control_toolbox::PidROS>(node, "pid", "pid", true);
        control_toolbox::AntiWindupStrategy antiwindup;
        antiwindup.type = control_toolbox::AntiWindupStrategy::CONDITIONAL_INTEGRATION;
        antiwindup.i_max = 5.0;
        antiwindup.i_min = -5.0;
        if (!pid->initialize_from_args(1.0, 0.5, 0.01, 10.0, -10.0, antiwindup, false)) {
          std::cerr << "lib_probe: PidROS initialize_from_args failed\n";
          std::exit(1);
        }
        const auto dt = rclcpp::Duration::from_seconds(kPeriodSeconds);
        return Step([node, pid, dt](int k) {pid->compute_command(std::sin(0.01 * k), dt);});
      }},
    {"pid_conditional_integration", [] {return pid_step(control_toolbox::AntiWindupStrategy::CONDITIONAL_INTEGRATION);}},
    {"pid_back_calculation", [] {return pid_step(control_toolbox::AntiWindupStrategy::BACK_CALCULATION);}},
    {"low_pass_double", [] {
        auto node = node_with("low_pass_double_probe", {
          rclcpp::Parameter("sampling_frequency", 1000.0), rclcpp::Parameter("damping_frequency", 20.5),
          rclcpp::Parameter("damping_intensity", 1.25)});
        auto filter = configured<double>(std::make_shared<control_filters::LowPassFilter<double>>(), node);
        auto out = std::make_shared<double>();
        return Step([node, filter, out](int k) {filter->update(std::sin(0.01 * k), *out);});
      }},
    {"low_pass_wrench", [] {
        auto node = node_with("low_pass_wrench_probe", {
          rclcpp::Parameter("sampling_frequency", 1000.0), rclcpp::Parameter("damping_frequency", 20.5),
          rclcpp::Parameter("damping_intensity", 1.25)});
        using W = geometry_msgs::msg::WrenchStamped;
        auto filter = configured<W>(std::make_shared<control_filters::LowPassFilter<W>>(), node);
        auto in = std::make_shared<W>(wrench(kLongFrame));
        auto out = std::make_shared<W>();
        return Step([node, filter, in, out](int k) {
            in->wrench.force.x = std::sin(0.01 * k);
            filter->update(*in, *out);
          });
      }},
    {"exponential_double", [] {
        auto node = node_with("exponential_double_probe", {rclcpp::Parameter("alpha", 0.7)});
        auto filter = configured<double>(std::make_shared<control_filters::ExponentialFilter<double>>(), node);
        auto out = std::make_shared<double>();
        return Step([node, filter, out](int k) {filter->update(std::sin(0.01 * k), *out);});
      }},
    {"rate_limiter_double", [] {
        const double nan = std::nan("");
        auto node = node_with("rate_limiter_double_probe", {
          rclcpp::Parameter("sampling_interval", kPeriodSeconds), rclcpp::Parameter("max_value", nan),
          rclcpp::Parameter("min_value", nan), rclcpp::Parameter("max_first_derivative_pos", 1.0),
          rclcpp::Parameter("min_first_derivative_pos", nan), rclcpp::Parameter("max_first_derivative_neg", nan),
          rclcpp::Parameter("min_first_derivative_neg", -1.0), rclcpp::Parameter("max_second_derivative", nan),
          rclcpp::Parameter("min_second_derivative", nan)});
        auto filter = configured<double>(std::make_shared<control_filters::RateLimiter<double>>(), node);
        auto out = std::make_shared<double>();
        return Step([node, filter, out](int k) {filter->update(std::sin(0.05 * k), *out);});
      }},
    {"gravity_compensation", [] {
        // Sensor frame equals world frame, as in the package's computation test, so no transform is missing.
        auto node = node_with("gravity_compensation_probe", {
          rclcpp::Parameter("world_frame", "world"), rclcpp::Parameter("sensor_frame", "world"),
          rclcpp::Parameter("tool.gravity_field", std::vector<double>{0.0, 0.0, -9.81}),
          rclcpp::Parameter("tool.mass", 5.0), rclcpp::Parameter("tool.CoG", std::vector<double>{0.0, 0.0, 0.0})});
        using W = geometry_msgs::msg::WrenchStamped;
        auto filter = configured<W>(std::make_shared<control_filters::GravityCompensation<W>>(), node);
        auto in = std::make_shared<W>(wrench("world"));
        auto out = std::make_shared<W>();
        return Step([node, filter, in, out](int k) {
            in->wrench.force.x = std::sin(0.01 * k);
            filter->update(*in, *out);
          });
      }},
  };
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 3) {
    std::cerr << "usage: lib_probe <probe name> <cycles>\n";
    return 2;
  }
  const std::string name = argv[1];
  const int cycles = std::atoi(argv[2]);
  rclcpp::init(1, argv);
  auto all = probes();
  all.merge(kdl_probes());
  const auto found = all.find(name);
  if (found == all.end()) {
    std::cerr << "lib_probe: unknown probe " << name << "\n";
    return 2;
  }
  const Step step = found->second();
  const auto update = [&](const rclcpp::Time & t, const rclcpp::Duration &) {
      step(static_cast<int>(t.nanoseconds() / 1000000));
      return controller_interface::return_type::OK;
    };
  const auto period = rclcpp::Duration::from_seconds(kPeriodSeconds);
  // After setup: the middleware loads libraries with dlopen, and with librtplus's free first in the search order
  // malloc-guard rejects a dlopen while its hooks are installed.
  rtswe_eval::install_hooks();
  const auto start = rtswe_eval::warm_up(update, rclcpp::Time(0, 0, RCL_ROS_TIME), period);
  const bool kinematics = name.rfind("kdl_", 0) == 0 || name.rfind("kinematics_", 0) == 0;
  const std::string library = kinematics ? "kinematics_interface 1.7.1" : "control_toolbox 4.11.1";
  const auto r = rtswe_eval::run_probe(name, library, cycles, update, kPeriodSeconds, *start);
  rtswe_eval::print(r);
  rclcpp::shutdown();
  return 0;
}
