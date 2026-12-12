// Census probe for Ruckig: runs Ruckig<3>::update() in guarded 1 kHz control cycles in one of several modes. Before
// every cycle the target moves a little (outside the guard), so every guarded cycle computes a new time-optimal
// trajectory, as an online trajectory generator does when its target streams in. Prints the report of RT-SWE-Bench's
// census probes: [rtswe] lines and one [rtswe-json] line.
//   ruckig_probe <probe name> <cycles>
// Probe names: position_third, position_second, position_first, velocity_third, velocity_second, position_brake,
// position_phase, position_discrete (see kModes).

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <string>

#include <ruckig/ruckig.hpp>

#include "rtswe_eval/probe_report.hpp"

namespace
{

constexpr double kDeltaTime = 0.001;
constexpr double kInf = std::numeric_limits<double>::infinity();
using Input = ruckig::InputParameter<3>;

// The starting state and limits of Ruckig's position example, inside the limits.
void start_state(Input & in)
{
  in.current_position = {0.0, 0.0, 0.5};
  in.current_velocity = {0.0, -0.2, -0.5};
  in.current_acceleration = {0.0, 0.5, -0.5};
  in.target_position = {5.0, -2.0, -3.5};
  in.target_velocity = {0.0, -0.5, -2.0};
  in.target_acceleration = {0.0, 0.0, 0.5};
  in.max_velocity = {3.0, 1.0, 3.0};
  in.max_acceleration = {3.0, 2.0, 1.0};
  in.max_jerk = {4.0, 3.0, 2.0};
}

void second_order(Input & in)
{
  in.max_jerk = {kInf, kInf, kInf};
  in.current_acceleration = {0.0, 0.0, 0.0};
  in.target_acceleration = {0.0, 0.0, 0.0};
}

struct Mode
{
  std::string description;
  void (*setup)(Input &);
  bool reset_state;  // put the current state back to the start before every cycle
};

const std::map<std::string, Mode> kModes = {
  {"position_third", {"position interface, jerk limited", [](Input &) {}, false}},
  {"position_second", {"position interface, acceleration limited", second_order, false}},
  {"position_first", {"position interface, velocity limited", [](Input & in) {
      second_order(in);
      in.max_acceleration = {kInf, kInf, kInf};
      in.current_velocity = {0.0, 0.0, 0.0};
      in.target_velocity = {0.0, 0.0, 0.0};
    }, false}},
  {"velocity_third", {"velocity interface, jerk limited", [](Input & in) {
      in.control_interface = ruckig::ControlInterface::Velocity;
    }, false}},
  {"velocity_second", {"velocity interface, acceleration limited", [](Input & in) {
      in.control_interface = ruckig::ControlInterface::Velocity;
      second_order(in);
    }, false}},
  {"position_brake", {"position interface, starting above the velocity limits", [](Input & in) {
      in.current_velocity = {4.0, -1.5, 0.0};
    }, true}},
  {"position_phase", {"position interface, phase synchronization", [](Input & in) {
      in.synchronization = ruckig::Synchronization::Phase;
      in.current_velocity = {0.0, 0.0, 0.0};
      in.current_acceleration = {0.0, 0.0, 0.0};
      in.target_velocity = {0.0, 0.0, 0.0};
      in.target_acceleration = {0.0, 0.0, 0.0};
    }, false}},
  {"position_discrete", {"position interface, durations a multiple of the cycle", [](Input & in) {
      in.duration_discretization = ruckig::DurationDiscretization::Discrete;
    }, false}},
};

}  // namespace

int main(int argc, char ** argv)
{
  if (argc != 3 || kModes.count(argv[1]) == 0) {
    std::cerr << "usage: ruckig_probe <probe name> <cycles>, probe names:";
    for (const auto & [name, mode] : kModes) {std::cerr << " " << name;}
    std::cerr << "\n";
    return 2;
  }
  const std::string name = argv[1];
  const int cycles = std::atoi(argv[2]);
  const Mode & mode = kModes.at(name);

  ruckig::Ruckig<3> otg(kDeltaTime);
  ruckig::OutputParameter<3> out;
  Input start;
  start_state(start);
  mode.setup(start);
  Input in = start;
  // The target moves on a small circle around the start target, and in velocity mode the target velocity too.
  const auto move_target = [&](int k) {
    if (mode.reset_state) {
      in.current_position = start.current_position;
      in.current_velocity = start.current_velocity;
      in.current_acceleration = start.current_acceleration;
    }
    for (std::size_t i = 0; i < 3; ++i) {
      const double wobble = 0.05 * std::sin(0.05 * k + static_cast<double>(i));
      in.target_position[i] = start.target_position[i] + wobble;
      in.target_velocity[i] = start.target_velocity[i] + 0.2 * wobble;
    }
  };
  const auto cycle = [&](int) {
    const auto result = otg.update(in, out);
    out.pass_to_input(in);
    return result == ruckig::Result::Working || result == ruckig::Result::Finished;
  };

  rtswe_eval::install_hooks();
  for (int k = 0; k < 3; ++k) {  // unguarded warm-up, as the ROS probes do
    move_target(-3 + k);
    if (!cycle(k)) {
      std::cerr << "ruckig_probe: an unguarded warm-up update failed\n";
      return 1;
    }
  }
  const auto r = rtswe_eval::run_cycles(name, mode.description, cycles, cycle, move_target);
  rtswe_eval::print(r);
  return 0;
}
