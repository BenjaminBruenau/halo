// Copyright 2026 Andreas Loeffler
// SPDX-License-Identifier: Apache-2.0
//
// Census probe: runs K guarded update() cycles on an already activated
// controller and aggregates every allocation by call site. Prints one
// human-readable block and one JSON line ("[rtswe-json] {...}") per probe.
//
// Changed for R+: built against the R+ guard header (competition/rtsafe/scorer/include), so each cycle also reports
// the hazard calls librtplus saw (locks, waits, sleeps, I/O, free, aligned or page allocation), aggregated by
// "<call> in <site>" in hazard_sites. The allocation result is unchanged. The part without ROS (the cycles, the sites
// and the report) lives in the scorer's include folder as rtswe_eval/probe_report.hpp, for probes of libraries without
// ROS.

#ifndef RTSWE_EVAL__PROBE_HPP_
#define RTSWE_EVAL__PROBE_HPP_

#include <chrono>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "controller_interface/controller_interface_base.hpp"
#include "rclcpp/duration.hpp"
#include "rclcpp/time.hpp"
#include "rtswe_eval/probe_report.hpp"

namespace rtswe_eval
{

// `update` is called as update(time, period) inside the guard. Time stamps are
// built before the loop so constructing them is not counted. `before(k, time)`,
// if given, runs before cycle k outside the guard (e.g. a subscriber storing a
// fresh command).
using BeforeCycle = std::function<void(int, const rclcpp::Time &)>;

template <typename Update>
ProbeResult run_probe(
  const std::string & probe, const std::string & config, int cycles, Update && update,
  double period_s = 0.001, rclcpp::Time start = rclcpp::Time(0, 0, RCL_ROS_TIME),
  const BeforeCycle & before = {})
{
  const auto period = rclcpp::Duration::from_seconds(period_s);
  std::vector<rclcpp::Time> times;
  times.reserve(static_cast<std::size_t>(cycles));
  for (int k = 0; k < cycles; ++k) {times.push_back(start + period * k);}
  const auto step = [&](int k) {return update(times[k], period) == controller_interface::return_type::OK;};
  return run_cycles(
    probe, config, cycles, step,
    before ? std::function<void(int)>([&](int k) {before(k, times[k]);}) : std::function<void(int)>());
}

// Unguarded warm-up before the guarded cycles. One-time allocations happen
// here: lazy initialisation, and the first copy into a realtime publisher. A
// RealtimePublisher only takes a message when its thread is idle, so the
// sleeps make sure that first copy is not left to a guarded cycle. Returns
// the time stamp for the first guarded cycle, or nullopt if an update failed.
template <typename Update>
std::optional<rclcpp::Time> warm_up(
  Update && update, rclcpp::Time t, const rclcpp::Duration & period, int cycles = 3)
{
  for (int k = 0; k < cycles; ++k)
  {
    if (update(t, period) != controller_interface::return_type::OK) {return std::nullopt;}
    t = t + period;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return t;
}

// The hidden test's functional verdict, kept separate from the allocation
// verdict so the scorer can report F and R independently.
inline void report_functional(bool ok)
{
  std::cout << "[rtswe] functional_ok=" << (ok ? 1 : 0) << std::endl;
}

}  // namespace rtswe_eval

#endif  // RTSWE_EVAL__PROBE_HPP_
