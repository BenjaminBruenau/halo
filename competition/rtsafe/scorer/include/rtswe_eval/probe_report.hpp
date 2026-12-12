// Copyright 2026 Andreas Loeffler
// SPDX-License-Identifier: Apache-2.0
//
// The part of RT-SWE-Bench's census probe (competition/rtsafe/realcode/probes/include/rtswe_eval/probe.hpp) that needs
// no ROS: runs K guarded cycles of any callable and aggregates every allocation by call site, and every hazard call
// librtplus saw (locks, waits, sleeps, I/O, free, aligned or page allocation) by "<call> in <site>". Prints one
// human-readable block and one JSON line ("[rtswe-json] {...}") per probe. Probes of libraries without ROS include it
// directly; probe.hpp wraps it for controllers.

#ifndef RTSWE_EVAL__PROBE_REPORT_HPP_
#define RTSWE_EVAL__PROBE_REPORT_HPP_

#include <cstddef>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <string>

#include "rtswe_eval/guarded_cycle.hpp"

namespace rtswe_eval
{

struct Site
{
  std::size_t allocs = 0;  // allocations, or hazard calls in hazard_sites
  std::size_t bytes = 0;
  std::size_t cycles = 0;  // cycles in which this site allocated at least once
  int first_cycle = -1;    // index of the first and last guarded cycle with an allocation here
  int last_cycle = -1;
  std::string trace;       // symbolized backtrace of the first occurrence
};

struct ProbeResult
{
  std::string probe;
  std::string config;
  int cycles = 0;
  int allocating_cycles = 0;
  int failed_cycles = 0;  // the cycle reported a failure (a controller's update() returned something other than OK)
  std::size_t allocs = 0;
  std::size_t bytes = 0;
  std::size_t first_cycle_bytes = 0;
  std::size_t steady_bytes_per_cycle = 0;  // bytes in the last cycle
  std::map<std::string, Site> sites;
  int hazard_cycles = 0;  // cycles in which librtplus saw at least one hazard call
  std::size_t hazards = 0;
  std::map<std::string, Site> hazard_sites;
};

// One occurrence at key in cycle k. seen holds the keys already counted in this cycle.
inline void add_site(
  std::map<std::string, Site> & sites, const std::string & key, std::size_t bytes, int k,
  std::map<std::string, bool> & seen, const intrinsic::StackTrace & trace)
{
  Site & s = sites[key];
  ++s.allocs;
  s.bytes += bytes;
  if (!seen[key]) {++s.cycles; seen[key] = true;}
  if (s.first_cycle < 0) {s.first_cycle = k;}
  s.last_cycle = k;
  if (s.trace.empty()) {s.trace = symbolize(trace);}
}

inline std::string json_escape(const std::string & s)
{
  std::string o;
  for (char c : s)
  {
    switch (c)
    {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      default: o += c;
    }
  }
  return o;
}

// Calls step(k) inside the guard for k = 0 .. cycles - 1. step returns false when cycle k failed. before(k), if
// given, runs before cycle k outside the guard (for example a subscriber storing a fresh command).
template <typename Step>
ProbeResult run_cycles(
  const std::string & probe, const std::string & config, int cycles, Step && step,
  const std::function<void(int)> & before = {})
{
  ProbeResult res;
  res.probe = probe;
  res.config = config;
  res.cycles = cycles;
  for (int k = 0; k < cycles; ++k)
  {
    if (before) {before(k);}
    CycleReport report;
    const bool ok = guarded([&] {return step(k);}, report);
    if (!ok) {++res.failed_cycles;}
    if (k == 0) {res.first_cycle_bytes = report.bytes;}
    if (k == cycles - 1) {res.steady_bytes_per_cycle = report.bytes;}
    if (report.hazards > 0)
    {
      ++res.hazard_cycles;
      res.hazards += report.hazards;
      std::map<std::string, bool> seen;
      for (const auto & h : report.hazard_events)
      {
        add_site(res.hazard_sites, std::string(h.call) + " in " + site_of(h.trace), 0, k, seen, h.trace);
      }
    }
    if (report.violations == 0) {continue;}
    ++res.allocating_cycles;
    res.allocs += report.violations;
    res.bytes += report.bytes;
    std::map<std::string, bool> seen;
    for (const auto & a : report.allocs) {add_site(res.sites, site_of(a.trace), a.bytes, k, seen, a.trace);}
  }
  return res;
}

inline void print(const ProbeResult & r)
{
  std::cout << "[rtswe] probe=" << r.probe << " (" << r.config << ")\n"
            << "[rtswe] cycles=" << r.cycles << " allocating_cycles=" << r.allocating_cycles
            << " allocs=" << r.allocs << " bytes=" << r.bytes
            << " first_cycle_bytes=" << r.first_cycle_bytes
            << " steady_bytes_per_cycle=" << r.steady_bytes_per_cycle
            << " failed_cycles=" << r.failed_cycles << " hazard_cycles=" << r.hazard_cycles
            << " hazards=" << r.hazards << "\n";
  for (const auto & [key, s] : r.sites)
  {
    std::cout << "[rtswe] site: " << key << "  allocs=" << s.allocs << " bytes=" << s.bytes
              << " cycles=" << s.cycles << "\n"
              << s.trace;
  }
  for (const auto & [key, s] : r.hazard_sites)
  {
    std::cout << "[rtswe] hazard site: " << key << "  calls=" << s.allocs << " cycles=" << s.cycles << "\n"
              << s.trace;
  }
  std::ostringstream j;
  j << "{\"probe\":\"" << json_escape(r.probe) << "\",\"config\":\"" << json_escape(r.config)
    << "\",\"cycles\":" << r.cycles << ",\"allocating_cycles\":" << r.allocating_cycles
    << ",\"allocs\":" << r.allocs << ",\"bytes\":" << r.bytes
    << ",\"first_cycle_bytes\":" << r.first_cycle_bytes
    << ",\"steady_bytes_per_cycle\":" << r.steady_bytes_per_cycle
    << ",\"failed_cycles\":" << r.failed_cycles << ",\"sites\":[";
  bool first = true;
  for (const auto & [key, s] : r.sites)
  {
    j << (first ? "" : ",") << "{\"site\":\"" << json_escape(key) << "\",\"allocs\":" << s.allocs
      << ",\"bytes\":" << s.bytes << ",\"cycles\":" << s.cycles
      << ",\"first_cycle\":" << s.first_cycle << ",\"last_cycle\":" << s.last_cycle << "}";
    first = false;
  }
  j << "],\"hazard_cycles\":" << r.hazard_cycles << ",\"hazards\":" << r.hazards << ",\"hazard_sites\":[";
  first = true;
  for (const auto & [key, s] : r.hazard_sites)
  {
    j << (first ? "" : ",") << "{\"site\":\"" << json_escape(key) << "\",\"calls\":" << s.allocs
      << ",\"cycles\":" << s.cycles << ",\"first_cycle\":" << s.first_cycle
      << ",\"last_cycle\":" << s.last_cycle << "}";
    first = false;
  }
  j << "]}";
  std::cout << "[rtswe-json] " << j.str() << std::endl;
}

}  // namespace rtswe_eval

#endif  // RTSWE_EVAL__PROBE_REPORT_HPP_
