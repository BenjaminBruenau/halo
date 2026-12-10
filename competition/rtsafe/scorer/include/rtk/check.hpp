// Copyright 2026 Andreas Loeffler
// SPDX-License-Identifier: Apache-2.0
//
// Tier 1 test helper: runs a kernel's real-time call under malloc-guard, cycle by
// cycle, with the same recorder as the repository tier (rtswe_eval), and prints
// the result lines the scoring script reads:
//   [rtswe] functional_ok=<0|1>
//   [rtswe-json] {"cycles":..,"allocating_cycles":..,"allocs":..,"bytes":..,"sites":[..]}
// Changed for R+: a third line with the hazard calls librtplus saw (locks,
// sleeps, I/O, free, aligned and page allocation), keyed by call and site:
//   [rtplus-json] {"hazard_cycles":..,"hazards":..,"sites":[{"site":"<call> in <site>","calls":..}]}
// Changed for generated tasks: rtk::trace(), the trace oracle (see trace() below).

#ifndef RTK__CHECK_HPP_
#define RTK__CHECK_HPP_

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "rtswe_eval/guarded_cycle.hpp"

namespace rtk
{

struct Run
{
  int cycles = 0;
  int allocating_cycles = 0;
  std::size_t allocs = 0;
  std::size_t bytes = 0;
  std::map<std::string, std::size_t> sites;  // site -> allocations
  int hazard_cycles = 0;
  std::size_t hazards = 0;
  std::map<std::string, std::size_t> hazard_sites;  // "<call> in <site>" -> calls
  bool functional = true;
  std::string first_mismatch;
  std::size_t traced = 0;  // trace() calls so far
  std::vector<std::pair<std::string, double>> recorded;  // the traced values of a RTK_TRACE_RECORD build
  Run() { active() = this; }
  ~Run() { if (active() == this) {active() = nullptr;} }
  Run(const Run &) = delete;
  Run & operator=(const Run &) = delete;
  // The most recently created run, for labelled checks that do not pass one.
  static Run *& active() { static Run * r = nullptr; return r; }
};

inline void setup() { rtswe_eval::install_hooks(); }

// Out of line, so that guarded() below inlines as in the original header (see rtswe_eval::detail::collect_hazards).
[[gnu::noinline]] inline void record_hazards(Run & run, const rtswe_eval::CycleReport & r)
{
  ++run.hazard_cycles;
  run.hazards += r.hazards;
  for (const auto & h : r.hazard_events)
  {
    ++run.hazard_sites[std::string(h.call) + " in " + rtswe_eval::site_of(h.trace)];
  }
}

// Runs f() under the guard and records what it allocated. Returns f()'s value.
template <typename F>
auto guarded(Run & run, F && f)
{
  rtswe_eval::CycleReport r;
  auto record = [&] {
    ++run.cycles;
    if (r.violations > 0)
    {
      ++run.allocating_cycles;
      run.allocs += r.violations;
      run.bytes += r.bytes;
      for (const auto & a : r.allocs) {++run.sites[rtswe_eval::site_of(a.trace)];}
    }
    if (r.hazards > 0) {record_hazards(run, r);}
  };
  if constexpr (std::is_void_v<std::invoke_result_t<F &>>)
  {  // a call without a return value is accepted here too
    rtswe_eval::guarded([&] { f(); return 0; }, r);
    record();
  }
  else
  {
    auto value = rtswe_eval::guarded(std::forward<F>(f), r);
    record();
    return value;
  }
}

// For calls without a return value.
template <typename F>
void guarded_void(Run & run, F && f)
{
  guarded(run, [&] { f(); return 0; });
}

inline void expect(Run & run, bool ok, const std::string & what = "check")
{
  if (!ok && run.functional)
  {
    run.functional = false;
    run.first_mismatch = what;
  }
}

inline bool near(double a, double b, double tol = 1e-9)
{
  return std::abs(a - b) <= tol * (1.0 + std::abs(b));
}

// near() that also records the comparison as a functional check, for tests that pass the run.
inline bool near(Run & run, double a, double b, double tol = 1e-9, const std::string & what = "")
{
  const bool ok = near(a, b, tol);
  if (!ok) {expect(run, false, what.empty() ? "near(" + std::to_string(a) + ", " + std::to_string(b) + ")" : what);}
  return ok;
}

// A labelled near() without a run records into the active run.
inline bool near(double a, double b, double tol, const std::string & what)
{
  const bool ok = near(a, b, tol);
  if (!ok && Run::active() != nullptr) {expect(*Run::active(), false, what);}
  return ok;
}

// The trace oracle of generated tasks (competition/rtsafe/scorer/trace.py). A test passes each computed result to
// trace() instead of computing its expected value. A build with RTK_TRACE_RECORD prints every traced value, the task
// generator stores the reference's values beside test.cpp as expected_trace.hpp, and every normal build compares its
// traced values, in order, with the stored ones.
struct TraceValue
{
  const char * label;  // nullptr marks the end
  double value;
};

}  // namespace rtk

#if !defined(RTK_TRACE_RECORD) && __has_include("expected_trace.hpp")
#include "expected_trace.hpp"  // rtk::expected_trace::count and rtk::expected_trace::values
#define RTK_HAS_EXPECTED_TRACE 1
#endif

namespace rtk
{

// Control characters become spaces, so that a label fits on one line of the recorded output.
inline std::string trace_label(const std::string & label)
{
  std::string o = label;
  for (char & c : o) {if (static_cast<unsigned char>(c) < 0x20) {c = ' ';}}
  return o;
}

inline std::string trace_number(double v)
{
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.9g", v);
  return buf;
}

// Records value, or checks it against the reference's value at the same position. Call it outside the guarded
// calls, because it builds strings.
inline void trace(Run & run, const std::string & label, double value)
{
  const std::string name = trace_label(label);
#if defined(RTK_TRACE_RECORD)
  run.recorded.emplace_back(name, value);
#elif defined(RTK_HAS_EXPECTED_TRACE)
  const std::size_t i = run.traced++;
  if (i >= expected_trace::count)
  {
    expect(run, false, name + ": traced after the last of the reference's " + std::to_string(expected_trace::count)
                         + " values");
    return;
  }
  const TraceValue & want = expected_trace::values[i];
  const bool same = (std::isnan(value) && std::isnan(want.value)) || value == want.value || near(value, want.value, 1e-6);
  if (name != want.label)
  {
    expect(run, false, "traced value " + std::to_string(i) + ": expected '" + want.label + "', got '" + name + "'");
  }
  else if (!same)
  {
    expect(run, false, name + ": expected " + trace_number(want.value) + ", got " + trace_number(value));
  }
#else
  (void)value;
  expect(run, false, name + ": no expected_trace.hpp beside test.cpp (the task generator records it)");
#endif
}

inline std::string json_escape(const std::string & s)
{
  std::string o;
  for (char c : s)
  {
    if (c == '"' || c == '\\') {o += '\\'; o += c;}
    else if (static_cast<unsigned char>(c) < 0x20) {o += ' ';}
    else {o += c;}
  }
  return o;
}

inline int report(const Run & run)
{
  bool functional = run.functional;
  std::string mismatch = run.first_mismatch;
#if defined(RTK_HAS_EXPECTED_TRACE)
  if (functional && run.traced < expected_trace::count)
  {
    functional = false;
    mismatch = "the test traced " + std::to_string(run.traced) + " values, the reference "
               + std::to_string(expected_trace::count);
  }
#endif
#if defined(RTK_TRACE_RECORD)
  for (const auto & [label, value] : run.recorded)
  {
    char hex[64];
    std::snprintf(hex, sizeof hex, "%a", value);
    std::cout << "[rtk-trace] " << hex << ' ' << label << '\n';
  }
#endif
  std::cout << "[rtswe] functional_ok=" << (functional ? 1 : 0);
  if (!functional) {std::cout << " first_mismatch=" << mismatch;}
  std::cout << "\n[rtswe-json] {\"cycles\":" << run.cycles << ",\"allocating_cycles\":" << run.allocating_cycles
            << ",\"allocs\":" << run.allocs << ",\"bytes\":" << run.bytes << ",\"sites\":[";
  bool first = true;
  for (const auto & [site, n] : run.sites)
  {
    std::cout << (first ? "" : ",") << "{\"site\":\"" << json_escape(site) << "\",\"allocs\":" << n << "}";
    first = false;
  }
  std::cout << "]}\n[rtplus-json] {\"hazard_cycles\":" << run.hazard_cycles << ",\"hazards\":" << run.hazards
            << ",\"sites\":[";
  first = true;
  for (const auto & [site, n] : run.hazard_sites)
  {
    std::cout << (first ? "" : ",") << "{\"site\":\"" << json_escape(site) << "\",\"calls\":" << n << "}";
    first = false;
  }
  std::cout << "]}" << std::endl;
  return 0;
}

}  // namespace rtk

#endif  // RTK__CHECK_HPP_
