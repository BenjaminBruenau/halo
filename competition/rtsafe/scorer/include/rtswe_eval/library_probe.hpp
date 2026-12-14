// The main program of a census probe for a library without ROS: each loop builds its scene outside the guard and returns
// one cycle, which gives a number that depends on the results. After the last cycle the sum of these numbers must be what
// the library gave when it was mined. A change that is safe and wrong then fails, also where the library's own tests do
// not look. Use it as
//   int main(int argc, char ** argv) {return rtswe_eval::run_library_probe(argc, argv, kLoops);}
//   <probe binary> <loop name> <cycles>

#ifndef RTSWE_EVAL__LIBRARY_PROBE_HPP_
#define RTSWE_EVAL__LIBRARY_PROBE_HPP_

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>

#include "rtswe_eval/probe_report.hpp"

namespace rtswe_eval
{

constexpr int kExpectedCycles = 200;  // the sums hold for this many cycles
constexpr int kWarmUp = 3;            // unguarded cycles before them

struct LibraryLoop
{
  std::string description;
  std::function<std::function<double(int)>()> start;
  double expected;          // the sum over the guarded cycles
  double tolerance = 1e-6;  // relative to it
};

inline int run_library_probe(int argc, char ** argv, const std::map<std::string, LibraryLoop> & loops)
{
  if (argc != 3 || loops.count(argv[1]) == 0) {
    std::cerr << "usage: " << argv[0] << " <loop name> <cycles>, loop names:";
    for (const auto & [name, loop] : loops) {std::cerr << " " << name;}
    std::cerr << "\n";
    return 2;
  }
  const std::string name = argv[1];
  const int cycles = std::atoi(argv[2]);
  const LibraryLoop & loop = loops.at(name);
  const std::function<double(int)> cycle = loop.start();
  double sum = 0.0;
  const auto step = [&](int k) {
    sum += cycle(k);
    if (k + 1 < cycles || cycles != kExpectedCycles) {return std::isfinite(sum);}
    return std::abs(sum - loop.expected) <= loop.tolerance * std::max(1.0, std::abs(loop.expected));
  };
  install_hooks();
  for (int k = 0; k < kWarmUp; ++k) {cycle(k - kWarmUp);}
  const ProbeResult r = run_cycles(name, loop.description, cycles, step);
  print(r);
  std::cout << "[rtswe] sum of the results: " << std::setprecision(12) << sum << ", expected " << loop.expected << "\n";
  return 0;
}

}  // namespace rtswe_eval

#endif  // RTSWE_EVAL__LIBRARY_PROBE_HPP_
