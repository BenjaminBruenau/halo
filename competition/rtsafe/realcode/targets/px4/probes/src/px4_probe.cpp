// Example of a loop over one of PX4's libraries: each guarded cycle hands the samples of three gyroscopes to the voter of
// the sensors module and takes the best one, as the flight controller does. Creating the validators is setup. Prints the
// report of RT-SWE-Bench's census probes: [rtswe] lines and one [rtswe-json] line.
//   px4_probe <name> <cycles>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "modules/sensors/data_validator/DataValidatorGroup.hpp"
#include "rtswe_eval/probe_report.hpp"

namespace
{

constexpr unsigned kSensors = 3;
constexpr int kWarmUp = 3;

}  // namespace

int main(int argc, char ** argv)
{
  if (argc != 3) {
    std::cerr << "usage: px4_probe <name> <cycles>\n";
    return 2;
  }
  const int cycles = std::atoi(argv[2]);
  DataValidatorGroup group(kSensors);

  const auto cycle = [&](int k) {
    const uint64_t now = 1000000 + static_cast<uint64_t>(k + kWarmUp) * 4000;
    for (unsigned i = 0; i < kSensors; ++i) {
      const float t = 0.004f * static_cast<float>(k);
      const float sample[3] = {std::sin(t) + 0.001f * static_cast<float>(i), std::cos(t), 0.1f * std::sin(7.f * t)};
      group.put(i, now, sample, 0, static_cast<uint8_t>(100 - i));
    }
    int index = -1;
    const float * best = group.get_best(now, &index);
    return best != nullptr && index >= 0 && std::isfinite(best[0]);
  };

  rtswe_eval::install_hooks();
  for (int k = -kWarmUp; k < 0; ++k) {cycle(k);}  // unguarded warm-up, as the ROS probes do
  const auto r = rtswe_eval::run_cycles(argv[1], "three gyroscopes, one vote per cycle", cycles, cycle);
  rtswe_eval::print(r);
  return 0;
}
