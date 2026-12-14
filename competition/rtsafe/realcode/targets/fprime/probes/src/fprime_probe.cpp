// Example of a loop over one of F Prime's libraries: each guarded cycle puts three telemetry records into a queue with
// fixed storage and takes them out again, as a flight component does once per rate group tick. Giving the queue its
// storage is setup. Prints the report of RT-SWE-Bench's census probes: [rtswe] lines and one [rtswe-json] line.
//   fprime_probe <name> <cycles>

#include <array>
#include <cstdlib>
#include <iostream>
#include <string>

#include "Utils/Types/Queue.hpp"
#include "rtswe_eval/probe_report.hpp"

namespace
{

constexpr int kRecords = 3;
constexpr FwSizeType kSize = 16;
constexpr int kWarmUp = 3;

}  // namespace

int main(int argc, char ** argv)
{
  if (argc != 3) {
    std::cerr << "usage: fprime_probe <name> <cycles>\n";
    return 2;
  }
  const int cycles = std::atoi(argv[2]);
  std::array<U8, 256> storage{};
  Types::Queue queue;
  queue.setup(storage.data(), storage.size(), 8, kSize);

  const auto cycle = [&](int k) {
    bool right = true;
    for (int i = 0; i < kRecords; ++i) {
      std::array<U8, kSize> record;
      record.fill(static_cast<U8>(k + kWarmUp + 7 * i));
      right = queue.enqueue(record.data(), kSize) == Fw::FW_SERIALIZE_OK && right;
    }
    for (int i = 0; i < kRecords; ++i) {
      std::array<U8, kSize> record{};
      right = queue.dequeue(record.data(), kSize) == Fw::FW_SERIALIZE_OK &&
        record[kSize - 1] == static_cast<U8>(k + kWarmUp + 7 * i) && right;
    }
    return right;
  };

  rtswe_eval::install_hooks();
  for (int k = -kWarmUp; k < 0; ++k) {cycle(k);}  // unguarded warm-up, as the ROS probes do
  const auto r = rtswe_eval::run_cycles(argv[1], "three records of 16 bytes per cycle", cycles, cycle);
  rtswe_eval::print(r);
  return 0;
}
