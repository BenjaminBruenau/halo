// Census probe for NeuralAmpModelerCore: each guarded cycle runs one block of 64 samples at 48 kHz through a model from
// the library's own example_models folder, as the audio callback of a plugin does. Loading the model and Reset() are
// setup. Prints the report of RT-SWE-Bench's census probes: [rtswe] lines and one [rtswe-json] line.
//   nam_probe <file name in example_models> <cycles>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "NAM/get_dsp.h"
#include "rtswe_eval/probe_report.hpp"

namespace
{

constexpr int kBlock = 64;
constexpr int kWarmUp = 3;

}  // namespace

int main(int argc, char ** argv)
{
  if (argc != 3) {
    std::cerr << "usage: nam_probe <file name in example_models> <cycles>\n";
    return 2;
  }
  const int cycles = std::atoi(argv[2]);
  const std::unique_ptr<nam::DSP> model = nam::get_dsp(std::filesystem::path(NAM_MODELS) / argv[1]);
  model->Reset(48000.0, kBlock);

  // A slow sine with a faster one on top, a different phase for every channel.
  std::vector<std::vector<NAM_SAMPLE>> in(model->NumInputChannels(), std::vector<NAM_SAMPLE>(kBlock));
  std::vector<std::vector<NAM_SAMPLE>> out(model->NumOutputChannels(), std::vector<NAM_SAMPLE>(kBlock));
  std::vector<NAM_SAMPLE *> in_channels, out_channels;
  for (auto & channel : in) {in_channels.push_back(channel.data());}
  for (auto & channel : out) {out_channels.push_back(channel.data());}
  const auto block = [&](int k) {
    for (std::size_t c = 0; c < in.size(); ++c) {
      for (int i = 0; i < kBlock; ++i) {
        const double t = (k + kWarmUp) * kBlock + i + 17.0 * static_cast<double>(c);
        in[c][i] = static_cast<NAM_SAMPLE>(0.3 * std::sin(0.031 * t) + 0.1 * std::sin(0.47 * t));
      }
    }
    model->process(in_channels.data(), out_channels.data(), kBlock);
    return std::isfinite(out[0][kBlock - 1]);
  };

  rtswe_eval::install_hooks();
  for (int k = -kWarmUp; k < 0; ++k) {block(k);}  // unguarded warm-up, as the ROS probes do
  const auto r = rtswe_eval::run_cycles(
    std::filesystem::path(argv[1]).stem().string(), std::string(argv[1]) + ", blocks of 64 samples", cycles, block);
  rtswe_eval::print(r);
  return 0;
}
