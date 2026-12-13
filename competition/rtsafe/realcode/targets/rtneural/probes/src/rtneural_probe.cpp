// Census probe for RTNeural: each guarded cycle runs one block of 64 samples through a network from the library's own
// models folder, once as a model built at run time (Model<float>, a list of layers) and once as a model fixed at compile
// time (ModelT), as an audio callback does. Loading the weights is setup. Prints the report of RT-SWE-Bench's census
// probes: [rtswe] lines and one [rtswe-json] line.
//   rtneural_probe <probe name> <cycles>
// Probe names: dense, conv1d, conv2d, gru, gru_1d, lstm, lstm_1d, full_model, conv_stateless (see main).

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <RTNeural/RTNeural.h>

#include "rtswe_eval/probe_report.hpp"

namespace
{

using namespace RTNeural;
using F = float;

constexpr std::size_t kBlock = 64;
constexpr int kWarmUp = 3;

// A probe processes frame n and returns a value that depends on the whole network, so nothing is optimized away.
using Process = std::function<F(std::size_t)>;

// Frames of a slow sine with a faster one on top, a different phase for every feature.
std::vector<F> input_frames(std::size_t frames, int features)
{
  std::vector<F> out(frames * static_cast<std::size_t>(features));
  for (std::size_t i = 0; i < out.size(); ++i) {
    const double t = static_cast<double>(i);
    out[i] = static_cast<F>(0.6 * std::sin(0.031 * t) + 0.2 * std::sin(0.47 * t));
  }
  return out;
}

std::ifstream model_file(const std::string & name)
{
  return std::ifstream(RTNEURAL_MODELS + name + ".json", std::ifstream::binary);
}

// Both forms of one network. The input keeps the alignment the layers ask for.
template <typename StaticModel>
Process network(const std::string & name, int features, std::size_t frames)
{
  auto dynamic_json = model_file(name);
  auto static_json = model_file(name);
  std::shared_ptr<Model<F>> dynamic_model = json_parser::parseJson<F>(dynamic_json);
  auto static_model = std::make_shared<StaticModel>();
  static_model->parseJson(static_json);
  dynamic_model->reset();
  static_model->reset();
  auto input = std::make_shared<std::vector<F>>(input_frames(frames, features));
  return [=](std::size_t n) {
    alignas(RTNEURAL_DEFAULT_ALIGNMENT) F frame[64] = {};
    for (int i = 0; i < features; ++i) {frame[i] = (*input)[n * static_cast<std::size_t>(features) + i];}
    return dynamic_model->forward(frame) + static_model->forward(frame);
  };
}

// The stateless convolution maps a whole window at once, so it has no form that is fixed sample by sample.
Process conv_stateless(std::size_t frames)
{
  using Net = ModelT2D<F, 1, 128, 4, 20,
    Conv1DStatelessT<F, 1, 128, 12, 65, 1, true>, PReLUActivationT<F, 12 * 64>, BatchNorm2DT<F, 12, 64, true>,
    Conv1DStatelessT<F, 12, 64, 8, 33, 1, true>, PReLUActivationT<F, 8 * 32>, BatchNorm2DT<F, 8, 32, true>,
    Conv1DStatelessT<F, 8, 32, 4, 13, 1, true>>;
  auto net = std::make_shared<Net>();
  net->reset();
  auto input = std::make_shared<std::vector<F>>(input_frames(frames, 1));
  return [=](std::size_t n) {
    alignas(RTNEURAL_DEFAULT_ALIGNMENT) F window[128] = {};
    for (std::size_t i = 0; i < 128; ++i) {window[i] = (*input)[(n + i) % input->size()];}
    return net->forward(window);
  };
}

std::map<std::string, std::pair<std::string, std::function<Process(std::size_t)>>> probes()
{
  return {
    {"dense", {"dense layers with tanh, ReLU, ELU and softmax", [](std::size_t frames) {
      return network<ModelT<F, 1, 1, DenseT<F, 1, 8>, TanhActivationT<F, 8>, DenseT<F, 8, 8>, ReLuActivationT<F, 8>,
        DenseT<F, 8, 8>, ELuActivationT<F, 8>, DenseT<F, 8, 8>, SoftmaxActivationT<F, 8>, DenseT<F, 8, 1>,
        DenseT<F, 1, 8, false>, DenseT<F, 8, 8, false>, DenseT<F, 8, 1, false>>>("dense", 1, frames);
    }}},
    {"conv1d", {"dilated and grouped 1D convolutions, batch norm and PReLU", [](std::size_t frames) {
      return network<ModelT<F, 1, 1, DenseT<F, 1, 8>, TanhActivationT<F, 8>, Conv1DT<F, 8, 4, 3, 1, true>,
        TanhActivationT<F, 4>, BatchNorm1DT<F, 4>, PReLUActivationT<F, 4>, Conv1DT<F, 4, 4, 1, 1>,
        TanhActivationT<F, 4>, Conv1DT<F, 4, 6, 3, 2, 2>, TanhActivationT<F, 6>, BatchNorm1DT<F, 6, false>,
        PReLUActivationT<F, 6>, DenseT<F, 6, 1>, SigmoidActivationT<F, 1>>>("conv", 1, frames);
    }}},
    {"conv2d", {"2D convolutions over frames of 23 features", [](std::size_t frames) {
      return network<ModelT2D<F, 1, 23, 1, 8, Conv2DT<F, 1, 2, 23, 5, 5, 2, 1, true>, BatchNorm2DT<F, 2, 19, false>,
        ReLuActivationT<F, 2 * 19>, Conv2DT<F, 2, 3, 19, 4, 3, 1, 2, false>, BatchNorm2DT<F, 3, 10, true>,
        Conv2DT<F, 3, 1, 10, 2, 3, 3, 1, true>>>("conv2d", 23, frames);
    }}},
    {"gru", {"GRU between dense layers", [](std::size_t frames) {
      return network<ModelT<F, 1, 1, DenseT<F, 1, 8>, TanhActivationT<F, 8>, GRULayerT<F, 8, 8>, DenseT<F, 8, 8>,
        SigmoidActivationT<F, 8>, DenseT<F, 8, 1>>>("gru", 1, frames);
    }}},
    {"gru_1d", {"GRU with one input", [](std::size_t frames) {
      return network<ModelT<F, 1, 1, GRULayerT<F, 1, 8>, DenseT<F, 8, 8>, SigmoidActivationT<F, 8>,
        DenseT<F, 8, 1>>>("gru_1d", 1, frames);
    }}},
    {"lstm", {"LSTM between dense layers", [](std::size_t frames) {
      return network<ModelT<F, 1, 1, DenseT<F, 1, 8>, TanhActivationT<F, 8>, LSTMLayerT<F, 8, 8>, DenseT<F, 8, 1>>>(
        "lstm", 1, frames);
    }}},
    {"lstm_1d", {"LSTM with one input", [](std::size_t frames) {
      return network<ModelT<F, 1, 1, LSTMLayerT<F, 1, 8>, DenseT<F, 8, 1>>>("lstm_1d", 1, frames);
    }}},
    {"full_model", {"dense, dilated convolution and GRU in one network", [](std::size_t frames) {
      return network<ModelT<F, 1, 1, DenseT<F, 1, 8>, TanhActivationT<F, 8>, Conv1DT<F, 8, 4, 3, 2>,
        TanhActivationT<F, 4>, GRULayerT<F, 4, 8>, DenseT<F, 8, 1>>>("full_model", 1, frames);
    }}},
    {"conv_stateless", {"stateless 1D convolutions over a window of 128 samples", conv_stateless}},
  };
}

}  // namespace

int main(int argc, char ** argv)
{
  const auto all = probes();
  if (argc != 3 || all.count(argv[1]) == 0) {
    std::cerr << "usage: rtneural_probe <probe name> <cycles>, probe names:";
    for (const auto & [name, probe] : all) {std::cerr << " " << name;}
    std::cerr << "\n";
    return 2;
  }
  const std::string name = argv[1];
  const int cycles = std::atoi(argv[2]);
  const auto & [description, make] = all.at(name);
  const std::size_t frames = kBlock * static_cast<std::size_t>(cycles + kWarmUp);
  Process process = make(frames);
  std::vector<F> output(frames);
  const auto block = [&](int k) {
    const std::size_t start = kBlock * static_cast<std::size_t>(k + kWarmUp);
    for (std::size_t n = start; n < start + kBlock; ++n) {output[n] = process(n);}
    return std::isfinite(output[start + kBlock - 1]);
  };

  rtswe_eval::install_hooks();
  for (int k = -kWarmUp; k < 0; ++k) {block(k);}  // unguarded warm-up, as the ROS probes do
  const auto r = rtswe_eval::run_cycles(name, description + ", blocks of 64 frames", cycles, block);
  rtswe_eval::print(r);
  return 0;
}
