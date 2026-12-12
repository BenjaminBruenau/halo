// Census probe for Q: each guarded cycle processes one block of 64 samples at 44.1 kHz through a chain of Q's
// processors, as an audio callback does. The input is a plucked low-E string (decaying harmonics with a little noise),
// computed before the guarded cycles. Prints the report of RT-SWE-Bench's census probes: [rtswe] lines and one
// [rtswe-json] line.
//   q_probe <probe name> <cycles>
// Probe names: biquads, svf, ladders, envelope_followers, dynamics, pitch_detector, synth, smoothers (see main).

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <q/fx/biquad.hpp>
#include <q/fx/dynamic.hpp>
#include <q/fx/envelope.hpp>
#include <q/fx/ladder.hpp>
#include <q/fx/lowpass.hpp>
#include <q/fx/moving_average.hpp>
#include <q/fx/svf.hpp>
#include <q/pitch/pitch_detector.hpp>
#include <q/support/literals.hpp>
#include <q/synth/gen/envelope_gen.hpp>
#include <q/synth/sin_osc.hpp>

#include "rtswe_eval/probe_report.hpp"

namespace q = cycfi::q;
using namespace q::literals;

namespace
{

constexpr float kSps = 44100.0f;
constexpr std::size_t kBlock = 64;

// A plucked low E (82.41 Hz): six harmonics decaying over about a second, plus noise at -60 dB.
std::vector<float> plucked_string(std::size_t samples)
{
  std::vector<float> out(samples);
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> noise(-0.001f, 0.001f);
  for (std::size_t i = 0; i < samples; ++i) {
    const double t = static_cast<double>(i) / kSps;
    double s = 0.0;
    for (int h = 1; h <= 6; ++h) {s += std::sin(2.0 * M_PI * 82.41 * h * t) * std::exp(-1.5 * h * t) / h;}
    out[i] = static_cast<float>(0.5 * s) + noise(rng);
  }
  return out;
}

// A probe processes one sample and returns a value that depends on its whole chain, so nothing is optimized away.
using Process = std::function<float(float)>;

std::map<std::string, std::pair<std::string, std::function<Process()>>> probes()
{
  return {
    {"biquads", {"lowpass, highpass, bandpass and peaking biquads in series", [] {
      return [lp = q::lowpass{1_kHz, kSps}, hp = q::highpass{60_Hz, kSps}, bp = q::bandpass_csg{440_Hz, kSps, 2.0},
              pk = q::peaking{6.0, 800_Hz, kSps, 1.0}](float s) mutable {return pk(bp(hp(lp(s))));};
    }}},
    {"svf", {"state variable filter, every mode", [] {
      return [f = q::svf{500_Hz, kSps, 2.0}](float s) mutable {
        const float lp = f(s);
        return lp + f.bandpass() + f.highpass() + f.notch() + f.peak() + f.allpass();
      };
    }}},
    {"ladders", {"Moog and OTA ladder filters", [] {
      return [moog = q::moog_ladder{800_Hz, kSps, 0.5f}, ota = q::ota_ladder{1200_Hz, kSps, 0.3f}](float s) mutable {
        return moog(s) + ota(s);
      };
    }}},
    {"envelope_followers", {"peak and attack-release envelope followers", [] {
      return [peak = q::peak_envelope_follower{30_ms, kSps},
              ar = q::ar_envelope_follower{2_ms, 50_ms, kSps}](float s) mutable {
        return peak(std::abs(s)) + ar(std::abs(s));
      };
    }}},
    {"dynamics", {"envelope, compressor, expander and automatic gain control", [] {
      return [env = q::ar_envelope_follower{2_ms, 80_ms, kSps}, comp = q::compressor{-18_dB, 1.0f / 4},
              exp = q::expander{-50_dB, 4.0f}, gain = q::agc{30_dB}](float s) mutable {
        const auto level = q::lin_to_db(env(std::abs(s)) + 1e-9f);
        const auto g = comp(level) + exp(level) + gain(level, -12_dB);
        return s * q::lin_float(g);
      };
    }}},
    {"pitch_detector", {"pitch detector from low E to high E", [] {
      return [pd = q::pitch_detector{70_Hz, 400_Hz, kSps, -45_dB}](float s) mutable {
        return pd(s) ? pd.get_frequency() : pd.predict_frequency();
      };
    }}},
    {"synth", {"ADSR envelope and sine oscillator", [] {
      auto env = q::adsr_envelope_gen{q::adsr_envelope_gen::config{}, kSps};
      env.attack();
      return [env, ph = q::phase_iterator{440_Hz, kSps}](float s) mutable {return q::sin(ph++) * env() + 0.1f * s;};
    }}},
    {"smoothers", {"one-pole lowpass, dynamic smoother and exponential moving averages", [] {
      return [lp = q::one_pole_lowpass{200_Hz, kSps}, ds = q::dynamic_smoother{100_Hz, kSps},
              ema = q::exp_moving_average<16>{}, rt = q::rt_exp_moving_average{10_ms, kSps}](float s) mutable {
        return lp(s) + ds(s) + ema(s) + rt(s);
      };
    }}},
  };
}

}  // namespace

int main(int argc, char ** argv)
{
  const auto all = probes();
  if (argc != 3 || all.count(argv[1]) == 0) {
    std::cerr << "usage: q_probe <probe name> <cycles>, probe names:";
    for (const auto & [name, probe] : all) {std::cerr << " " << name;}
    std::cerr << "\n";
    return 2;
  }
  const std::string name = argv[1];
  const int cycles = std::atoi(argv[2]);
  const auto & [description, make] = all.at(name);
  constexpr int kWarmUp = 3;
  const auto input = plucked_string(kBlock * static_cast<std::size_t>(cycles + kWarmUp));
  std::vector<float> output(input.size());
  Process process = make();
  const auto block = [&](int k) {
    const std::size_t start = kBlock * static_cast<std::size_t>(k + kWarmUp);
    for (std::size_t i = start; i < start + kBlock; ++i) {output[i] = process(input[i]);}
    return std::isfinite(output[start + kBlock - 1]);
  };

  rtswe_eval::install_hooks();
  for (int k = -kWarmUp; k < 0; ++k) {block(k);}  // unguarded warm-up, as the ROS probes do
  const auto r = rtswe_eval::run_cycles(name, description + ", 64-sample blocks", cycles, block);
  rtswe_eval::print(r);
  return 0;
}
