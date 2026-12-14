// Census probe for iir1: an audio block of 64 samples per cycle goes through one of the library's filters, whose cutoff
// follows a slow modulation, so every cycle designs the filter again and then filters sample by sample.
//   iir1_probe <loop name> <cycles>

#include <cmath>
#include <memory>

#include <Iir.h>

#include "rtswe_eval/library_probe.hpp"

namespace
{

constexpr double kRate = 48000.0;
constexpr int kBlock = 64;

double cutoff(int k) {return 2000.0 + 900.0 * std::sin(0.05 * k);}

// setup(filter, k) designs the filter for cycle k. The filter stays where it was made: it points into itself.
template <class Filter, class Setup>
std::function<double(int)> modulated(Setup setup)
{
  return [held = std::make_shared<Filter>(), setup](int k) {
           Filter & filter = *held;
           setup(filter, k);
           double out = 0.0;
           for (int i = 0; i < kBlock; ++i) {
             const double t = (k * kBlock + i) / kRate;
             const double y = filter.filter(std::sin(2.0 * M_PI * 440.0 * t) + 0.5 * std::sin(2.0 * M_PI * 5000.0 * t));
             out += y * y;
           }
           return out + std::abs(filter.response(1000.0 / kRate));
         };
}

const std::map<std::string, rtswe_eval::LibraryLoop> kLoops = {
  {"butterworth_low", {"Butterworth low pass, order 6", [] {
      return modulated<Iir::Butterworth::LowPass<6>>([](auto & f, int k) {f.setup(kRate, cutoff(k));});
    }, 6592.80416969}},
  {"butterworth_band", {"Butterworth band pass, order 4", [] {
      return modulated<Iir::Butterworth::BandPass<4>>([](auto & f, int k) {f.setup(kRate, cutoff(k), 800.0);});
    }, 38.3899949391}},
  {"butterworth_shelf", {"Butterworth high shelf, order 4", [] {
      return modulated<Iir::Butterworth::HighShelf<4>>([](auto & f, int k) {f.setup(kRate, cutoff(k), 6.0);});
    }, 12952.4934437}},
  {"chebyshev1_high", {"Chebyshev type 1 high pass, order 5", [] {
      return modulated<Iir::ChebyshevI::HighPass<5>>([](auto & f, int k) {f.setup(kRate, cutoff(k), 1.0);});
    }, 1430.92536244}},
  {"chebyshev1_stop", {"Chebyshev type 1 band stop, order 4", [] {
      return modulated<Iir::ChebyshevI::BandStop<4>>([](auto & f, int k) {f.setup(kRate, cutoff(k), 600.0, 1.0);});
    }, 6795.56771531}},
  {"chebyshev2_low", {"Chebyshev type 2 low pass, order 6", [] {
      return modulated<Iir::ChebyshevII::LowPass<6>>([](auto & f, int k) {f.setup(kRate, cutoff(k), 40.0);});
    }, 6557.61311381}},
  {"rbj_peak", {"equalizer band", [] {
      return modulated<Iir::RBJ::BandShelf>([](auto & f, int k) {f.setup(kRate, cutoff(k), 6.0, 1.5);});
    }, 9766.13016419}},
};

}  // namespace

int main(int argc, char ** argv) {return rtswe_eval::run_library_probe(argc, argv, kLoops);}
