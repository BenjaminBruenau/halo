// Census probe for Sophus: each guarded cycle runs the Lie group operations of one estimator or controller step on one
// group: the exponential of a body rate, composition with the current pose, the action on a few points, the inverse,
// the adjoint and the logarithm, with rates that change from cycle to cycle. Prints the report of RT-SWE-Bench's census
// probes: [rtswe] lines and one [rtswe-json] line.
//   sophus_probe <probe name> <cycles>
// Probe names: so2, se2, so3, se3, rxso3, sim3, interpolate_se3 (see main).

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <string>

#include <sophus/interpolate.hpp>
#include <sophus/rxso3.hpp>
#include <sophus/se2.hpp>
#include <sophus/se3.hpp>
#include <sophus/sim3.hpp>
#include <sophus/so2.hpp>
#include <sophus/so3.hpp>

#include "rtswe_eval/probe_report.hpp"

namespace
{

constexpr double kDeltaTime = 0.001;

// The sum of a result: SO2's tangent is a plain number, every other result an Eigen vector or matrix.
double total(double x) {return x;}
template <typename Derived>
double total(const Eigen::MatrixBase<Derived> & m) {return m.sum();}

// One step on group G: integrate the tangent rate over one cycle, act on points, and return a scalar of every result,
// so nothing is optimized away. tangent(k) gives the rate in cycle k.
template <typename G, typename Point>
std::function<bool(int)> group_step(std::function<typename G::Tangent(int)> tangent, Point point)
{
  return [pose = G{}, tangent, point](int k) mutable {
    const G delta = G::exp(tangent(k) * kDeltaTime);
    pose = pose * delta;
    const Point moved = pose * point;
    const Point back = pose.inverse() * moved;
    const auto adjoint = pose.Adj();
    const typename G::Tangent rate = pose.log();
    const double sum = total(moved) + total(back) + total(adjoint) + total(rate) + total(G::vee(G::hat(rate)));
    return std::isfinite(sum);
  };
}

double wave(int k, double phase) {return std::sin(0.01 * k + phase);}

}  // namespace

int main(int argc, char ** argv)
{
  using V2 = Eigen::Vector2d;
  using V3 = Eigen::Vector3d;
  const std::map<std::string, std::pair<std::string, std::function<std::function<bool(int)>()>>> probes = {
    {"so2", {"SO2, planar rotation", [] {
      return group_step<Sophus::SO2d>([](int k) {return Sophus::SO2d::Tangent(wave(k, 0) + 0.5);}, V2(1.0, 2.0));
    }}},
    {"se2", {"SE2, planar pose", [] {
      return group_step<Sophus::SE2d>(
        [](int k) {return Sophus::SE2d::Tangent(1.0 + wave(k, 0), 0.2 * wave(k, 1), 0.5 + wave(k, 2));}, V2(1.0, 2.0));
    }}},
    {"so3", {"SO3, rotation", [] {
      return group_step<Sophus::SO3d>(
        [](int k) {return Sophus::SO3d::Tangent(wave(k, 0), 0.5 * wave(k, 1), 0.3 + wave(k, 2));}, V3(1.0, 2.0, 3.0));
    }}},
    {"se3", {"SE3, rigid body pose", [] {
      return group_step<Sophus::SE3d>([](int k) {
        Sophus::SE3d::Tangent t;
        t << 1.0 + wave(k, 0), 0.2 * wave(k, 1), 0.1, wave(k, 2), 0.5 * wave(k, 3), 0.3 + wave(k, 4);
        return t;
      }, V3(1.0, 2.0, 3.0));
    }}},
    {"rxso3", {"RxSO3, rotation and scale", [] {
      return group_step<Sophus::RxSO3d>([](int k) {
        return Sophus::RxSO3d::Tangent(wave(k, 0), 0.5 * wave(k, 1), 0.3 + wave(k, 2), 0.01 * wave(k, 3));
      }, V3(1.0, 2.0, 3.0));
    }}},
    {"sim3", {"Sim3, similarity", [] {
      return group_step<Sophus::Sim3d>([](int k) {
        Sophus::Sim3d::Tangent t;
        t << 1.0 + wave(k, 0), 0.2 * wave(k, 1), 0.1, wave(k, 2), 0.5 * wave(k, 3), 0.3 + wave(k, 4), 0.01 * wave(k, 5);
        return t;
      }, V3(1.0, 2.0, 3.0));
    }}},
    {"interpolate_se3", {"SE3 interpolation between two poses that move", [] {
      return std::function<bool(int)>([](int k) {
        Sophus::SE3d::Tangent a, b;
        a << wave(k, 0), 0.1, 0.2, 0.3 * wave(k, 1), 0.1, 0.2;
        b << 1.0, wave(k, 2), 0.5, 0.2, 0.4 * wave(k, 3), 0.6;
        const Sophus::SE3d mid = Sophus::interpolate(Sophus::SE3d::exp(a), Sophus::SE3d::exp(b), 0.5 + 0.4 * wave(k, 4));
        return std::isfinite(mid.log().sum());
      });
    }}},
  };
  if (argc != 3 || probes.count(argv[1]) == 0) {
    std::cerr << "usage: sophus_probe <probe name> <cycles>, probe names:";
    for (const auto & [name, probe] : probes) {std::cerr << " " << name;}
    std::cerr << "\n";
    return 2;
  }
  const std::string name = argv[1];
  const int cycles = std::atoi(argv[2]);
  const auto & [description, make] = probes.at(name);
  const auto step = make();

  rtswe_eval::install_hooks();
  for (int k = -3; k < 0; ++k) {step(k);}  // unguarded warm-up, as the ROS probes do
  const auto r = rtswe_eval::run_cycles(name, description, cycles, step);
  rtswe_eval::print(r);
  return 0;
}
