// Census probe for kalman: a vehicle with a constant acceleration between two cycles, tracked at 1 kHz with one of the
// library's four filters. Every cycle predicts with the measured acceleration, corrects with a position and, in every
// second cycle, with the distances to three beacons.
//   kalman_probe <loop name> <cycles>

#include <cmath>

#include <kalman/ExtendedKalmanFilter.hpp>
#include <kalman/SquareRootExtendedKalmanFilter.hpp>
#include <kalman/SquareRootUnscentedKalmanFilter.hpp>
#include <kalman/UnscentedKalmanFilter.hpp>

#include "rtswe_eval/library_probe.hpp"

namespace
{

using State = Kalman::Vector<double, 6>;    // position and velocity
using Control = Kalman::Vector<double, 3>;  // acceleration
using Position = Kalman::Vector<double, 3>;
using Distances = Kalman::Vector<double, 3>;
constexpr double kDt = 0.001;

template <template <class> class Base>
struct Vehicle : Kalman::LinearizedSystemModel<State, Control, Base>
{
  State f(const State & x, const Control & u) const override
  {
    State next;
    next.head<3>() = x.head<3>() + kDt * x.tail<3>() + 0.5 * kDt * kDt * u;
    next.tail<3>() = x.tail<3>() + kDt * u;
    return next;
  }

protected:
  void updateJacobians(const State &, const Control &) override
  {
    this->F.setIdentity();
    this->F.template topRightCorner<3, 3>().diagonal().setConstant(kDt);
    this->W.setIdentity();
  }
};

template <template <class> class Base>
struct PositionSensor : Kalman::LinearizedMeasurementModel<State, Position, Base>
{
  PositionSensor()
  {
    this->H.setZero();
    this->H.template leftCols<3>().setIdentity();
    this->V.setIdentity();
  }
  Position h(const State & x) const override {return x.head<3>();}
};

template <template <class> class Base>
struct BeaconSensor : Kalman::LinearizedMeasurementModel<State, Distances, Base>
{
  Eigen::Matrix3d beacons = (Eigen::Matrix3d() << 10, 0, -4, 0, 12, -5, 3, 1, 9).finished();

  BeaconSensor() {this->V.setIdentity();}
  Distances h(const State & x) const override
  {
    Distances d;
    for (int i = 0; i < 3; ++i) {d[i] = (x.head<3>() - beacons.col(i)).norm();}
    return d;
  }

protected:
  void updateJacobians(const State & x) override
  {
    this->H.setZero();
    for (int i = 0; i < 3; ++i) {
      this->H.template block<1, 3>(i, 0) = (x.head<3>() - beacons.col(i)).normalized().transpose();
    }
  }
};

template <class Filter, template <class> class Base>
std::function<double(int)> track(Filter filter)
{
  Vehicle<Base> vehicle;
  PositionSensor<Base> position;
  BeaconSensor<Base> beacons;
  vehicle.setCovariance(1e-4 * Kalman::Covariance<State>::Identity());
  position.setCovariance(1e-2 * Kalman::Covariance<Position>::Identity());
  beacons.setCovariance(4e-2 * Kalman::Covariance<Distances>::Identity());
  State start = State::Zero();
  filter.init(start);
  return [filter, vehicle, position, beacons, truth = start](int k) mutable {
           const Control u = Eigen::Vector3d(std::sin(0.02 * k), 0.5 * std::cos(0.03 * k), 0.1);
           truth = vehicle.f(truth, u);
           filter.predict(vehicle, u);
           const Position seen = truth.head<3>() + 0.02 * Eigen::Vector3d(
             std::sin(1.7 * k), std::cos(2.3 * k), std::sin(3.1 * k));
           double out = filter.update(position, seen).sum();
           if (k % 2 == 0) {
             const Distances d = beacons.h(truth);
             out += filter.update(beacons, d).template tail<3>().sum();
           }
           return out + filter.getCovariance().trace();
         };
}

const std::map<std::string, rtswe_eval::LibraryLoop> kLoops = {
  {"extended", {"extended Kalman filter", [] {
      return track<Kalman::ExtendedKalmanFilter<State>, Kalman::StandardBase>({});
    }, 381.481182146}},
  {"unscented", {"unscented Kalman filter", [] {
      return track<Kalman::UnscentedKalmanFilter<State>, Kalman::StandardBase>({1.0});
    }, 379.653953418}},
  {"root_extended", {"square root extended Kalman filter", [] {
      return track<Kalman::SquareRootExtendedKalmanFilter<State>, Kalman::SquareRootBase>({});
    }, 381.481182146}},
  {"root_unscented", {"square root unscented Kalman filter", [] {
      return track<Kalman::SquareRootUnscentedKalmanFilter<State>, Kalman::SquareRootBase>({1.0});
    }, 379.653953418}},
};

}  // namespace

int main(int argc, char ** argv) {return rtswe_eval::run_library_probe(argc, argv, kLoops);}
