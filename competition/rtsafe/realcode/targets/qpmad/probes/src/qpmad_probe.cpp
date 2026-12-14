// Census probe for qpmad: the quadratic program of a model predictive controller, solved in every cycle. A cart follows
// a moving reference over a horizon of kSteps accelerations, inside limits for the acceleration and the velocity.
//   qpmad_probe <loop name> <cycles>

#include <cmath>

#include <qpmad/solver.h>

#include "rtswe_eval/library_probe.hpp"

namespace
{

constexpr int kSteps = 12;
constexpr double kDt = 0.05;
using Vector = Eigen::Matrix<double, kSteps, 1>;
using Matrix = Eigen::Matrix<double, kSteps, kSteps>;

struct Cart
{
  Matrix to_position;  // the positions over the horizon, for the accelerations
  Matrix to_velocity;
  double position = 0.0;
  double velocity = 0.0;

  Cart()
  {
    to_position.setZero();
    to_velocity.setZero();
    for (int i = 0; i < kSteps; ++i) {
      for (int j = 0; j <= i; ++j) {
        to_velocity(i, j) = kDt;
        to_position(i, j) = kDt * kDt * (i - j + 0.5);
      }
    }
  }
};

// kReserve: the solver's sizes are not fixed while compiling, so it takes its memory at the start. kGeneral: with limits
// for the velocity. kEqual: the plan has to end without an acceleration.
template <class Solver, bool kReserve, bool kGeneral, bool kEqual>
std::function<double(int)> controller()
{
  Solver solver;
  if constexpr (kReserve) {solver.reserve(kSteps, kSteps, kSteps);}
  return [solver, cart = Cart(), x = Vector(), H = Matrix(), h = Vector(), lb = Vector(), ub = Vector(), A = Matrix(),
           Alb = Vector(), Aub = Vector()](int k) mutable {
           Vector error;
           for (int i = 0; i < kSteps; ++i) {
             error[i] = cart.position + cart.velocity * kDt * (i + 1) - 1.5 * std::sin(0.08 * (k + i));
           }
           H.noalias() = cart.to_position.transpose() * cart.to_position;
           H.diagonal().array() += 1e-3;
           h.noalias() = cart.to_position.transpose() * error;
           lb.setConstant(-4.0);
           ub.setConstant(4.0);
           if (kEqual) {lb[kSteps - 1] = ub[kSteps - 1] = 0.0;}
           typename Solver::ReturnStatus status;
           if constexpr (kGeneral) {
             A = cart.to_velocity;
             Alb.setConstant(-1.2 - cart.velocity);
             Aub.setConstant(1.2 - cart.velocity);
             status = solver.solve(x, H, h, lb, ub, A, Alb, Aub);
           } else {
             status = solver.solve(x, H, h, lb, ub);
           }
           if (status != Solver::OK) {return std::nan("");}
           cart.position += cart.velocity * kDt + 0.5 * kDt * kDt * x[0];
           cart.velocity += kDt * x[0];
           return cart.position + x.sum();
         };
}

using Fixed = qpmad::SolverTemplate<double, kSteps, 1, kSteps>;
using Sized = qpmad::Solver;

const std::map<std::string, rtswe_eval::LibraryLoop> kLoops = {
  {"bounds", {"limits of the acceleration only, sizes fixed while compiling", controller<Fixed, false, false, false>, -498.784637343}},
  {"velocity", {"limits of the velocity too, sizes fixed while compiling", controller<Fixed, false, true, false>, -338.096812498}},
  {"equality", {"with one fixed variable, sizes fixed while compiling", controller<Fixed, false, true, true>, -336.188375574}},
  {"velocity_sized", {"limits of the velocity too, sizes reserved at the start", controller<Sized, true, true, false>, -338.096812498}},
};

}  // namespace

int main(int argc, char ** argv) {return rtswe_eval::run_library_probe(argc, argv, kLoops);}
