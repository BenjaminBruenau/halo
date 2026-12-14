// Census probe for RBDL: the model-based part of a 1 kHz controller for an arm with seven joints on a floating base, in
// one of several modes. Joint positions and velocities move on slow sines.
//   rbdl_probe <loop name> <cycles>

#include <cmath>
#include <memory>

#include <rbdl/rbdl.h>

#include "rtswe_eval/library_probe.hpp"

namespace
{

using namespace RigidBodyDynamics;
using namespace RigidBodyDynamics::Math;

struct Arm
{
  Model model;
  unsigned int hand = 0;
  VectorNd q, qd, qdd, tau;

  Arm()
  {
    model.gravity = Vector3d(0.0, 0.0, -9.81);
    unsigned int parent = model.AddBody(0, Xtrans(Vector3d(0, 0, 0)), Joint(JointTypeFloatingBase),
      Body(12.0, Vector3d(0, 0, 0.1), Vector3d(0.4, 0.4, 0.3)), "base");
    const Vector3d axes[7] = {{0, 0, 1}, {0, 1, 0}, {0, 0, 1}, {0, 1, 0}, {0, 0, 1}, {0, 1, 0}, {0, 0, 1}};
    for (int i = 0; i < 7; ++i) {
      parent = model.AddBody(parent, Xtrans(Vector3d(0, 0, 0.2)), Joint(JointTypeRevolute, axes[i]),
        Body(3.0 - 0.3 * i, Vector3d(0.01, 0, 0.1), Vector3d(0.02, 0.02, 0.005)), "link" + std::to_string(i));
    }
    hand = parent;
    q = VectorNd::Zero(model.q_size);
    qd = VectorNd::Zero(model.qdot_size);
    qdd = VectorNd::Zero(model.qdot_size);
    tau = VectorNd::Zero(model.qdot_size);
    model.SetQuaternion(1, Quaternion(0, 0, 0, 1), q);
  }

  void move(int k)
  {
    for (unsigned int i = 0; i < 7; ++i) {
      q[6 + i] = 0.4 * std::sin(0.02 * k + i);
      qd[6 + i] = 0.4 * std::cos(0.02 * k + i);
      qdd[6 + i] = -0.2 * std::sin(0.02 * k + i);
      tau[6 + i] = 2.0 * std::cos(0.03 * k + i);
    }
    q[2] = 0.05 * std::sin(0.05 * k);
    qd[0] = 0.1 * std::cos(0.05 * k);
  }
};

// cycle(arm, k) is the loop's work once the arm's state is set.
template <class Cycle>
std::function<std::function<double(int)>()> with_arm(Cycle cycle)
{
  return [cycle]() -> std::function<double(int)> {
           auto arm = std::make_shared<Arm>();
           return [arm, cycle](int k) mutable {
                    arm->move(k);
                    return cycle(*arm, k);
                  };
         };
}

const Vector3d kTip(0.0, 0.02, 0.1);

const std::map<std::string, rtswe_eval::LibraryLoop> kLoops = {
  {"inverse_dynamics", {"joint torques for a wanted motion", with_arm([](Arm & a, int) {
      InverseDynamics(a.model, a.q, a.qd, a.qdd, a.tau);
      return a.tau.sum();
    }), 53399.566548}},
  {"forward_dynamics", {"accelerations that given torques cause", with_arm([](Arm & a, int) {
      ForwardDynamics(a.model, a.q, a.qd, a.tau, a.qdd);
      return a.qdd.sum();
    }), -4378.58552106}},
  {"mass_matrix", {"joint space inertia and bias forces", with_arm([H = MatrixNd(MatrixNd::Zero(13, 13)),
      bias = VectorNd(VectorNd::Zero(13))](Arm & a, int) mutable {
      H.setZero();
      CompositeRigidBodyAlgorithm(a.model, a.q, H, true);
      NonlinearEffects(a.model, a.q, a.qd, bias);
      return H.sum() + bias.sum();
    }), 83807.5808441}},
  {"point_kinematics", {"position, velocity, acceleration and Jacobian of the tool", with_arm([
      J = MatrixNd(MatrixNd::Zero(3, 13)), J6 = MatrixNd(MatrixNd::Zero(6, 13))](Arm & a, int) mutable {
      UpdateKinematics(a.model, a.q, a.qd, a.qdd);
      J.setZero();
      J6.setZero();
      CalcPointJacobian(a.model, a.q, a.hand, kTip, J, false);
      CalcPointJacobian6D(a.model, a.q, a.hand, kTip, J6, false);
      return CalcBodyToBaseCoordinates(a.model, a.q, a.hand, kTip, false).sum() +
             CalcPointVelocity(a.model, a.q, a.qd, a.hand, kTip, false).sum() +
             CalcPointAcceleration(a.model, a.q, a.qd, a.qdd, a.hand, kTip, false).sum() + J.sum() + J6.sum() +
             CalcBodyWorldOrientation(a.model, a.q, a.hand, false).trace();
    }), 5023.90335749}},
  {"unit_torques", {"accelerations for torques through the factorised inertia", with_arm([](Arm & a, int) {
      CalcMInvTimesTau(a.model, a.q, a.tau, a.qdd, true);
      return a.qdd.sum();
    }), -2415.76970385}},
  {"momentum", {"centre of mass, momentum and energy", with_arm([](Arm & a, int) {
      double mass = 0.0;
      Vector3d com, velocity, momentum;
      Utils::CalcCenterOfMass(a.model, a.q, a.qd, nullptr, mass, com, &velocity, nullptr, &momentum);
      return mass + com.sum() + velocity.sum() + momentum.sum() +
             Utils::CalcPotentialEnergy(a.model, a.q, false) + Utils::CalcKineticEnergy(a.model, a.q, a.qd, false);
    }), 30566.3150428}},
  {"contact", {"accelerations with the tool held by a contact", [] {
      auto arm = std::make_shared<Arm>();
      auto contact = std::make_shared<ConstraintSet>();
      for (const Vector3d & axis : {Vector3d(1, 0, 0), Vector3d(0, 1, 0), Vector3d(0, 0, 1)}) {
        contact->AddContactConstraint(arm->hand, kTip, axis);
      }
      contact->Bind(arm->model);
      return [arm, contact](int k) {
               arm->move(k);
               ForwardDynamicsContactsKokkevis(arm->model, arm->q, arm->qd, arm->tau, *contact, arm->qdd);
               return arm->qdd.sum() + contact->force.sum();
             };
    }, 20619.534674}},
};

}  // namespace

int main(int argc, char ** argv) {return rtswe_eval::run_library_probe(argc, argv, kLoops);}
