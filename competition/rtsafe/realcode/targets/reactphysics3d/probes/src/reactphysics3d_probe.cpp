// Census probe for ReactPhysics3D: one step of a simulation per control cycle, in one of several scenes. Every scene
// settles for kSettle steps before the guard, so the pools of the library have their size.
//   reactphysics3d_probe <loop name> <cycles>

#include <cmath>
#include <memory>
#include <vector>

#include <reactphysics3d/reactphysics3d.h>

#include "rtswe_eval/library_probe.hpp"

namespace
{

using namespace reactphysics3d;

constexpr float kStep = 1.0F / 120.0F;
constexpr int kSettle = 300;

struct Scene
{
  PhysicsCommon common;
  PhysicsWorld * world = common.createPhysicsWorld();
  std::vector<RigidBody *> bodies;
  RigidBody * floor = nullptr;

  Scene()
  {
    world->enableSleeping(false);
    floor = world->createRigidBody(Transform(Vector3(0, -1, 0), Quaternion::identity()));
    floor->setType(BodyType::STATIC);
    floor->addCollider(common.createBoxShape(Vector3(20, 1, 20)), Transform::identity());
  }

  RigidBody * add(CollisionShape * shape, const Vector3 & position)
  {
    RigidBody * body = world->createRigidBody(Transform(position, Quaternion::fromEulerAngles(0.1F, 0.2F, 0.0F)));
    Collider * collider = body->addCollider(shape, Transform::identity());
    collider->getMaterial().setBounciness(0.1F);
    body->updateMassPropertiesFromColliders();
    bodies.push_back(body);
    return body;
  }

  double step(int k)
  {
    const float push = 2.0F * std::sin(0.05F * k);
    for (RigidBody * b : bodies) {b->applyWorldForceAtCenterOfMass(Vector3(push * b->getMass(), 0, 0));}
    world->update(kStep);
    double sum = 0.0;
    for (const RigidBody * b : bodies) {
      const Vector3 & p = b->getTransform().getPosition();
      sum += p.x + p.y + p.z;
    }
    return sum;
  }
};

// build(scene) fills the scene, after(scene, k) is what the cycle asks the world after the step.
template <class Build, class After>
std::function<std::function<double(int)>()> scene(Build build, After after)
{
  return [build, after]() -> std::function<double(int)> {
           auto s = std::make_shared<Scene>();
           build(*s);
           for (int k = -kSettle; k < 0; ++k) {
             s->step(k);
             after(*s, k);
           }
           return [s, after](int k) {
                    const double sum = s->step(k);
                    return sum + after(*s, k);
                  };
         };
}

const auto kNothing = [](Scene &, int) {return 0.0;};

Vector3 place(int i) {return Vector3(-3.0F + 1.3F * (i % 5), 0.8F + 1.2F * (i / 10), -1.0F + 1.4F * ((i / 5) % 2));}

void boxes(Scene & s)
{
  BoxShape * box = s.common.createBoxShape(Vector3(0.4F, 0.3F, 0.5F));
  for (int i = 0; i < 20; ++i) {s.add(box, place(i));}
}

void round_shapes(Scene & s)
{
  SphereShape * ball = s.common.createSphereShape(0.4F);
  CapsuleShape * capsule = s.common.createCapsuleShape(0.25F, 0.6F);
  for (int i = 0; i < 20; ++i) {
    s.add(i % 2 == 0 ? static_cast<CollisionShape *>(ball) : capsule, place(i))->setAngularDamping(0.3F);
  }
}

void chains(Scene & s)
{
  BoxShape * link = s.common.createBoxShape(Vector3(0.1F, 0.3F, 0.1F));
  for (int n = 0; n < 3; ++n) {
    RigidBody * above = s.floor;
    for (int i = 0; i < 4; ++i) {
      const Vector3 top(-3.0F + 3.0F * n, 5.0F - 0.7F * i, 0.0F);
      RigidBody * body = s.add(link, top - Vector3(0, 0.35F, 0));
      if (n == 0) {
        BallAndSocketJointInfo joint(above, body, top);
        s.world->createJoint(joint);
      } else if (n == 1) {
        HingeJointInfo joint(above, body, top, Vector3(0, 0, 1));
        joint.isMotorEnabled = true;
        joint.motorSpeed = 0.5F;
        joint.maxMotorTorque = 2.0F;
        s.world->createJoint(joint);
      } else if (i == 0) {
        SliderJointInfo joint(above, body, top, Vector3(0, 1, 0), -0.5F, 0.5F);
        s.world->createJoint(joint);
      } else {
        FixedJointInfo joint(above, body, top);
        s.world->createJoint(joint);
      }
      above = body;
    }
  }
}

struct Nearest : RaycastCallback
{
  decimal fraction = 1.0F;
  decimal notifyRaycastHit(const RaycastInfo & info) override {return fraction = info.hitFraction;}
};

const std::map<std::string, rtswe_eval::LibraryLoop> kLoops = {
  {"boxes", {"20 boxes in a heap", scene(boxes, kNothing), -177.633538365, 1e-2}},
  {"round_shapes", {"balls and capsules in a heap", scene(round_shapes, kNothing), -5581.28495455, 1e-2}},
  {"chains", {"three chains with ball, hinge, slider and fixed joints", scene(chains, kNothing), 9128.98970269, 1e-2}},
  {"range_finder", {"a heap and a range finder with 32 beams", scene(round_shapes, [](Scene & s, int k) {
      double sum = 0.0;
      for (int i = 0; i < 32; ++i) {
        const float angle = 0.01F * k + 0.2F * i;
        Nearest hit;
        s.world->raycast(Ray(Vector3(0, 3, 0), Vector3(12.0F * std::cos(angle), 0.1F, 12.0F * std::sin(angle))), &hit);
        sum += hit.fraction;
      }
      return sum;
    }), 818.715045452, 1e-2}},
};

}  // namespace

int main(int argc, char ** argv) {return rtswe_eval::run_library_probe(argc, argv, kLoops);}
