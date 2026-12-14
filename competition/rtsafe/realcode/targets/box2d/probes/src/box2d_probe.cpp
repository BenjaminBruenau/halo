// Census probe for Box2D: one step of a simulation per control cycle, as a planner or a game runs it, in one of several
// scenes. Every scene settles for kSettle steps before the guard, so the pools of the library have their size.
//   box2d_probe <loop name> <cycles>

#include <cmath>
#include <memory>
#include <vector>

#include <box2d/box2d.h>

#include "rtswe_eval/library_probe.hpp"

namespace
{

constexpr float kStep = 1.0F / 120.0F;
constexpr int kSettle = 300;

struct Scene
{
  b2World world{b2Vec2(0.0F, -10.0F)};
  std::vector<b2Body *> bodies;
  b2Body * ground = nullptr;

  Scene()
  {
    b2BodyDef def;
    ground = world.CreateBody(&def);
    b2ChainShape floor;  // it holds bodies on one side only, the left one seen along the chain is outside
    const b2Vec2 corners[4] = {{12, 20}, {12, 0}, {-12, 0}, {-12, 20}};
    floor.CreateChain(corners, 4, {12, 30}, {-12, 30});
    ground->CreateFixture(&floor, 0.0F);
  }

  b2Body * add(const b2Shape & shape, float x, float y, bool fast = false)
  {
    b2BodyDef def;
    def.type = b2_dynamicBody;
    def.position.Set(x, y);
    def.bullet = fast;
    def.allowSleep = false;
    b2Body * body = world.CreateBody(&def);
    b2FixtureDef fixture;
    fixture.shape = &shape;
    fixture.density = 1.0F;
    fixture.friction = 0.4F;
    fixture.restitution = 0.1F;
    body->CreateFixture(&fixture);
    bodies.push_back(body);
    return body;
  }

  double step(int k)
  {
    const float push = 3.0F * std::sin(0.05F * k);
    for (b2Body * b : bodies) {b->ApplyForceToCenter(b2Vec2(push * b->GetMass(), 0.0F), true);}
    world.Step(kStep, 8, 3);
    double sum = 0.0;
    for (const b2Body * b : bodies) {sum += b->GetPosition().x + b->GetPosition().y + 0.1 * b->GetAngle();}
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

void boxes(Scene & s)
{
  b2PolygonShape box;
  box.SetAsBox(0.4F, 0.4F);
  for (int i = 0; i < 24; ++i) {s.add(box, -4.0F + 1.1F * (i % 8), 0.5F + 1.0F * (i / 8));}
}

void mixed(Scene & s)
{
  b2PolygonShape box, tri;
  b2CircleShape ball;
  box.SetAsBox(0.5F, 0.25F);
  const b2Vec2 corners[3] = {{-0.4F, -0.3F}, {0.4F, -0.3F}, {0.0F, 0.5F}};
  tri.Set(corners, 3);
  ball.m_radius = 0.35F;
  for (int i = 0; i < 18; ++i) {
    const b2Shape * shapes[3] = {&box, &tri, &ball};
    s.add(*shapes[i % 3], -5.0F + 1.2F * (i % 9), 1.0F + 1.2F * (i / 9));
  }
}

void walker(Scene & s)
{
  b2PolygonShape trunk, leg;
  trunk.SetAsBox(0.8F, 0.3F);
  leg.SetAsBox(0.12F, 0.5F);
  for (int n = 0; n < 3; ++n) {
    const float x = -5.0F + 5.0F * n;
    b2Body * body = s.add(trunk, x, 2.0F);
    for (const float side : {-0.6F, 0.6F}) {
      b2Body * upper = s.add(leg, x + side, 1.4F);
      b2RevoluteJointDef hip;
      hip.Initialize(body, upper, b2Vec2(x + side, 1.9F));
      hip.enableMotor = true;
      hip.motorSpeed = 1.5F;
      hip.maxMotorTorque = 8.0F;
      hip.enableLimit = true;
      hip.lowerAngle = -0.6F;
      hip.upperAngle = 0.6F;
      s.world.CreateJoint(&hip);
      b2Body * foot = s.add(leg, x + side, 0.6F);
      b2PrismaticJointDef knee;
      knee.Initialize(upper, foot, upper->GetWorldCenter(), b2Vec2(0.0F, 1.0F));
      knee.enableLimit = true;
      knee.lowerTranslation = -0.2F;
      knee.upperTranslation = 0.2F;
      s.world.CreateJoint(&knee);
    }
    b2DistanceJointDef rope;
    rope.Initialize(s.ground, body, b2Vec2(x, 8.0F), body->GetWorldCenter());
    rope.minLength = 0.0F;
    rope.maxLength = 8.0F;
    b2LinearStiffness(rope.stiffness, rope.damping, 1.0F, 0.5F, s.ground, body);
    s.world.CreateJoint(&rope);
  }
}

struct Nearest : b2RayCastCallback
{
  float fraction = 1.0F;
  float ReportFixture(b2Fixture *, const b2Vec2 &, const b2Vec2 &, float f) override {return fraction = f;}
};

struct Count : b2QueryCallback
{
  int fixtures = 0;
  bool ReportFixture(b2Fixture *) override {++fixtures; return true;}
};

const std::map<std::string, rtswe_eval::LibraryLoop> kLoops = {
  {"stack", {"24 boxes in three layers", scene(boxes, kNothing), 5282.9171307, 1e-3}},
  {"mixed_shapes", {"boxes, triangles and balls in a heap", scene(mixed, kNothing), -172.608292695, 1e-3}},
  {"walkers", {"three machines with motors, sliding feet and springs", scene(walker, kNothing), 3233.52409391, 1e-3}},
  {"fast_balls", {"fast balls that the step must not let through walls", scene([](Scene & s) {
      b2CircleShape ball;
      ball.m_radius = 0.2F;
      for (int i = 0; i < 6; ++i) {s.add(ball, -4.0F + 1.5F * i, 3.0F, true);}
      boxes(s);
    }, [](Scene & s, int k) {
      if (k % 20 == 0) {
        for (int i = 0; i < 6; ++i) {s.bodies[i]->SetLinearVelocity(b2Vec2(i % 2 == 0 ? 60.0F : -60.0F, 15.0F));}
      }
      return 0.0;
    }), 63608.9445998, 1e-2}},
  {"range_finder", {"a heap and a range finder with 32 beams", scene(mixed, [](Scene & s, int k) {
      double sum = 0.0;
      for (int i = 0; i < 32; ++i) {
        const float angle = 0.01F * k + 0.2F * i;
        Nearest hit;
        s.world.RayCast(&hit, b2Vec2(0.0F, 4.0F), b2Vec2(15.0F * std::cos(angle), 4.0F + 15.0F * std::sin(angle)));
        sum += hit.fraction;
      }
      Count near;
      b2AABB area;
      area.lowerBound.Set(-2.0F, 0.0F);
      area.upperBound.Set(2.0F, 2.0F);
      s.world.QueryAABB(&near, area);
      return sum + near.fixtures;
    }), 6057.41408323, 1e-3}},
};

}  // namespace

int main(int argc, char ** argv) {return rtswe_eval::run_library_probe(argc, argv, kLoops);}
