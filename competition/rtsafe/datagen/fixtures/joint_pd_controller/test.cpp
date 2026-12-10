#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "kernel.hpp"
#include "rtk/check.hpp"

namespace
{

constexpr std::int64_t kMs = 1'000'000;
constexpr double kKp = 40.0;
constexpr double kKd = 2.5;
constexpr double kMaxEffort = 30.0;
constexpr double kRate = 2000.0;
constexpr std::int64_t kTimeoutNs = 20 * kMs;
constexpr int kCycles = 800;

rtfw::JointState make_state(int k, std::int64_t stamp_ns, std::size_t joints)
{
  rtfw::JointState s;
  s.header.stamp = rtfw::Time{stamp_ns};
  s.header.frame_id = "base";
  for (std::size_t i = 0; i < joints; ++i) {
    s.name.push_back("joint_" + std::to_string(i));
    s.position.push_back(0.3 * std::sin(0.01 * k + static_cast<double>(i)));
    s.velocity.push_back(0.5 * std::cos(0.02 * k + 2.0 * static_cast<double>(i)));
  }
  return s;
}

rtfw::JointCommand make_target(const std::vector<double> & positions)
{
  rtfw::JointCommand c;
  c.header.frame_id = "base";
  c.position = positions;
  return c;
}

double clamp(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

}  // namespace

int main()
{
  rtk::setup();
  rtk::Run run;
  JointPdController ctl;

  rtfw::ParameterMap params;
  params.set("joints", std::vector<std::string>{"shoulder", "elbow", "wrist"});
  params.set("kp", kKp);
  params.set("kd", kKd);
  params.set("max_effort", kMaxEffort);
  params.set("max_effort_rate", kRate);
  params.set("state_timeout", 0.02);

  const auto early = rtk::guarded(run, [&] { return ctl.update(rtfw::Time{0}, rtfw::Duration{kMs}); });
  rtk::expect(run, early == rtfw::ReturnCode::error, "update before activate returns error");
  rtk::expect(run, ctl.activate() == rtfw::ReturnCode::error, "activate before configure returns error");
  rtk::expect(run, ctl.configure(params) == rtfw::ReturnCode::ok, "configure");
  rtk::expect(run, ctl.activate() == rtfw::ReturnCode::ok, "activate");

  // The expected behavior, computed from the specification.
  std::vector<double> last(3, 0.0);
  std::vector<double> target(3, 0.0);
  rtfw::JointState latest;
  bool have_state = false;
  bool was_stale = false;
  bool pending = false;
  std::vector<double> pending_effort(3, 0.0);
  std::int64_t pending_stamp = 0;
  int logs = 0;
  rtfw::JointCommand out;

  for (int k = 0; k < kCycles; ++k) {
    const std::int64_t now_ns = (k + 1) * kMs;
    const rtfw::Duration period{k % 50 == 49 ? 2 * kMs : kMs};

    if (k == 0 || k == 300 || k == 600) {
      target = k == 0 ? std::vector<double>{0.5, -0.3, 1.0}
                      : (k == 300 ? std::vector<double>{-0.2, 0.4, 0.0} : std::vector<double>{1.2, 0.0, -0.8});
      ctl.set_target(make_target(target));
    }
    // No state at k = 0, none from 200 to 229 (stale from 220 on), a wrong size at 400, invalid values at 450 and 451.
    if (k >= 1 && !(k >= 200 && k < 230)) {
      latest = make_state(k, now_ns, k == 400 ? 2 : 3);
      if (k == 450) {
        latest.position[1] = std::numeric_limits<double>::quiet_NaN();
      }
      if (k == 451) {
        latest.velocity[2] = std::numeric_limits<double>::infinity();
      }
      ctl.on_state(latest);
      have_state = true;
    }
    if (k == 500) {
      rtk::expect(run, ctl.deactivate() == rtfw::ReturnCode::ok, "deactivate");
    }
    if (k == 501) {
      rtk::expect(run, ctl.activate() == rtfw::ReturnCode::ok, "activate again");
      std::fill(last.begin(), last.end(), 0.0);
      was_stale = false;
    }

    const auto rc = rtk::guarded(run, [&] { return ctl.update(rtfw::Time{now_ns}, period); });
    const bool active = k != 500;
    rtk::expect(run, rc == (active ? rtfw::ReturnCode::ok : rtfw::ReturnCode::error),
                "return code at cycle " + std::to_string(k));

    if (active) {
      const bool stale = !have_state || latest.position.size() != 3 || latest.velocity.size() != 3 ||
                         now_ns - latest.header.stamp.ns > kTimeoutNs;
      if (stale) {
        std::fill(last.begin(), last.end(), 0.0);
        logs += was_stale ? 0 : 1;
        was_stale = true;
      } else {
        was_stale = false;
        const double max_step = kRate * period.seconds();
        for (std::size_t i = 0; i < 3; ++i) {
          const double q = latest.position[i];
          const double qd = latest.velocity[i];
          if (!std::isfinite(q) || !std::isfinite(qd)) {
            ++logs;
            continue;
          }
          const double raw = clamp(kKp * (target[i] - q) - kKd * qd, -kMaxEffort, kMaxEffort);
          last[i] += clamp(raw - last[i], -max_step, max_step);
        }
      }
      if (!pending) {
        pending = true;
        pending_effort = last;
        pending_stamp = now_ns;
      }
    }

    // The consumer misses a command now and then, so the next cycle finds the slot still full.
    if (k % 37 != 5) {
      const bool took = ctl.take_command(out);
      rtk::expect(run, took == pending, "command published at cycle " + std::to_string(k));
      if (took && pending) {
        rtk::expect(run, out.effort.size() == 3, "effort size at cycle " + std::to_string(k));
        rtk::expect(run, out.header.stamp.ns == pending_stamp, "command stamp at cycle " + std::to_string(k));
        for (std::size_t i = 0; i < 3 && i < out.effort.size(); ++i) {
          rtk::expect(run, rtk::near(out.effort[i], pending_effort[i]),
                      "effort " + std::to_string(i) + " at cycle " + std::to_string(k));
          rtk::trace(run, "effort[" + std::to_string(i) + "] at cycle " + std::to_string(k), out.effort[i]);
        }
      }
      pending = false;
    }
  }

  rtfw::Logger sink;
  sink.set_level(rtfw::Logger::Level::error);
  rtk::expect(run, ctl.flush_log(sink) == static_cast<std::size_t>(logs), "log records");
  return rtk::report(run);
}
