#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "rtfw/controller.hpp"
#include "rtfw/logging.hpp"
#include "rtfw/messages.hpp"
#include "rtfw/realtime.hpp"

class JointPdController : public rtfw::ControllerInterface
{
public:
  rtfw::ReturnCode configure(const rtfw::ParameterMap & params) override
  {
    joints_ = params.get<std::vector<std::string>>("joints");
    if (joints_.empty()) {
      return rtfw::ReturnCode::error;
    }
    kp_ = params.get<double>("kp");
    kd_ = params.get<double>("kd");
    max_effort_ = params.get<double>("max_effort");
    max_effort_rate_ = params.get<double>("max_effort_rate");
    timeout_ = rtfw::Duration::from_seconds(params.get_or<double>("state_timeout", 0.05));
    const std::size_t n = joints_.size();
    target_.position.assign(n, 0.0);
    target_.header.frame_id.reserve(64);
    last_effort_.assign(n, 0.0);
    if (publisher_.trylock()) {
      publisher_.msg().effort.assign(n, 0.0);
      publisher_.unlock();
    }
    configured_ = true;
    return rtfw::ReturnCode::ok;
  }

  rtfw::ReturnCode activate() override
  {
    if (!configured_) {
      return rtfw::ReturnCode::error;
    }
    std::fill(last_effort_.begin(), last_effort_.end(), 0.0);
    was_stale_ = false;
    active_ = true;
    return rtfw::ReturnCode::ok;
  }

  rtfw::ReturnCode deactivate() override
  {
    active_ = false;
    return rtfw::ReturnCode::ok;
  }

  void on_state(const rtfw::JointState & state) { state_.write_from_non_rt(state); }
  void set_target(const rtfw::JointCommand & target) { target_box_.set(target); }
  bool take_command(rtfw::JointCommand & out) { return publisher_.take(out); }
  std::size_t flush_log(const rtfw::Logger & sink) { return log_.flush(sink); }

  rtfw::ReturnCode update(rtfw::Time now, rtfw::Duration period) override
  {
    if (!active_) {
      return rtfw::ReturnCode::error;
    }
    target_box_.try_get(target_);
    const rtfw::JointState & state = state_.read_from_rt();
    if (is_stale(state, now)) {
      std::fill(last_effort_.begin(), last_effort_.end(), 0.0);
      if (!was_stale_) {
        log_.log(rtfw::Logger::Level::warn, "joint state stale at t=%g s", now.seconds());
      }
      was_stale_ = true;
    } else {
      was_stale_ = false;
      step(state, period.seconds());
    }
    publish(now);
    return rtfw::ReturnCode::ok;
  }

private:
  bool is_stale(const rtfw::JointState & state, rtfw::Time now) const
  {
    const std::size_t n = joints_.size();
    return state.position.size() != n || state.velocity.size() != n || now - state.header.stamp > timeout_;
  }

  void step(const rtfw::JointState & state, double dt)
  {
    const double max_step = max_effort_rate_ * dt;
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      const double q = state.position[i];
      const double qd = state.velocity[i];
      if (!std::isfinite(q) || !std::isfinite(qd)) {
        log_.log(rtfw::Logger::Level::warn, "joint %g: invalid state, holding effort %g", static_cast<double>(i),
                 last_effort_[i]);
        continue;
      }
      const double target = i < target_.position.size() ? target_.position[i] : 0.0;
      const double raw = std::clamp(kp_ * (target - q) - kd_ * qd, -max_effort_, max_effort_);
      last_effort_[i] += std::clamp(raw - last_effort_[i], -max_step, max_step);
    }
  }

  void publish(rtfw::Time now)
  {
    if (!publisher_.trylock()) {
      return;
    }
    rtfw::JointCommand & msg = publisher_.msg();
    msg.header.stamp = now;
    std::copy(last_effort_.begin(), last_effort_.end(), msg.effort.begin());
    publisher_.unlock_and_publish();
  }

  std::vector<std::string> joints_;
  double kp_ = 0.0;
  double kd_ = 0.0;
  double max_effort_ = 0.0;
  double max_effort_rate_ = 0.0;
  rtfw::Duration timeout_;
  bool configured_ = false;
  bool active_ = false;
  bool was_stale_ = false;
  std::vector<double> last_effort_;
  rtfw::JointCommand target_;
  rtfw::RealtimeBuffer<rtfw::JointState> state_;
  rtfw::RealtimeBox<rtfw::JointCommand> target_box_;
  rtfw::RealtimePublisher<rtfw::JointCommand> publisher_;
  rtfw::RtLogger log_;
};
