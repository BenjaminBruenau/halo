#pragma once

#include <cstddef>

#include "rtfw/controller.hpp"
#include "rtfw/logging.hpp"
#include "rtfw/messages.hpp"
#include "rtfw/realtime.hpp"

class JointPdController : public rtfw::ControllerInterface
{
public:
  rtfw::ReturnCode configure(const rtfw::ParameterMap &) override { return rtfw::ReturnCode::ok; }  // TODO
  rtfw::ReturnCode activate() override { return rtfw::ReturnCode::ok; }  // TODO
  rtfw::ReturnCode deactivate() override { return rtfw::ReturnCode::ok; }  // TODO

  void on_state(const rtfw::JointState &) {}  // TODO
  void set_target(const rtfw::JointCommand &) {}  // TODO
  bool take_command(rtfw::JointCommand &) { return false; }  // TODO
  std::size_t flush_log(const rtfw::Logger &) { return 0; }  // TODO

  rtfw::ReturnCode update(rtfw::Time, rtfw::Duration) override { return rtfw::ReturnCode::ok; }  // TODO
};
