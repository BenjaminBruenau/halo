// rtfw: the controller lifecycle. configure() reads the parameters and sizes every buffer, activate() and deactivate()
// switch the controller on and off. These run on a non-real-time thread and may allocate. update() runs on the
// real-time thread once per control period, only while the controller is active, and must not allocate, free, lock,
// wait or do I/O. A controller may have more real-time methods, for example an audio callback or a second rate.
#pragma once

#include "rtfw/parameters.hpp"
#include "rtfw/time.hpp"

namespace rtfw
{

enum class ReturnCode { ok, error };

class ControllerInterface
{
public:
  virtual ~ControllerInterface() = default;

  virtual ReturnCode configure(const ParameterMap & params) = 0;
  virtual ReturnCode activate() = 0;
  virtual ReturnCode deactivate() = 0;
  virtual ReturnCode update(Time now, Duration period) = 0;
};

}  // namespace rtfw
