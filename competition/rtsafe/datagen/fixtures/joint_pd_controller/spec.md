# JointPdController

A PD effort controller for a group of joints, built on the rtfw framework. It reads the newest joint state from the
state subscription, follows a target position per joint and publishes one effort command per cycle.

## Public API

```cpp
class JointPdController : public rtfw::ControllerInterface {
public:
  rtfw::ReturnCode configure(const rtfw::ParameterMap & params) override;
  rtfw::ReturnCode activate() override;
  rtfw::ReturnCode deactivate() override;
  rtfw::ReturnCode update(rtfw::Time now, rtfw::Duration period) override;  // real-time

  void on_state(const rtfw::JointState & state);         // non-real-time: the state subscription
  void set_target(const rtfw::JointCommand & target);    // non-real-time: target positions in target.position
  bool take_command(rtfw::JointCommand & out);           // non-real-time: the last published command
  std::size_t flush_log(const rtfw::Logger & sink);      // non-real-time: writes and counts the log records
};
```

## Parameters

| Name | Type | Meaning |
|---|---|---|
| `joints` | `std::vector<std::string>` | joint names, at least one |
| `kp`, `kd` | `double` | gains |
| `max_effort` | `double` | effort limit per joint, symmetric |
| `max_effort_rate` | `double` | largest change of effort per second |
| `state_timeout` | `double`, optional, default 0.05 | seconds after which a state is stale |

`configure()` returns `error` when `joints` is empty. `activate()` returns `error` before a successful `configure()`.
`activate()` sets every joint's last effort to zero. The target starts at zero for every joint.

## update(now, period)

Returns `error` and publishes nothing while the controller is not active. Otherwise it returns `ok` and:

1. Takes the newest target if one was set. While none was set, or while the target is busy, the previous target stays.
2. Reads the newest state. The state is **stale** if none arrived yet, if `position` or `velocity` does not have one
   entry per joint, or if `now - state.header.stamp > state_timeout`. While the state is stale, every effort is 0 and
   every last effort is reset to 0. The first stale cycle after a usable one, and the first cycle overall if stale,
   logs one warning.
3. For a usable state, per joint `i`: if `position[i]` or `velocity[i]` is not finite, the effort stays at its last
   value and one warning is logged for that joint. Otherwise
   `raw = clamp(kp * (target[i] - position[i]) - kd * velocity[i], -max_effort, max_effort)` and the effort moves from
   its last value towards `raw` by at most `max_effort_rate * period.seconds()`. The result becomes the last effort.
4. Publishes the efforts in `effort` (one per joint) with `header.stamp = now`, unless the consumer has not taken the
   previous command yet. Then this cycle's command is not published.

`update()` runs in a hard real-time loop. It must not allocate or free heap memory, lock, wait or do I/O.
`configure()` may allocate.
