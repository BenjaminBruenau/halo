// rtfw: message types. Like the messages of robotics middleware they hold std::vector and std::string fields, so
// copying a message or growing one of its fields can allocate. Size the fields once outside the real-time path (for
// example resize() or reserve() in configure()); after that, assigning a message of the same or smaller size into one
// that already has the storage reuses it.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "rtfw/time.hpp"

namespace rtfw
{

struct Header
{
  Time stamp;
  std::uint32_t seq = 0;
  std::string frame_id;
};

struct Vector3
{
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

struct Quaternion
{
  double w = 1.0;
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

struct Twist
{
  Vector3 linear;
  Vector3 angular;
};

struct Pose
{
  Vector3 position;
  Quaternion orientation;
};

struct Imu
{
  Header header;
  Quaternion orientation;
  Vector3 angular_velocity;
  Vector3 linear_acceleration;
};

// One entry per joint. The vectors are parallel: position[i] belongs to name[i]. A field may be empty when the sender
// does not provide it.
struct JointState
{
  Header header;
  std::vector<std::string> name;
  std::vector<double> position;
  std::vector<double> velocity;
  std::vector<double> effort;
};

struct JointCommand
{
  Header header;
  std::vector<double> position;
  std::vector<double> velocity;
  std::vector<double> effort;
};

struct TrajectoryPoint
{
  std::vector<double> positions;
  std::vector<double> velocities;
  std::vector<double> accelerations;
  Duration time_from_start;
};

struct JointTrajectory
{
  Header header;
  std::vector<std::string> joint_names;
  std::vector<TrajectoryPoint> points;
};

// A generic numeric array, for example a sensor reading or a filter output.
struct Float64Array
{
  Header header;
  std::vector<double> data;
};

// Interleaved audio: samples[frame * channels + channel].
struct AudioBlock
{
  std::uint32_t sample_rate = 0;
  std::uint32_t channels = 0;
  std::vector<float> samples;
};

// A raw frame of a field bus or serial link.
struct ByteFrame
{
  Header header;
  std::uint16_t id = 0;
  std::vector<std::uint8_t> payload;
};

struct KeyValue
{
  std::string key;
  std::string value;
};

struct DiagnosticStatus
{
  enum Level : std::uint8_t { ok = 0, warn = 1, error = 2, stale = 3 };

  std::uint8_t level = ok;
  std::string name;
  std::string message;
  std::vector<KeyValue> values;
};

}  // namespace rtfw
