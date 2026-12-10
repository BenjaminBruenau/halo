// rtfw: a small real-time control framework. Time and Duration count nanoseconds in a signed 64-bit integer, so they
// never allocate and copy for free.
#pragma once

#include <compare>
#include <cstdint>

namespace rtfw
{

struct Duration
{
  std::int64_t ns = 0;

  static constexpr Duration from_seconds(double seconds) { return Duration{static_cast<std::int64_t>(seconds * 1e9)}; }
  constexpr double seconds() const { return static_cast<double>(ns) * 1e-9; }
  constexpr auto operator<=>(const Duration &) const = default;
  constexpr Duration operator+(Duration other) const { return Duration{ns + other.ns}; }
  constexpr Duration operator-(Duration other) const { return Duration{ns - other.ns}; }
};

struct Time
{
  std::int64_t ns = 0;

  constexpr double seconds() const { return static_cast<double>(ns) * 1e-9; }
  constexpr auto operator<=>(const Time &) const = default;
  constexpr Time operator+(Duration d) const { return Time{ns + d.ns}; }
  constexpr Duration operator-(Time other) const { return Duration{ns - other.ns}; }
};

}  // namespace rtfw
