// rtfw: named parameters, as a controller receives them at configure() time. Every lookup builds a std::string key
// and searches a std::map, and get() returns a copy, so read the parameters into plain members once outside the
// real-time path.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace rtfw
{

using ParameterValue =
  std::variant<bool, std::int64_t, double, std::string, std::vector<double>, std::vector<std::string>>;

class ParameterMap
{
public:
  void set(const std::string & name, ParameterValue value) { values_[name] = std::move(value); }

  bool has(const std::string & name) const { return values_.find(name) != values_.end(); }

  // A copy of the value. Throws std::out_of_range when name is missing and std::bad_variant_access when the value has
  // another type. Integers are std::int64_t.
  template <class T>
  T get(const std::string & name) const
  {
    return std::get<T>(values_.at(name));
  }

  // Like get(), but returns fallback when name is missing.
  template <class T>
  T get_or(const std::string & name, const T & fallback) const
  {
    const auto it = values_.find(name);
    return it == values_.end() ? fallback : std::get<T>(it->second);
  }

private:
  std::map<std::string, ParameterValue> values_;
};

}  // namespace rtfw
