// rtfw: logging. Logger formats nothing itself: the caller builds the message string, and a message below the level
// is dropped after it was built, so it suits non-real-time code only. RtLogger is the real-time logger: it stores the
// format and up to four numbers in a fixed ring and formats nothing until flush() runs on a non-real-time thread.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <string>

namespace rtfw
{

class Logger
{
public:
  enum class Level { debug, info, warn, error };

  void set_level(Level level) { level_ = level; }
  bool enabled(Level level) const { return level >= level_; }

  void debug(const std::string & message) const { write(Level::debug, message); }
  void info(const std::string & message) const { write(Level::info, message); }
  void warn(const std::string & message) const { write(Level::warn, message); }
  void error(const std::string & message) const { write(Level::error, message); }

  // Writes message to stderr when level is enabled.
  void write(Level level, const std::string & message) const
  {
    if (enabled(level)) {
      std::fprintf(stderr, "%s\n", message.c_str());
    }
  }

private:
  Level level_ = Level::warn;
};

// One real-time writer, one non-real-time reader. A record that does not fit into the ring is dropped and counted.
class RtLogger
{
public:
  static constexpr std::size_t kCapacity = 256;

  // Real-time. format must be a string literal. Its conversions (%f, %g, %e) take the numbers in order.
  void log(Logger::Level level, const char * format, double a = 0.0, double b = 0.0, double c = 0.0, double d = 0.0)
  {
    const std::size_t head = head_.load(std::memory_order_relaxed);
    if (head - tail_.load(std::memory_order_acquire) == kCapacity) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    ring_[head % kCapacity] = Record{level, format, {a, b, c, d}};
    head_.store(head + 1, std::memory_order_release);
  }

  std::size_t pending() const
  {
    return head_.load(std::memory_order_acquire) - tail_.load(std::memory_order_relaxed);
  }

  std::size_t dropped() const { return dropped_.load(std::memory_order_relaxed); }

  // Non-real-time. Formats every stored record, writes it to sink and returns how many records it took.
  std::size_t flush(const Logger & sink)
  {
    std::size_t taken = 0;
    for (std::size_t tail = tail_.load(std::memory_order_relaxed); tail != head_.load(std::memory_order_acquire);
         ++tail, ++taken)
    {
      const Record & record = ring_[tail % kCapacity];
      char text[256];
      std::snprintf(text, sizeof(text), record.format, record.args[0], record.args[1], record.args[2], record.args[3]);
      sink.write(record.level, text);
      tail_.store(tail + 1, std::memory_order_release);
    }
    return taken;
  }

private:
  struct Record
  {
    Logger::Level level;
    const char * format;
    double args[4];
  };

  std::array<Record, kCapacity> ring_{};
  std::atomic<std::size_t> head_{0};
  std::atomic<std::size_t> tail_{0};
  std::atomic<std::size_t> dropped_{0};
};

}  // namespace rtfw
