// rtfw: hand-off of data between non-real-time threads (callbacks, services, logging) and the real-time thread. Each
// class says which calls the real-time thread may make. A call that copies a T copies its vectors and strings too.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>

namespace rtfw
{

// The newest value from one non-real-time writer for one real-time reader, without locks. Three slots: the writer
// fills one, the reader holds one, the third holds the newest complete value.
template <class T>
class RealtimeBuffer
{
public:
  RealtimeBuffer() = default;
  explicit RealtimeBuffer(const T & initial) : slots_{initial, initial, initial} {}

  // Non-real-time. Copies value into a free slot and makes it the newest. The copy may allocate.
  void write_from_non_rt(const T & value)
  {
    slots_[back_] = value;
    back_ = middle_.exchange(back_ | kNew, std::memory_order_acq_rel) & kIndex;
  }

  // Real-time. The newest value, without copying and without locking. The reference stays valid until the next call.
  const T & read_from_rt()
  {
    if (middle_.load(std::memory_order_acquire) & kNew) {
      front_ = middle_.exchange(front_, std::memory_order_acq_rel) & kIndex;
    }
    return slots_[front_];
  }

private:
  static constexpr unsigned kIndex = 3;
  static constexpr unsigned kNew = 4;
  std::array<T, 3> slots_{};
  unsigned back_ = 0;
  std::atomic<unsigned> middle_{1};
  unsigned front_ = 2;
};

// A value shared under a mutex. set(), get() and get(out) wait for the mutex, so they belong on non-real-time
// threads. The real-time thread uses the try_ calls, which never wait and return false when the mutex is busy.
template <class T>
class RealtimeBox
{
public:
  RealtimeBox() = default;
  explicit RealtimeBox(const T & initial) : value_(initial) {}

  void set(const T & value)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    value_ = value;
  }

  // Returns a copy of the value.
  T get() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return value_;
  }

  // Assigns the value to out, which reuses out's storage when it is large enough.
  void get(T & out) const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    out = value_;
  }

  // Never waits. Assigns the value to out, which reuses out's storage when it is large enough.
  bool try_get(T & out) const
  {
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
      return false;
    }
    out = value_;
    return true;
  }

  // Never waits. Calls reader(const T &) under the mutex, without copying the value.
  template <class F>
  bool try_read(F && reader) const
  {
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
      return false;
    }
    reader(value_);
    return true;
  }

  // Never waits. Assigns value, which reuses the stored value's storage when it is large enough.
  bool try_set(const T & value)
  {
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
      return false;
    }
    value_ = value;
    return true;
  }

private:
  mutable std::mutex mutex_;
  T value_{};
};

// One message slot that the real-time thread fills in place and hands to a non-real-time consumer.
//   Real-time:      if (pub.trylock()) { pub.msg().data[0] = x; pub.unlock_and_publish(); }
//   Non-real-time:  pub.take(out);
// trylock() fails while the consumer has not taken the last message, so the real-time thread never waits. Size the
// slot's fields outside the real-time path, with the same trylock(), msg() and unlock() calls.
template <class T>
class RealtimePublisher
{
public:
  // Real-time. True when the slot is free, and then the caller owns it until unlock() or unlock_and_publish().
  bool trylock()
  {
    State expected = State::free;
    return state_.compare_exchange_strong(expected, State::filling, std::memory_order_acquire);
  }

  // The slot. Only the owner (after a successful trylock()) may touch it.
  T & msg() { return slot_; }

  // Real-time. Hands the slot to the consumer.
  void unlock_and_publish()
  {
    published_.fetch_add(1, std::memory_order_relaxed);
    state_.store(State::published, std::memory_order_release);
  }

  // Real-time. Gives the slot back without publishing.
  void unlock() { state_.store(State::free, std::memory_order_release); }

  // Real-time. Copies message into the slot and publishes it, or returns false when the slot is not free. The copy
  // reuses the slot's storage when it is large enough.
  bool try_publish(const T & message)
  {
    if (!trylock()) {
      return false;
    }
    slot_ = message;
    unlock_and_publish();
    return true;
  }

  // Non-real-time consumer. Assigns the published message to out and frees the slot, or returns false when nothing
  // was published since the last take().
  bool take(T & out)
  {
    if (state_.load(std::memory_order_acquire) != State::published) {
      return false;
    }
    out = slot_;
    state_.store(State::free, std::memory_order_release);
    return true;
  }

  std::uint64_t published() const { return published_.load(std::memory_order_relaxed); }

private:
  enum class State { free, filling, published };
  std::atomic<State> state_{State::free};
  T slot_{};
  std::atomic<std::uint64_t> published_{0};
};

}  // namespace rtfw
