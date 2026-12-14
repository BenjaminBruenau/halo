// Runs a part of Aerial's task library in guarded real-time cycles.  aerial_probe <worker|containers|round> <cycles>
//   worker      one worker's work on a prepared graph of five tasks: ready, parents, start, run, end, all monitored
//   containers  the bounded queue and the flat map that the scheduler keeps its work in
//   round       the preparation of a graph for its next scheduling round from the task pool
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string_view>
#include <vector>

#include "rtswe_eval/probe_report.hpp"
#include "task/bounded_queue.hpp"
#include "task/flat_map.hpp"
#include "task/task.hpp"
#include "task/task_graph.hpp"
#include "task/task_monitor.hpp"
#include "task/time.hpp"

namespace ft = framework::task;

namespace
{

// A radio slot with numbers whose results are known: four steps in a diamond and one that reads its user data.
struct Slot
{
  std::array<double, 64> samples{};
  double power = 0, offset = 0, sum = 0, gain = 0;
};

struct Work
{
  Slot slot;
  ft::TaskGraph graph{"uplink_slot_processing"};

  Work()
  {
    graph.register_task("receive_samples").function([this] {
      for (std::size_t i = 0; i < slot.samples.size(); ++i) {slot.samples[i] = slot.offset + static_cast<double>(i);}
    }).add();
    graph.register_task("measure_signal_power").depends_on("receive_samples").function([this] {
      slot.power = 0;
      for (double s : slot.samples) {slot.power += s * s;}
    }).add();
    graph.register_task("sum_signal_samples").depends_on("receive_samples").function([this] {
      slot.sum = 0;
      for (double s : slot.samples) {slot.sum += s;}
    }).add();
    graph.register_task("combine_measurements").depends_on(std::vector<std::string_view>{"measure_signal_power", "sum_signal_samples"})
    .function([this] {slot.gain = slot.power - slot.sum * slot.sum / 64.0;}).add();
    graph.register_task("scale_by_user_gain").depends_on("combine_measurements").user_data(2.5)
    .function([this](const ft::TaskContext & context) {slot.gain *= context.get_user_data<double>().value_or(0.0);}).add();
    graph.build();
  }

  // The sum of (i - 31.5)^2 over 64 samples does not depend on the offset.
  bool right() const {return std::abs(slot.gain - 2.5 * 21840.0) < 1e-6 * 21840.0;}
};

int report(const char * name, const char * what, int cycles, const std::function<bool(int)> & cycle, const std::function<void(int)> & before)
{
  rtswe_eval::install_hooks();
  for (int k = 0; k < 5; ++k) {
    before(k);
    if (!cycle(k)) {return 1;}
  }
  rtswe_eval::print(rtswe_eval::run_cycles(name, what, cycles, cycle, before));
  return 0;
}

int worker(int cycles)
{
  Work work;
  ft::TaskMonitor monitor(4096);
  if (monitor.start()) {return 1;}
  std::vector<std::shared_ptr<ft::Task>> tasks;
  const auto completed = [](ft::TaskStatus s) {return s == ft::TaskStatus::Completed;};
  const std::function<bool(ft::TaskStatus)> broken = [](ft::TaskStatus s) {
      return s == ft::TaskStatus::Failed || s == ft::TaskStatus::Cancelled;
    };
  const int result = report("worker", "one worker runs a prepared graph of five monitored tasks", cycles, [&](int) {
      bool ok = true;
      for (const auto & task : tasks) {
        const ft::Nanos now = ft::Time::now_ns();
        ok &= task->is_ready(now, ft::Nanos{1000}) && task->all_parents_match(completed) && !task->any_parent_matches(broken);
        ok &= !monitor.record_start(task->get_task_id(), 3, now);
        const ft::TaskResult done = task->execute();
        ok &= done.is_success() && !monitor.record_end(task->get_task_id(), ft::Time::now_ns(), done.status);
        ok &= task->status() == ft::TaskStatus::Completed && !task->get_task_name().empty();
      }
      return ok && tasks.size() == 5 && work.right();
    }, [&](int k) {
      work.slot.offset = 0.25 * (k % 40);
      tasks = work.graph.prepare_tasks(ft::Time::now_ns());
      for (const auto & task : tasks) {
        if (monitor.register_task(ft::TaskHandle(task))) {std::abort();}
      }
    });
  monitor.stop();
  return result;
}

int containers(int cycles)
{
  struct Entry {std::uint64_t id; std::int64_t time; double load;};
  ft::BoundedQueue<Entry> queue(64);
  ft::FlatMap<std::uint64_t, Entry> running(64, ft::GrowthStrategy::Throw), recent(32, ft::GrowthStrategy::Evict);
  std::uint64_t next = 1;
  return report("containers", "the scheduler's queue and maps", cycles, [&](int) {
      bool ok = true;
      const std::uint64_t first = next;
      for (int i = 0; i < 20; ++i, ++next) {ok &= queue.enqueue(Entry{next, static_cast<std::int64_t>(next * 10), 0.5 * static_cast<double>(next)});}
      double load = 0;
      while (const auto entry = queue.try_pop()) {
        ok &= running.insert({entry->id, *entry}).second;
        running[entry->id].time += 5;
        load += entry->load;
      }
      for (std::uint64_t id = first; id < next; ++id) {
        const auto it = running.find(id);
        ok &= it != running.end() && it->second.time == static_cast<std::int64_t>(id * 10 + 5);
        recent[id] = it->second;
        ok &= recent.size() <= recent.max_size() && recent.find(id) != recent.end();
        running.erase(id);
      }
      return ok && running.empty() && std::abs(load - 0.5 * static_cast<double>(first + next - 1) * 10.0) < 1e-9 * load;
    }, [](int) {});
}

int round_of_tasks(int cycles)
{
  Work work;
  return report("round", "a graph is prepared for its next round and run", cycles, [&](int) {
      bool ok = true;
      for (const auto & task : work.graph.prepare_tasks(ft::Time::now_ns())) {ok &= task->execute().is_success();}
      return ok && work.right();
    }, [&](int k) {work.slot.offset = 0.25 * (k % 40);});
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc != 3) {return 2;}
  const std::string_view part = argv[1];
  const int cycles = std::atoi(argv[2]);
  return part == "worker" ? worker(cycles) : part == "containers" ? containers(cycles) : part == "round" ? round_of_tasks(cycles) : 2;
}
