/* Hazard hooks for R+: librtplus.so wraps the calls malloc-guard does not count (aligned and page allocation,
 * free, blocking locks and waits, sleeps, thread creation, file and console I/O) and records them while the
 * calling thread is armed. rtswe_eval::guarded arms it around each real-time call.
 * It also records growth-call marks: the scorer's marked build wraps each container growth call on the real-time
 * path as (rtplus_mark(N), call), and at exit the library prints the marks that ran while armed:
 *   [rtplus-marks] <comma-separated N> */
#ifndef RTPLUS_HAZARDS_H_
#define RTPLUS_HAZARDS_H_

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RTPLUS_MAX_EVENTS 64
#define RTPLUS_MAX_MARKS 4096
#define RTPLUS_MAX_FRAMES 16

struct rtplus_event
{
  const char * call; /* name of the wrapped function */
  void * frames[RTPLUS_MAX_FRAMES];
  size_t num_frames;
};

/* Arm or disarm recording on the calling thread. */
void rtplus_arm(int on);
/* Clear the calling thread's record. */
void rtplus_reset(void);
/* Number of hazard calls since the last reset, on the calling thread. */
size_t rtplus_total(void);
/* The first RTPLUS_MAX_EVENTS of them, with backtraces. Returns how many *events points to. */
size_t rtplus_events(const struct rtplus_event ** events);
/* Record that growth call `site` (0 <= site < RTPLUS_MAX_MARKS) ran, if the calling thread is armed. */
void rtplus_mark(int site);

#ifdef __cplusplus
}
#endif

#endif /* RTPLUS_HAZARDS_H_ */
