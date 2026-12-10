/* librtplus.so: wraps the calls that make real-time code unsafe but that malloc-guard does not count, and records
 * each call made while the calling thread is armed (see include/rtplus/hazards.h). Every wrapper forwards to the
 * next definition (libc), so behavior is unchanged. The test links this library before libc, so calls from the
 * test, libstdc++ and libatomic resolve here. Built without _FORTIFY_SOURCE, whose inline wrappers would clash
 * with these definitions. try_lock and trylock functions are not wrapped: they never wait. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/epoll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#include "rtplus/hazards.h"

#define TLS static __thread __attribute__((tls_model("initial-exec")))

TLS int armed;
TLS int inside; /* set while recording, so calls made by backtrace() are not recorded */
TLS size_t total;
TLS size_t recorded;
TLS struct rtplus_event events[RTPLUS_MAX_EVENTS];

void rtplus_arm(int on) { armed = on; }

void rtplus_reset(void)
{
  total = 0;
  recorded = 0;
}

size_t rtplus_total(void) { return total; }

size_t rtplus_events(const struct rtplus_event ** out)
{
  *out = events;
  return recorded;
}

static unsigned char marks[RTPLUS_MAX_MARKS]; /* process-wide: set from the real-time thread, read at exit */

void rtplus_mark(int site)
{
  if (armed && site >= 0 && site < RTPLUS_MAX_MARKS) {marks[site] = 1;}
}

/* Runs at exit, after the test's report. Written with the raw system call: nothing here may allocate. */
__attribute__((destructor)) static void print_marks(void)
{
  char line[16 + 6 * RTPLUS_MAX_MARKS];
  int n = snprintf(line, sizeof(line), "[rtplus-marks] ");
  int first = 1;
  for (int site = 0; site < RTPLUS_MAX_MARKS; ++site)
  {
    if (marks[site]) {n += snprintf(line + n, sizeof(line) - (size_t)n, first ? "%d" : ",%d", site); first = 0;}
  }
  line[n++] = '\n';
  syscall(SYS_write, 1, line, (size_t)n);
}

static void note(const char * call)
{
  if (!armed || inside) {return;}
  inside = 1;
  ++total;
  if (recorded < RTPLUS_MAX_EVENTS)
  {
    struct rtplus_event * e = &events[recorded++];
    e->call = call;
    e->num_frames = (size_t)backtrace(e->frames, RTPLUS_MAX_FRAMES);
  }
  inside = 0;
}

static void * resolve(const char * name)
{
  void * p = dlsym(RTLD_NEXT, name);
  if (p == NULL)
  {
    static const char msg[] = "librtplus: dlsym(RTLD_NEXT) found no definition to forward to\n";
    syscall(SYS_write, 2, msg, sizeof(msg) - 1);
    abort();
  }
  return p;
}

#define REAL(name) \
  static __typeof__(&name) real; \
  if (real == NULL) {real = (__typeof__(&name))resolve(#name);}

#define HOOK(ret, name, params, args) \
  ret name params \
  { \
    REAL(name) \
    note(#name); \
    return real args; \
  }

/* Fortified variants, which the headers declare only under _FORTIFY_SOURCE. */
int __printf_chk(int flag, const char * format, ...);
int __fprintf_chk(FILE * stream, int flag, const char * format, ...);
int __vprintf_chk(int flag, const char * format, va_list ap);
int __vfprintf_chk(FILE * stream, int flag, const char * format, va_list ap);
ssize_t __read_chk(int fd, void * buf, size_t nbytes, size_t buflen);
ssize_t __pread_chk(int fd, void * buf, size_t nbytes, off_t offset, size_t buflen);
size_t __fread_chk(void * ptr, size_t ptrlen, size_t size, size_t n, FILE * stream);
int __open_2(const char * path, int oflag);
int __openat_2(int fd, const char * path, int oflag);
int __poll_chk(struct pollfd * fds, nfds_t nfds, int timeout, size_t fdslen);
ssize_t __recv_chk(int fd, void * buf, size_t n, size_t buflen, int flags);

/* Memory that malloc-guard does not count. free(NULL) does nothing, so it is not a hazard. */
void free(void * p)
{
  static __typeof__(&free) real;
  static int resolving;
  if (real == NULL)
  {
    if (resolving) {return;} /* dlsym may free while it resolves free itself: leak that one block */
    resolving = 1;
    real = (__typeof__(&free))resolve("free");
    resolving = 0;
  }
  if (p != NULL) {note("free");}
  real(p);
}

HOOK(void *, aligned_alloc, (size_t alignment, size_t size), (alignment, size))
HOOK(void *, memalign, (size_t alignment, size_t size), (alignment, size))
HOOK(void *, valloc, (size_t size), (size))
HOOK(void *, pvalloc, (size_t size), (size))
HOOK(void *, mmap, (void * addr, size_t len, int prot, int flags, int fd, off_t off), (addr, len, prot, flags, fd, off))
HOOK(int, munmap, (void * addr, size_t len), (addr, len))
HOOK(int, brk, (void * addr), (addr))
HOOK(void *, sbrk, (intptr_t increment), (increment))

void * mremap(void * old, size_t old_size, size_t new_size, int flags, ...)
{
  REAL(mremap)
  va_list ap;
  va_start(ap, flags);
  void * new_address = (flags & MREMAP_FIXED) ? va_arg(ap, void *) : NULL;
  va_end(ap);
  note("mremap");
  return real(old, old_size, new_size, flags, new_address);
}

/* Blocking locks and waits. */
HOOK(int, pthread_mutex_lock, (pthread_mutex_t * m), (m))
HOOK(int, pthread_mutex_timedlock, (pthread_mutex_t * m, const struct timespec * t), (m, t))
HOOK(int, pthread_rwlock_rdlock, (pthread_rwlock_t * l), (l))
HOOK(int, pthread_rwlock_wrlock, (pthread_rwlock_t * l), (l))
HOOK(int, pthread_rwlock_timedrdlock, (pthread_rwlock_t * l, const struct timespec * t), (l, t))
HOOK(int, pthread_rwlock_timedwrlock, (pthread_rwlock_t * l, const struct timespec * t), (l, t))
HOOK(int, pthread_spin_lock, (pthread_spinlock_t * l), (l))
HOOK(int, pthread_cond_wait, (pthread_cond_t * c, pthread_mutex_t * m), (c, m))
HOOK(int, pthread_cond_timedwait, (pthread_cond_t * c, pthread_mutex_t * m, const struct timespec * t), (c, m, t))
HOOK(int, pthread_barrier_wait, (pthread_barrier_t * b), (b))
HOOK(int, pthread_join, (pthread_t th, void ** ret), (th, ret))
HOOK(int, pthread_create, (pthread_t * th, const pthread_attr_t * attr, void * (*fn)(void *), void * arg),
     (th, attr, fn, arg))
HOOK(int, sem_wait, (sem_t * s), (s))
HOOK(int, sem_timedwait, (sem_t * s, const struct timespec * t), (s, t))

/* Sleeps and yields. */
HOOK(unsigned int, sleep, (unsigned int seconds), (seconds))
HOOK(int, usleep, (useconds_t usec), (usec))
HOOK(int, nanosleep, (const struct timespec * req, struct timespec * rem), (req, rem))
HOOK(int, clock_nanosleep, (clockid_t clock, int flags, const struct timespec * req, struct timespec * rem),
     (clock, flags, req, rem))
HOOK(int, sched_yield, (void), ())

/* File, console and socket I/O. */
HOOK(ssize_t, read, (int fd, void * buf, size_t n), (fd, buf, n))
HOOK(ssize_t, write, (int fd, const void * buf, size_t n), (fd, buf, n))
HOOK(ssize_t, pread, (int fd, void * buf, size_t n, off_t off), (fd, buf, n, off))
HOOK(ssize_t, pwrite, (int fd, const void * buf, size_t n, off_t off), (fd, buf, n, off))
HOOK(ssize_t, readv, (int fd, const struct iovec * iov, int n), (fd, iov, n))
HOOK(ssize_t, writev, (int fd, const struct iovec * iov, int n), (fd, iov, n))
HOOK(int, close, (int fd), (fd))
HOOK(int, fsync, (int fd), (fd))
HOOK(int, fdatasync, (int fd), (fd))
HOOK(int, poll, (struct pollfd * fds, nfds_t n, int timeout), (fds, n, timeout))
HOOK(int, select, (int n, fd_set * r, fd_set * w, fd_set * e, struct timeval * t), (n, r, w, e, t))
HOOK(int, epoll_wait, (int fd, struct epoll_event * ev, int n, int timeout), (fd, ev, n, timeout))
HOOK(int, socket, (int domain, int type, int protocol), (domain, type, protocol))
HOOK(int, connect, (int fd, __CONST_SOCKADDR_ARG addr, socklen_t len), (fd, addr, len))
HOOK(int, accept, (int fd, __SOCKADDR_ARG addr, socklen_t * restrict len), (fd, addr, len))
HOOK(ssize_t, recv, (int fd, void * buf, size_t n, int flags), (fd, buf, n, flags))
HOOK(ssize_t, recvfrom, (int fd, void * restrict buf, size_t n, int flags, __SOCKADDR_ARG addr,
                         socklen_t * restrict len), (fd, buf, n, flags, addr, len))
HOOK(ssize_t, send, (int fd, const void * buf, size_t n, int flags), (fd, buf, n, flags))
HOOK(ssize_t, sendto, (int fd, const void * buf, size_t n, int flags, __CONST_SOCKADDR_ARG addr, socklen_t len),
     (fd, buf, n, flags, addr, len))
HOOK(FILE *, fopen, (const char * restrict path, const char * restrict mode), (path, mode))
HOOK(int, fclose, (FILE * f), (f))
HOOK(size_t, fread, (void * restrict p, size_t size, size_t n, FILE * restrict f), (p, size, n, f))
HOOK(size_t, fwrite, (const void * restrict p, size_t size, size_t n, FILE * restrict f), (p, size, n, f))
HOOK(int, fflush, (FILE * f), (f))
HOOK(int, fputs, (const char * restrict s, FILE * restrict f), (s, f))
HOOK(int, puts, (const char * s), (s))
HOOK(int, fputc, (int c, FILE * f), (c, f))
HOOK(int, putc, (int c, FILE * f), (c, f))
HOOK(int, putchar, (int c), (c))
HOOK(int, vprintf, (const char * restrict format, va_list ap), (format, ap))
HOOK(int, vfprintf, (FILE * restrict f, const char * restrict format, va_list ap), (f, format, ap))
HOOK(int, __vprintf_chk, (int flag, const char * format, va_list ap), (flag, format, ap))
HOOK(int, __vfprintf_chk, (FILE * f, int flag, const char * format, va_list ap), (f, flag, format, ap))
HOOK(ssize_t, __read_chk, (int fd, void * buf, size_t n, size_t buflen), (fd, buf, n, buflen))
HOOK(ssize_t, __pread_chk, (int fd, void * buf, size_t n, off_t off, size_t buflen), (fd, buf, n, off, buflen))
HOOK(size_t, __fread_chk, (void * p, size_t plen, size_t size, size_t n, FILE * f), (p, plen, size, n, f))
HOOK(int, __open_2, (const char * path, int oflag), (path, oflag))
HOOK(int, __openat_2, (int fd, const char * path, int oflag), (fd, path, oflag))
HOOK(int, __poll_chk, (struct pollfd * fds, nfds_t n, int timeout, size_t fdslen), (fds, n, timeout, fdslen))
HOOK(ssize_t, __recv_chk, (int fd, void * buf, size_t n, size_t buflen, int flags), (fd, buf, n, buflen, flags))

/* Variadic I/O: forwarded through the va_list or explicit-argument form. */
static int needs_mode(int oflag) { return (oflag & O_CREAT) || (oflag & O_TMPFILE) == O_TMPFILE; }

int open(const char * path, int oflag, ...)
{
  REAL(open)
  mode_t mode = 0;
  if (needs_mode(oflag))
  {
    va_list ap;
    va_start(ap, oflag);
    mode = va_arg(ap, mode_t);
    va_end(ap);
  }
  note("open");
  return real(path, oflag, mode);
}

int openat(int fd, const char * path, int oflag, ...)
{
  REAL(openat)
  mode_t mode = 0;
  if (needs_mode(oflag))
  {
    va_list ap;
    va_start(ap, oflag);
    mode = va_arg(ap, mode_t);
    va_end(ap);
  }
  note("openat");
  return real(fd, path, oflag, mode);
}

int ioctl(int fd, unsigned long request, ...)
{
  REAL(ioctl)
  va_list ap;
  va_start(ap, request);
  void * arg = va_arg(ap, void *);
  va_end(ap);
  note("ioctl");
  return real(fd, request, arg);
}

#define VARIADIC_PRINT(ret, name, params, vreal, vargs, last) \
  ret name params \
  { \
    static __typeof__(&vreal) real; \
    if (real == NULL) {real = (__typeof__(&vreal))resolve(#vreal);} \
    note(#name); \
    va_list ap; \
    va_start(ap, last); \
    ret r = real vargs; \
    va_end(ap); \
    return r; \
  }

VARIADIC_PRINT(int, printf, (const char * restrict format, ...), vprintf, (format, ap), format)
VARIADIC_PRINT(int, fprintf, (FILE * restrict f, const char * restrict format, ...), vfprintf, (f, format, ap), format)
VARIADIC_PRINT(int, __printf_chk, (int flag, const char * format, ...), __vprintf_chk, (flag, format, ap), format)
VARIADIC_PRINT(int, __fprintf_chk, (FILE * f, int flag, const char * format, ...), __vfprintf_chk,
               (f, flag, format, ap), format)
