// License: GPLv3 (metal/iphone/ios/Linux/COPYING): built against and linked with ios-linuxkit (GPLv3).
// Host side of the Linux sandbox (see LinuxSandbox.h). Compiled against the
// ios-linuxkit sources with the same flags as libish.
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include <netdb.h>
#include <resolv.h>
#include <arpa/inet.h>

#include "LinuxSandbox.h"
#include "fs/dev.h"
#include "fs/devices.h"
#include "fs/fd.h"
#include "fs/path.h"
#include "fs/real.h"
#include "fs/sock.h"
#include "kernel/calls.h"
#include "kernel/fs.h"
#include "kernel/init.h"
#include "kernel/signal.h"
#include "kernel/task.h"

int fakefs_bind_mount(const char *linux_path, const char *host_path, bool read_only);

static pthread_mutex_t g_spawn = PTHREAD_MUTEX_INITIALIZER;  // one host thread in the kernel at a time
static pthread_mutex_t g_exit_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_exit_cv = PTHREAD_COND_INITIALIZER;
static int g_booted = 0;

// Exit codes of the sessions we started, keyed by pid (a handful run at once).
#define MAX_JOBS 32
static struct { int pid, done, code; } g_jobs[MAX_JOBS];

static const char kEnv[] =
    "HOME=/root\0"
    "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\0"
    "TERM=dumb\0"
    "LANG=C.UTF-8\0"
    "PAGER=cat\0"
    "PYTHONMALLOC=malloc\0"
    "PYTHONDONTWRITEBYTECODE=1\0"
    "PYTHONUNBUFFERED=1\0";

// Called by the kernel (with pids_lock held) when a process exits.
static void on_exit_hook(struct task *task, int code) {
    pthread_mutex_lock(&g_exit_mu);
    for (int i = 0; i < MAX_JOBS; i++)
        if (g_jobs[i].pid == task->pid && !g_jobs[i].done) {
            g_jobs[i].done = 1;
            g_jobs[i].code = code;
            pthread_cond_broadcast(&g_exit_cv);
        }
    pthread_mutex_unlock(&g_exit_mu);
}

static void set_err(char *err, size_t n, const char *what, int code) {
    if (err && n) snprintf(err, n, "%s failed (%d)", what, code);
}

// argv/envp for do_execve: NUL-separated strings, terminated by an extra NUL.
static size_t pack(char *dst, size_t cap, const char *const *items, size_t n) {
    size_t p = 0;
    for (size_t i = 0; i < n; i++) {
        size_t l = strlen(items[i]) + 1;
        if (p + l + 1 > cap) return 0;
        memcpy(dst + p, items[i], l);
        p += l;
    }
    dst[p] = 0;
    return p;
}

int lsb_booted(void) { return g_booted; }

int lsb_host_dns(char *buf, size_t n) {
    if (!n) return 0;
    buf[0] = 0;
    struct __res_state res;
    if (res_ninit(&res) != 0) return 0;
    union res_sockaddr_union servers[8];
    int count = res_getservers(&res, servers, 8), written = 0;
    size_t used = 0;
    for (int i = 0; i < count; i++) {
        char host[NI_MAXHOST];
        const struct sockaddr *sa = (const struct sockaddr *)&servers[i];
        if (sa->sa_len == 0 || getnameinfo(sa, sa->sa_len, host, sizeof host, NULL, 0, NI_NUMERICHOST) != 0) continue;
        int k = snprintf(buf + used, n - used, "nameserver %s\n", host);
        if (k < 0 || (size_t)k >= n - used) break;
        used += (size_t)k;
        written++;
    }
    res_ndestroy(&res);
    return written;
}

int lsb_boot(const char *root, const char *workspace, const char *scripts, const char *tmp,
             char *err, size_t errlen) {
    pthread_mutex_lock(&g_spawn);
    if (g_booted) { pthread_mutex_unlock(&g_spawn); return 0; }
    int e;
    char data[4096];
    snprintf(data, sizeof data, "%s/data", root);
    if ((e = mount_root(&fakefs, data)) < 0) { set_err(err, errlen, "mount_root", e); goto out; }
    if ((e = become_first_process()) < 0) { set_err(err, errlen, "become_first_process", e); goto out; }

    generic_mknodat(AT_PWD, "/dev/null", S_IFCHR | 0666, dev_make(MEM_MAJOR, DEV_NULL_MINOR));
    generic_mknodat(AT_PWD, "/dev/zero", S_IFCHR | 0666, dev_make(MEM_MAJOR, DEV_ZERO_MINOR));
    generic_mknodat(AT_PWD, "/dev/full", S_IFCHR | 0666, dev_make(MEM_MAJOR, DEV_FULL_MINOR));
    generic_mknodat(AT_PWD, "/dev/random", S_IFCHR | 0666, dev_make(MEM_MAJOR, DEV_RANDOM_MINOR));
    generic_mknodat(AT_PWD, "/dev/urandom", S_IFCHR | 0666, dev_make(MEM_MAJOR, DEV_URANDOM_MINOR));
    generic_mknodat(AT_PWD, "/dev/tty", S_IFCHR | 0666, dev_make(TTY_ALTERNATE_MAJOR, DEV_TTY_MINOR));
    generic_mknodat(AT_PWD, "/dev/ptmx", S_IFCHR | 0666, dev_make(TTY_ALTERNATE_MAJOR, DEV_PTMX_MINOR));
    generic_mkdirat(AT_PWD, "/dev/pts", 0755);
    generic_mkdirat(AT_PWD, "/workspace", 0755);
    generic_mkdirat(AT_PWD, "/run", 0755);
    generic_mkdirat(AT_PWD, "/run/host", 0555);
    generic_setattrat(AT_PWD, "/", (struct attr){.type = attr_mode, .mode = 0755}, false);
    do_mount(&procfs, "proc", "/proc", "", 0);
    do_mount(&devptsfs, "devpts", "/dev/pts", "", 0);
    if ((e = fakefs_bind_mount("/workspace", workspace, false)) < 0) { set_err(err, errlen, "mount /workspace", e); goto out; }
    if ((e = fakefs_bind_mount("/run/host", scripts, true)) < 0) { set_err(err, errlen, "mount /run/host", e); goto out; }

    static char sock_prefix[1024];
    snprintf(sock_prefix, sizeof sock_prefix, "%s/s", tmp);
    sock_tmp_prefix = sock_prefix;
    exit_hook = on_exit_hook;

    // pid 1: a shell that never exits. While it waits for `sleep`, ash reaps every
    // child (waitpid(-1)), so finished sessions reparented to it don't linger.
    if ((e = create_stdio("/dev/null", MEM_MAJOR, DEV_NULL_MINOR)) < 0) { set_err(err, errlen, "stdio", e); goto out; }
    const char *argv[] = {"/bin/sh", "-c", "trap '' HUP INT TERM; while :; do sleep 3600; done"};
    char a[512];
    pack(a, sizeof a, argv, 3);
    if ((e = do_execve("/bin/sh", 3, a, kEnv)) < 0) { set_err(err, errlen, "exec init", e); goto out; }
    if ((e = task_start(current)) < 0) { set_err(err, errlen, "start init", e); goto out; }
    current = NULL;
    g_booted = 1;
    e = 0;
out:
    pthread_mutex_unlock(&g_spawn);
    return e;
}

// A guest fd that writes to a host pipe.
static struct fd *host_fd(int real, mode_t_ mode) {
    struct fd *fd = adhoc_fd_create(&realfs_fdops);
    if (!fd) return NULL;
    fd->real_fd = real;
    fd->dir = NULL;
    fd->stat.mode = mode;
    return fd;
}

static int install_stdio(int out_w) {
    struct fd *in = generic_open("/dev/null", O_RDONLY_, 0);
    if (IS_ERR(in)) return (int)PTR_ERR(in);
    // The guest gets its own copies of the pipe's write end (the caller closes out_w).
    struct fd *o = host_fd(fcntl(out_w, F_DUPFD_CLOEXEC, 0), S_IFIFO | 0600);
    struct fd *e2 = host_fd(fcntl(out_w, F_DUPFD_CLOEXEC, 0), S_IFIFO | 0600);
    if (!o || !e2) return _ENOMEM;
    struct fd *fds[3] = {in, o, e2};
    for (int i = 0; i < 3; i++) {
        current->files->files[i] = fds[i];
        current->files->generation[i]++;
    }
    return 0;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

int lsb_run(const char *script, const char *cwd, const char *env, int timeout_ms,
            lsb_output_fn out, void *ctx, volatile int *cancel, int *timed_out) {
    if (timed_out) *timed_out = 0;
    if (!g_booted) return _EINVAL;
    int p[2];
    if (pipe(p) < 0) return _EIO;
    fcntl(p[0], F_SETFD, FD_CLOEXEC);
    fcntl(p[1], F_SETFD, FD_CLOEXEC);

    int slot = -1, pid = 0, e = 0;
    pthread_mutex_lock(&g_spawn);
    if ((e = become_new_init_child()) < 0) goto spawn_out;
    if ((e = install_stdio(p[1])) < 0) goto spawn_fail;
    task_setsid(current);  // own session + process group, so a timeout kills everything it started
    {
        struct fd *wd = generic_open(cwd && *cwd ? cwd : "/workspace", O_RDONLY_, 0);
        if (!IS_ERR(wd)) fs_chdir(current->fs, wd);
    }
    {
        const char *argv[] = {"sh", script};
        char a[4096];
        if (!pack(a, sizeof a, argv, 2)) { e = _E2BIG; goto spawn_fail; }
        char envbuf[8192];
        size_t n = sizeof kEnv - 1;  // drop the literal's own trailing NUL; keep the list's
        memcpy(envbuf, kEnv, n);
        if (env) {
            for (const char *s = env; *s; s += strlen(s) + 1) {
                size_t l = strlen(s) + 1;
                if (n + l + 1 >= sizeof envbuf) break;
                memcpy(envbuf + n, s, l);
                n += l;
            }
        }
        envbuf[n] = 0;
        if ((e = do_execve("/bin/sh", 2, a, envbuf)) < 0) goto spawn_fail;
    }
    pid = current->pid;
    pthread_mutex_lock(&g_exit_mu);
    for (int i = 0; i < MAX_JOBS; i++)
        if (g_jobs[i].pid == 0) { slot = i; g_jobs[i].pid = pid; g_jobs[i].done = 0; break; }
    pthread_mutex_unlock(&g_exit_mu);
    if (slot < 0) { e = _EAGAIN; goto spawn_fail; }
    if ((e = task_start(current)) < 0) {
        pthread_mutex_lock(&g_exit_mu);
        g_jobs[slot].pid = 0;
        pthread_mutex_unlock(&g_exit_mu);
        slot = -1;
        goto spawn_fail;
    }
    current = NULL;
    goto spawn_out;
spawn_fail:
    task_discard_unstarted(current);
    current = NULL;
spawn_out:
    pthread_mutex_unlock(&g_spawn);
    close(p[1]);  // the guest holds its own copies
    if (e < 0) { close(p[0]); return e; }

    // Pump output until the shell exits and the pipe drains (or a deadline).
    const double t0 = now_ms();
    double exited_at = 0;
    int killed = 0, code = 0;
    char buf[16384];
    for (;;) {
        struct pollfd pf = {.fd = p[0], .events = POLLIN};
        int r = poll(&pf, 1, 100);
        if (r > 0) {
            ssize_t k = read(p[0], buf, sizeof buf);
            if (k > 0) { if (out) out(ctx, buf, (size_t)k); continue; }
            if (k == 0) break;  // every writer is gone
        }
        pthread_mutex_lock(&g_exit_mu);
        const int done = g_jobs[slot].done;
        code = g_jobs[slot].code;
        pthread_mutex_unlock(&g_exit_mu);
        const double t = now_ms();
        if (done && !exited_at) exited_at = t;
        // Background children may keep the pipe open: stop reading shortly after the shell exits.
        if (exited_at && t - exited_at > 300) break;
        if (!killed && ((timeout_ms > 0 && t - t0 > timeout_ms) || (cancel && *cancel))) {
            struct siginfo_ info = {.code = SI_KERNEL_};
            send_group_signal(pid, SIGKILL_, info);
            killed = 1;
            if (timed_out) *timed_out = !(cancel && *cancel);
        }
        if (killed && t - t0 > (timeout_ms > 0 ? timeout_ms : 0) + 5000) break;  // give up waiting
    }
    close(p[0]);
    pthread_mutex_lock(&g_exit_mu);
    while (!g_jobs[slot].done) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += 2;
        if (pthread_cond_timedwait(&g_exit_cv, &g_exit_mu, &ts) == ETIMEDOUT) break;
    }
    code = g_jobs[slot].code;
    const int done = g_jobs[slot].done;
    g_jobs[slot].pid = 0;
    pthread_mutex_unlock(&g_exit_mu);
    if (!done) return _ETIMEDOUT;
    // Linux wait status: exit code in bits 8..15, terminating signal in the low 7 bits.
    return (code & 0x7f) ? 128 + (code & 0x7f) : (code >> 8) & 0xff;
}
