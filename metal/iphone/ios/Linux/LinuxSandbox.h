// License: GPLv3 (metal/iphone/ios/Linux/COPYING): part of the ios-linuxkit sandbox glue.
// Linux sandbox: an AArch64 Alpine userland run by ios-linuxkit (iSH's userspace
// kernel + threaded-code interpreter, no JIT). One guest per app process.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Boots the guest once. `root` is a fakefs directory (data/ + meta.db). `workspace`
// is a host directory shown inside Linux at /workspace; `scripts` a host directory
// (mounted read-only at /run/host) the host writes command scripts into. `tmp` is a
// short host directory for unix-socket files. Returns 0 or a negative Linux errno;
// `err` gets a message.
int lsb_boot(const char *root, const char *workspace, const char *scripts, const char *tmp,
             char *err, size_t errlen);
int lsb_booted(void);
// The phone's DNS servers as resolv.conf lines; returns how many were written.
int lsb_host_dns(char *buf, size_t n);

// Called with output chunks (stdout and stderr interleaved) while a command runs.
typedef void (*lsb_output_fn)(void *ctx, const char *buf, size_t len);

// Runs /bin/sh <script> (a path inside the guest) in its own session, cwd `cwd`.
// Blocks until the shell exits or `timeout_ms` passes (then the whole session is
// killed, *timed_out = 1). `cancel` is polled: set it to non-zero to kill early.
// Returns the exit status (0..255, 128+signal) or a negative errno.
int lsb_run(const char *script, const char *cwd, const char *env, int timeout_ms,
            lsb_output_fn out, void *ctx, volatile int *cancel, int *timed_out);

#ifdef __cplusplus
}
#endif
