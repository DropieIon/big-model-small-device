// Mac-side check of sandbox.c: boot Alpine, run commands, workspace mount, timeouts.
// usage: sandbox_test <fakefs root> <workspace dir> <scripts dir>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../LinuxSandbox.h"

static void sink(void *ctx, const char *b, size_t n) {
    char **s = ctx;
    size_t old = *s ? strlen(*s) : 0;
    *s = realloc(*s, old + n + 1);
    memcpy(*s + old, b, n);
    (*s)[old + n] = 0;
}

static int fails = 0;
static int run(const char *scripts, const char *body, int timeout, const char *expect, int want_code) {
    static int n = 0;
    char host[1024], guest[256];
    snprintf(guest, sizeof guest, "/run/host/t%d.sh", n);
    snprintf(host, sizeof host, "%s/t%d.sh", scripts, n++);
    FILE *f = fopen(host, "w"); fputs(body, f); fclose(f);
    char *out = NULL;
    int to = 0;
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    int code = lsb_run(guest, "/workspace", "AGENT=1\0", timeout, sink, &out, NULL, &to);
    clock_gettime(CLOCK_MONOTONIC, &b);
    double ms = (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6;
    int ok = (!expect || (out && strstr(out, expect))) && (want_code < 0 || code == want_code);
    if (!ok) fails++;
    printf("%s [%5.0f ms] code=%d timeout=%d  %s\n    -> %s\n", ok ? "PASS" : "FAIL", ms, code, to, body, out ? out : "");
    free(out);
    return code;
}

int main(int argc, char **argv) {
    char err[256] = "";
    int e = lsb_boot(argv[1], argv[2], argv[3], "/tmp", err, sizeof err);
    printf("boot: %d %s\n", e, err);
    if (e) return 1;
    run(argv[3], "cat /etc/alpine-release; uname -m; echo $AGENT; pwd", 10000, "aarch64", 0);
    run(argv[3], "ls /workspace", 10000, "hello.txt", 0);
    run(argv[3], "cat hello.txt && echo made-in-linux > out.txt && mkdir -p sub/dir && echo x > sub/dir/y", 10000, "from the host", 0);
    run(argv[3], "echo to-stderr >&2; exit 3", 10000, "to-stderr", 3);
    run(argv[3], "sleep 30", 1500, NULL, 137);
    run(argv[3], "(sleep 20 &) ; echo bg-started", 10000, "bg-started", 0);
    run(argv[3], "seq 1 200000 | tail -1", 20000, "200000", 0);
    run(argv[3], "ps -o pid,stat,comm 2>/dev/null || ps", 10000, NULL, 0);
    for (int i = 0; i < 40; i++) {
        char *o = NULL; int to;
        lsb_run("/run/host/t0.sh", "/workspace", NULL, 5000, sink, &o, NULL, &to); free(o);
    }
    run(argv[3], "ps | wc -l; ps | grep -c defunct || true", 10000, NULL, 0);
    printf("%s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails != 0;
}
