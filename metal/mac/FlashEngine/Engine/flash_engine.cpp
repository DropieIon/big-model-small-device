// flash_engine.cpp: runs the vendored llama.cpp server (tools/server) inside the Flash Engine app.
// Same settings as the command-line llama-server we measured best: dense layers on the GPU, experts on the CPU, 9 threads,
// --poll 0, -b/-ub 8192, one slot, OpenAI API on 127.0.0.1.
#include "flash_engine.h"

#include "arg.h"
#include "common.h"
#include "flash-stats.h"
#include "llama.h"
#include "log.h"
#include "server-stream.h"

#include <atomic>
#include <chrono>
#include <clocale>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// from tools/server/server.cpp
int  llama_server(common_params & params, int argc, char ** argv);
void llama_server_terminate();

namespace {

std::atomic<int>   g_state{FLASH_ENGINE_STOPPED};
std::atomic<bool>  g_stop{false};
std::mutex         g_mu;     // guards g_error and starting/stopping
std::string        g_error;
std::once_flag     g_init_once;

void set_error(const std::string & e) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_error = e;
}

void run(std::vector<std::string> args) {
    std::vector<char *> argv;
    for (auto & a : args) {
        argv.push_back(a.data());
    }
    argv.push_back(nullptr);
    const int argc = (int) args.size();

    common_params params;
    if (!common_params_parse(argc, argv.data(), params, LLAMA_EXAMPLE_SERVER)) {
        set_error("bad server arguments");
        g_state.store(FLASH_ENGINE_FAILED);
        return;
    }

    // the session GC is stopped by the server's clean-up, so it is started again on every run
    server_stream_session_manager_start();
    llama_backend_init();
    llama_numa_init(params.numa);

    const int rc = llama_server(params, argc, argv.data());
    common_log_flush(common_log_main());

    if (rc != 0 && !g_stop.load()) {
        set_error("the server stopped with an error (see the log)");
        g_state.store(FLASH_ENGINE_FAILED);
    } else {
        g_state.store(FLASH_ENGINE_STOPPED);
    }
}

// READY once the server set its ready flag (model loaded, context made, HTTP answering)
void watch_ready() {
    while (g_state.load() == FLASH_ENGINE_LOADING && !g_stop.load()) {
        if (g_flash_stats.ready.load()) {
            g_state.store(FLASH_ENGINE_READY);
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

} // namespace

extern "C" int flash_engine_start(const char * model_path, int n_ctx, int exact, int port, const char * log_path) {
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const int s = g_state.load();
        if (s != FLASH_ENGINE_STOPPED && s != FLASH_ENGINE_FAILED) {
            return -1;
        }
        g_error.clear();
    }

    std::call_once(g_init_once, [&] {
        std::setlocale(LC_NUMERIC, "C");
        signal(SIGPIPE, SIG_IGN);
        common_init();
    });
    // reopened on every start: the app moves the previous log aside first
    if (log_path && *log_path) {
        common_log_set_file(common_log_main(), log_path);
    }

    // read per graph build (src/llama-graph.cpp), so it applies to this run
    if (exact) {
        setenv("LLAMA_EXPERT_TOP_P", "0", 1);
    } else {
        unsetenv("LLAMA_EXPERT_TOP_P");
    }

    g_flash_stats.n_gen.store(0);
    g_flash_stats.n_prompt.store(0);
    g_flash_stats.n_requests.store(0);
    g_flash_stats.n_active.store(0);
    g_flash_stats.n_prompting.store(0);
    g_flash_stats.ready.store(false);
    g_flash_stats.last_prompt_tps.store(0.0);
    g_flash_stats.last_gen_tps.store(0.0);

    g_stop.store(false);
    g_flash_stats.cancel_load.store(false);
    g_flash_stats.load_progress.store(0.0f);
    g_state.store(FLASH_ENGINE_LOADING);

    std::vector<std::string> args = {
        "flash-engine", "-m", model_path, "--alias", "deepseek-v4.1-flash",
        "--host", "127.0.0.1", "--port", std::to_string(port),
        "-ngl", "99", "--cpu-moe", "-t", "9", "--poll", "0",
        "-c", std::to_string(n_ctx), "-np", "1", "-b", "8192", "-ub", "8192",
        "--jinja", "--reasoning-format", "deepseek",
    };
    std::thread(run, std::move(args)).detach();
    std::thread(watch_ready).detach();
    return 0;
}

extern "C" void flash_engine_stop(void) {
    const int s = g_state.load();
    if (s != FLASH_ENGINE_LOADING && s != FLASH_ENGINE_READY) {
        return;
    }
    g_stop.store(true);
    g_flash_stats.cancel_load.store(true); // the server's load progress callback gives up (tools/server/server-context.cpp)
    g_state.store(FLASH_ENGINE_STOPPING);
    // the server installs its stop handler only after the model loaded, so keep asking until it is gone
    std::thread([] {
        while (g_state.load() == FLASH_ENGINE_STOPPING) {
            llama_server_terminate();
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    }).detach();
}

extern "C" void flash_engine_get_status(flash_engine_status * out) {
    std::memset(out, 0, sizeof(*out));
    out->state           = (flash_engine_state) g_state.load();
    out->load_progress   = g_flash_stats.load_progress.load();
    out->n_gen           = g_flash_stats.n_gen.load();
    out->n_prompt        = g_flash_stats.n_prompt.load();
    out->n_requests      = g_flash_stats.n_requests.load();
    out->n_active        = g_flash_stats.n_active.load();
    out->n_prompting     = g_flash_stats.n_prompting.load();
    out->last_prompt_tps = g_flash_stats.last_prompt_tps.load();
    out->last_gen_tps    = g_flash_stats.last_gen_tps.load();
    std::lock_guard<std::mutex> lock(g_mu);
    std::snprintf(out->error, sizeof(out->error), "%s", g_error.c_str());
}
