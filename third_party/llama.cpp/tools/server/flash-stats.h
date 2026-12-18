#pragma once
// Live counters for the Flash Engine menu bar app (mac/FlashEngine), which runs this server in-process.
// Written by the server loop, read by the app's stats timer; plain atomics, no locks.
#include <atomic>
#include <cstdint>

struct flash_server_stats {
    std::atomic<uint64_t> n_gen{0};              // tokens written, all requests since start
    std::atomic<uint64_t> n_prompt{0};           // prompt tokens queued for processing, all requests
    std::atomic<int>      n_active{0};           // slots working on a request
    std::atomic<int>      n_prompting{0};        // of those, slots still reading their prompt
    std::atomic<double>   last_prompt_tps{0.0};  // prompt speed of the latest request
    std::atomic<double>   last_gen_tps{0.0};     // writing speed of the latest finished request
    std::atomic<uint64_t> n_requests{0};         // finished requests
    std::atomic<bool>     ready{false};          // model loaded and the API answers
    std::atomic<float>    load_progress{0.0f};   // model load, 0..1
    std::atomic<bool>     cancel_load{false};    // set by the app's Stop: the load gives up at the next tensor
};

extern flash_server_stats g_flash_stats;
