// flash_engine.h: the C interface between the Flash Engine menu bar app (Swift) and the vendored
// llama.cpp server, which runs in-process on its own thread.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    FLASH_ENGINE_STOPPED  = 0,
    FLASH_ENGINE_LOADING  = 1,
    FLASH_ENGINE_READY    = 2, // model loaded, the API answers
    FLASH_ENGINE_STOPPING = 3,
    FLASH_ENGINE_FAILED   = 4, // see error
} flash_engine_state;

typedef struct {
    flash_engine_state state;
    float    load_progress;     // 0..1 while loading
    uint64_t n_gen;             // tokens written since start
    uint64_t n_prompt;          // prompt tokens queued since start
    uint64_t n_requests;        // finished requests since start
    int      n_active;          // requests being worked on
    int      n_prompting;       // of those, still reading their prompt
    double   last_prompt_tps;   // prompt speed of the latest request
    double   last_gen_tps;      // writing speed of the latest finished request
    char     error[256];
} flash_engine_status;

// Starts loading in the background; returns 0, or -1 when the engine is not stopped.
// exact = 1 turns expert top-p off (LLAMA_EXPERT_TOP_P=0); log_path gets the server log (NULL: stderr).
int  flash_engine_start(const char * model_path, int n_ctx, int exact, int port, const char * log_path);
// Asks the engine to stop (also cancels a load in progress); returns at once.
void flash_engine_stop(void);
void flash_engine_get_status(flash_engine_status * out);

#ifdef __cplusplus
}
#endif
