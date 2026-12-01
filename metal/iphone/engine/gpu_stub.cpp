// gpu.h on platforms without Metal: never handles anything.
#if !defined(__APPLE__)
#include "gpu.h"
namespace glm {
namespace gpu {
bool enabled = false;
bool mps_matmul = false;
bool mps_ok() { return false; }
bool tensor_matmul = false;
bool tensor_ok() { return false; }
void set_tile_for_test(int) {}
int tile_variant() { return -1; }
std::string tile_report() { return {}; }
std::string tile_bench() { return "gpu tiles: no GPU\n"; }
void trim() {}
void* host_alloc(size_t) { return nullptr; }
bool host_free(void*) { return false; }
size_t host_min_bytes() { return (size_t)-1; }
int min_tokens = 16;
size_t max_weight_bytes = 0;
bool init() { return false; }
bool available() { return false; }
bool matmul(const Mat&, const float*, int, float*, bool) { return false; }
int matmul_batch(const MatJob*, int, bool) { return 0; }
int matmul_batch_start(const MatJob*, int, bool) { return 0; }
bool matmul_batch_wait(int) { return false; }
bool attention(const float*, int, int, const uint16_t*, int, int, int, int, float, float*) { return false; }
Stats stats() { return {}; }
}  // namespace gpu
}  // namespace glm
#endif
