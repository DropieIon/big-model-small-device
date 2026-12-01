// .glms ("GLM stream") file format shared by the converter and the engine.
//
//   [header 4 KiB] [group][group]...[group] [directory]
//
// A *group* is a contiguous, 4 KiB-aligned byte range that the engine reads
// from flash with one pread(). Groups are the streaming unit: one per KDA/MLA
// attention head, one per expert, one per layer's "common" tensors, etc.
// Each group holds several tensors at known relative offsets.
#pragma once
#include <cstdint>
#include <cstddef>

namespace glm {

static constexpr char kMagic[8] = {'G', 'L', 'M', 'S', '0', '0', '0', '1'};
static constexpr uint64_t kAlign = 4096;
static constexpr int QK = 32;  // quant block size

enum class DType : uint32_t { F32 = 0, BF16 = 1, Q8_0 = 2, Q4_0 = 3, RAW = 4 /* opaque bytes, cols = nbytes */, Q1_0 = 5, Q3K = 6,
                              BIN1 = 7 /* book 17.36: +-1 signs, 32 per uint32 word, lsb first, bit 1 = -1 */,
                              BIN1T = 8 /* BIN1 interleaved for table lookups: see bin1t_bytes */ };
static constexpr int QK3K = 256;  // Q3K super-block

#pragma pack(push, 1)
struct BlockQ8 {  // 34 bytes / 32 weights
    uint16_t d;   // fp16 scale
    int8_t qs[QK];
};
struct BlockQ4 {  // 18 bytes / 32 weights; qs[j] lo nibble = w[j], hi = w[j+16]
    uint16_t d;
    uint8_t qs[QK / 2];
};
struct BlockQ1 {  // 6 bytes / 32 weights = 1.5 bits/weight; w[j] = bit j ? +d : -d
    uint16_t d;   // fp16 scale = mean |w| of the block (L2-optimal for sign quantization)
    uint8_t qs[QK / 8];
};
// 3-bit k-quant style (book 17.25): 114 bytes / 256 weights = 3.5625 bits per weight.
// Value j of 32-weight group s (0..7): lo2 = ql[8s + j%8] >> (2*(j/8)) & 3,
// hi = qh[4s + j/8] >> (j%8) & 1, q = (lo2 | hi << 2) - 4 in -4..3,
// w = fp16(d) * sc[2s + j/16] * q (sc: 6-bit signed scales, -32..31).
struct BlockQ3K {
    uint16_t d;
    int8_t sc[16];
    uint8_t ql[64];
    uint8_t qh[32];
};
struct FileHeader {
    char magic[8];
    uint64_t dir_offset;
    uint64_t dir_size;
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8) == 34, "BlockQ8 layout");
static_assert(sizeof(BlockQ4) == 18, "BlockQ4 layout");
static_assert(sizeof(BlockQ1) == 6, "BlockQ1 layout");
static_assert(sizeof(BlockQ3K) == 114, "BlockQ3K layout");

inline size_t row_bytes(DType t, size_t cols) {
    switch (t) {
        case DType::F32: return cols * 4;
        case DType::BF16: return cols * 2;
        case DType::Q8_0: return cols / QK * sizeof(BlockQ8);
        case DType::Q4_0: return cols / QK * sizeof(BlockQ4);
        case DType::RAW: return cols;
        case DType::Q1_0: return cols / QK * sizeof(BlockQ1);
        case DType::Q3K: return cols / QK3K * sizeof(BlockQ3K);
        case DType::BIN1: return (cols + 31) / 32 * 4;
        case DType::BIN1T: return (cols + 31) / 32 * 4;  // rows are stored padded to a multiple of 16
    }
    return 0;
}

}  // namespace glm
