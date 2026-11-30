// Byte-level BPE tokenizer for GLM (vocab + merges exported by glmconvert).
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace glm {

class Tokenizer {
   public:
    // Parses the "tokenizer" blob written by glmconvert.
    void load(const uint8_t* data, size_t n);

    // Special tokens like "[gMASK]" or "<|user|>" written literally in `text` are
    // mapped to their ids; everything else goes through pre-tokenize + BPE.
    std::vector<int> encode(const std::string& text) const;
    const std::string& token_bytes(int id) const { return vocab_[id]; }
    int id_of(const std::string& special) const;
    int vocab_size() const { return (int)vocab_.size(); }

    // Splits text into pre-tokens following GLM's regex (approximate Unicode classes).
    std::vector<std::string> pretokenize(const std::string& text) const;

   private:
    void bpe(const std::string& piece, std::vector<int>& out) const;

    std::vector<std::string> vocab_;
    std::unordered_map<std::string, int> special_;
    std::unordered_map<uint64_t, std::pair<int, int>> merges_;  // (a,b) -> (rank, merged id)
    int byte_id_[256] = {};
    int max_digits_ = 3;  // \p{N}{1,3} for GLM, \p{N} for Qwen
};

}  // namespace glm
