#include "tokenizer.h"

#include <cstring>
#include <stdexcept>

namespace glm {

namespace {
struct Rd {
    const uint8_t *p, *e;
    uint32_t u32() {
        if (p + 4 > e) throw std::runtime_error("tokenizer blob truncated");
        uint32_t v;
        std::memcpy(&v, p, 4);
        p += 4;
        return v;
    }
    std::string bytes(uint32_t n) {
        if (p + n > e) throw std::runtime_error("tokenizer blob truncated");
        std::string s((const char*)p, n);
        p += n;
        return s;
    }
};

// --- tiny UTF-8 + Unicode class helpers (approximation of \p{L}, \p{N}, \s)
std::vector<uint32_t> decode_utf8(const std::string& s, std::vector<size_t>& offs) {
    std::vector<uint32_t> cps;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = s[i];
        int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        if (i + n > s.size()) n = 1;
        uint32_t cp = n == 1 ? c : c & (0x7f >> n);
        for (int k = 1; k < n; k++) cp = (cp << 6) | (s[i + k] & 0x3f);
        offs.push_back(i);
        cps.push_back(cp);
        i += n;
    }
    offs.push_back(s.size());
    return cps;
}
bool is_space(uint32_t c) {
    return c == ' ' || (c >= 9 && c <= 13) || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
bool is_num(uint32_t c) {
    return (c >= '0' && c <= '9') || (c >= 0x660 && c <= 0x669) || (c >= 0xFF10 && c <= 0xFF19) || c == 0xB2 ||
           c == 0xB3 || c == 0xB9 || (c >= 0xBC && c <= 0xBE);
}
bool is_letter(uint32_t c) {
    if (c < 0x80) return (c | 32) >= 'a' && (c | 32) <= 'z';
    if (is_space(c) || is_num(c)) return false;
    if (c <= 0xBF) return c == 0xAA || c == 0xB5 || c == 0xBA;  // Latin-1 punctuation/symbols
    if (c == 0xD7 || c == 0xF7) return false;
    if (c >= 0x2000 && c <= 0x2BFF) return false;   // punctuation, symbols, arrows, math
    if (c >= 0x3000 && c <= 0x303F) return false;   // CJK punctuation
    if (c >= 0xFE30 && c <= 0xFE4F) return false;
    if (c >= 0xFF00 && c <= 0xFF20) return false;   // fullwidth punctuation
    if (c >= 0xFF3B && c <= 0xFF40) return false;
    if (c >= 0xFF5B && c <= 0xFF65) return false;
    if (c >= 0x1F000) return false;                 // emoji & pictographs
    if (c >= 0xE000 && c <= 0xF8FF) return false;   // private use
    return true;
}
bool is_nl(uint32_t c) { return c == '\r' || c == '\n'; }
}  // namespace

void Tokenizer::load(const uint8_t* data, size_t n) {
    Rd r{data, data + n};
    uint32_t nv = r.u32();
    vocab_.resize(nv);
    for (uint32_t i = 0; i < nv; i++) vocab_[i] = r.bytes(r.u32());
    uint32_t nm = r.u32();
    merges_.reserve(nm * 2);
    for (uint32_t i = 0; i < nm; i++) {
        uint32_t a = r.u32(), b = r.u32(), m = r.u32();
        merges_.emplace(((uint64_t)a << 32) | b, std::make_pair((int)i, (int)m));
    }
    uint32_t ns = r.u32();
    for (uint32_t i = 0; i < ns; i++) {
        uint32_t id = r.u32();
        special_.emplace(vocab_[id], (int)id);
    }
    if (r.e - r.p >= 4) max_digits_ = (int)r.u32();  // optional trailer (newer converters)
    for (int b = 0; b < 256; b++) byte_id_[b] = -1;
    for (uint32_t i = 0; i < nv; i++)
        if (vocab_[i].size() == 1 && !special_.count(vocab_[i]) && byte_id_[(uint8_t)vocab_[i][0]] < 0)
            byte_id_[(uint8_t)vocab_[i][0]] = (int)i;
}

int Tokenizer::id_of(const std::string& s) const {
    auto it = special_.find(s);
    return it == special_.end() ? -1 : it->second;
}

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    std::vector<size_t> off;
    std::vector<uint32_t> c = decode_utf8(text, off);
    const size_t n = c.size();
    std::vector<std::string> out;
    size_t i = 0;
    auto letters_from = [&](size_t j) { size_t k = j; while (k < n && is_letter(c[k])) k++; return k - j; };
    auto symbol = [&](uint32_t x) { return !is_space(x) && !is_letter(x) && !is_num(x); };
    while (i < n) {
        size_t len = 0;
        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c[i] == '\'' && i + 1 < n) {
            uint32_t a = c[i + 1] | 32, b = i + 2 < n ? (c[i + 2] | 32) : 0;
            if (a == 's' || a == 't' || a == 'm' || a == 'd') len = 2;
            else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) len = 3;
        }
        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (!len) {
            if (!is_nl(c[i]) && !is_letter(c[i]) && !is_num(c[i]) && i + 1 < n && is_letter(c[i + 1]))
                len = 1 + letters_from(i + 1);
            else if (is_letter(c[i])) len = letters_from(i);
        }
        // 3. \p{N}{1,max_digits}
        if (!len && is_num(c[i])) { len = 1; while ((int)len < max_digits_ && i + len < n && is_num(c[i + len])) len++; }
        // 4. ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        if (!len) {
            size_t j = i + (c[i] == ' ' ? 1 : 0);
            if (j < n && symbol(c[j])) {
                while (j < n && symbol(c[j])) j++;
                while (j < n && is_nl(c[j])) j++;
                len = j - i;
            }
        }
        if (!len && is_space(c[i])) {
            size_t j = i;
            while (j < n && is_space(c[j])) j++;
            // 5. \s*[\r\n]+  -> ends after the last newline in the whitespace run
            size_t last_nl = SIZE_MAX;
            for (size_t k = i; k < j; k++) if (is_nl(c[k])) last_nl = k;
            if (last_nl != SIZE_MAX) len = last_nl + 1 - i;
            // 6. \s+(?!\S)
            else if (j == n) len = j - i;
            else if (j - i > 1) len = j - i - 1;
            // 7. \s+
            else len = j - i;
        }
        if (!len) len = 1;  // unreachable in practice; never stall
        out.emplace_back(text.substr(off[i], off[i + len] - off[i]));
        i += len;
    }
    return out;
}

void Tokenizer::bpe(const std::string& piece, std::vector<int>& out) const {
    std::vector<int> ids;
    ids.reserve(piece.size());
    for (unsigned char b : piece) ids.push_back(byte_id_[b]);
    while (ids.size() > 1) {
        int best = -1, best_rank = INT32_MAX, merged = -1;
        for (size_t i = 0; i + 1 < ids.size(); i++) {
            auto it = merges_.find(((uint64_t)(uint32_t)ids[i] << 32) | (uint32_t)ids[i + 1]);
            if (it != merges_.end() && it->second.first < best_rank) {
                best_rank = it->second.first;
                best = (int)i;
                merged = it->second.second;
            }
        }
        if (best < 0) break;
        ids[best] = merged;
        ids.erase(ids.begin() + best + 1);
    }
    out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::vector<int> out;
    size_t i = 0, start = 0;
    auto flush = [&](size_t end) {
        if (end > start)
            for (auto& p : pretokenize(text.substr(start, end - start))) bpe(p, out);
    };
    while (i < text.size()) {
        // Longest special token match at i (specials start with '<', '[' or '/').
        size_t best = 0;
        int best_id = -1;
        if (text[i] == '<' || text[i] == '[' || text[i] == '/') {
            for (auto& kv : special_) {
                const std::string& s = kv.first;
                if (s.size() > best && text.compare(i, s.size(), s) == 0) { best = s.size(); best_id = kv.second; }
            }
        }
        if (best_id >= 0) {
            flush(i);
            out.push_back(best_id);
            i += best;
            start = i;
        } else i++;
    }
    flush(text.size());
    return out;
}

}  // namespace glm
