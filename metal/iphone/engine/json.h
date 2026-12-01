// Minimal JSON DOM parser (enough for config.json, safetensors headers, tokenizer.json).
#pragma once
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace glm {

struct Json {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;  // preserves order

    const Json* find(const std::string& k) const {
        for (auto& kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    const Json& operator[](const std::string& k) const {
        auto* p = find(k);
        if (!p) throw std::runtime_error("json: missing key " + k);
        return *p;
    }
    const Json& operator[](size_t i) const { return arr.at(i); }
    double num_or(const std::string& k, double d) const { auto* p = find(k); return p && p->kind == Num ? p->num : d; }
    int i() const { return (int)num; }
    int64_t i64() const { return (int64_t)num; }

    static Json parse(const char* s, size_t n) {
        Parser p{s, s + n};
        Json j = p.value();
        return j;
    }
    static Json parse(const std::string& s) { return parse(s.data(), s.size()); }

    std::string dump() const {
        switch (kind) {
            case Null: return "null";
            case Bool: return b ? "true" : "false";
            case Num: {
                char buf[64];
                if (num == (double)(int64_t)num && std::abs(num) < 1e15) snprintf(buf, sizeof buf, "%lld", (long long)num);
                else snprintf(buf, sizeof buf, "%.17g", num);
                return buf;
            }
            case Str: return quote(str);
            case Arr: {
                std::string o = "[";
                for (size_t i = 0; i < arr.size(); i++) o += (i ? "," : "") + arr[i].dump();
                return o + "]";
            }
            case Obj: {
                std::string o = "{";
                for (size_t i = 0; i < obj.size(); i++) o += (i ? "," : "") + quote(obj[i].first) + ":" + obj[i].second.dump();
                return o + "}";
            }
        }
        return "null";
    }

   private:
    static std::string quote(const std::string& s) {
        std::string o = "\"";
        for (unsigned char c : s) {
            if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
            else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
            else o += (char)c;
        }
        return o + "\"";
    }
    struct Parser {
        const char *p, *e;
        void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; }
        [[noreturn]] void fail(const char* m) { throw std::runtime_error(std::string("json: ") + m); }
        Json value() {
            ws();
            if (p >= e) fail("eof");
            Json j;
            char c = *p;
            if (c == '{') {
                j.kind = Obj; p++; ws();
                if (*p == '}') { p++; return j; }
                for (;;) {
                    ws(); std::string k = string(); ws();
                    if (*p++ != ':') fail("expected :");
                    j.obj.emplace_back(std::move(k), value()); ws();
                    if (*p == ',') { p++; continue; }
                    if (*p++ == '}') return j;
                    fail("expected , or }");
                }
            }
            if (c == '[') {
                j.kind = Arr; p++; ws();
                if (*p == ']') { p++; return j; }
                for (;;) {
                    j.arr.push_back(value()); ws();
                    if (*p == ',') { p++; continue; }
                    if (*p++ == ']') return j;
                    fail("expected , or ]");
                }
            }
            if (c == '"') { j.kind = Str; j.str = string(); return j; }
            if (c == 't') { p += 4; j.kind = Bool; j.b = true; return j; }
            if (c == 'f') { p += 5; j.kind = Bool; return j; }
            if (c == 'n') { p += 4; return j; }
            char* end;
            j.kind = Num; j.num = strtod(p, &end);
            if (end == p) fail("bad number");
            p = end;
            return j;
        }
        static void utf8(std::string& o, uint32_t cp) {
            if (cp < 0x80) o += (char)cp;
            else if (cp < 0x800) { o += (char)(0xC0 | cp >> 6); o += (char)(0x80 | (cp & 63)); }
            else if (cp < 0x10000) { o += (char)(0xE0 | cp >> 12); o += (char)(0x80 | ((cp >> 6) & 63)); o += (char)(0x80 | (cp & 63)); }
            else { o += (char)(0xF0 | cp >> 18); o += (char)(0x80 | ((cp >> 12) & 63)); o += (char)(0x80 | ((cp >> 6) & 63)); o += (char)(0x80 | (cp & 63)); }
        }
        uint32_t hex4() {
            uint32_t v = 0;
            for (int i = 0; i < 4; i++) {
                char c = *p++;
                v = v * 16 + (c <= '9' ? c - '0' : (c | 32) - 'a' + 10);
            }
            return v;
        }
        std::string string() {
            if (*p++ != '"') fail("expected string");
            std::string o;
            while (p < e && *p != '"') {
                if (*p != '\\') { o += *p++; continue; }
                p++;
                char c = *p++;
                switch (c) {
                    case 'n': o += '\n'; break;
                    case 't': o += '\t'; break;
                    case 'r': o += '\r'; break;
                    case 'b': o += '\b'; break;
                    case 'f': o += '\f'; break;
                    case 'u': {
                        uint32_t cp = hex4();
                        if (cp >= 0xD800 && cp < 0xDC00 && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (hex4() - 0xDC00);
                        }
                        utf8(o, cp);
                    } break;
                    default: o += c;
                }
            }
            p++;
            return o;
        }
    };
};

}  // namespace glm
