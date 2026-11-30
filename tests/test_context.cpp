// Long-context plumbing: chunked prefill matches one-shot prefill, the context
// limit can be overridden, and pinned groups make way for the KV cache.
#include "../engine/glm_engine.h"
#include <cstdio>
using namespace glm;

static std::vector<int> run(Engine& e, const std::vector<int>& prompt, int n) {
    SampleParams sp;
    sp.temperature = 0;
    e.forward(prompt);
    std::vector<int> out;
    while ((int)out.size() < n) for (int t : e.decode_step(sp)) out.push_back(t);
    return out;
}

int main(int argc, char** argv) {
    const std::string path = argv[1];
    bool ok = true;
    std::string text;
    for (int i = 0; i < 12; i++) text += "The quick brown fox jumps over the lazy dog number " + std::to_string(i) + ". ";
    EngineOptions whole;
    whole.prefill_chunk = 0;
    Engine a(path, whole);
    const auto prompt = a.tokenizer().encode(a.chat_prompt(text, true));
    const auto want = run(a, prompt, 20);

    EngineOptions pieces;
    pieces.prefill_chunk = 7;
    Engine b(path, pieces);
    const auto got = run(b, prompt, 20);
    const bool same = got == want && b.position() == a.position();
    printf("chunked prefill (%zu tokens in pieces of 7)  %s\n", prompt.size(), same ? "IDENTICAL" : "DIFFERENT");
    ok &= same;

    EngineOptions big;
    big.max_context = 32768;
    Engine c(path, big);
    printf("max_context override  %d\n", c.config().max_context);
    ok &= c.config().max_context == 32768;

    // Budget = everything pinned + KV for 40 tokens: generating past that must unpin.
    Engine d(path);
    const size_t all = d.pin(SIZE_MAX / 4);
    Engine e(path);
    const size_t budget = all + e.kv_bytes(40);
    const size_t pinned0 = e.pin(budget);
    const auto out = run(e, prompt, 30);
    const size_t used = e.pinned_bytes() + e.kv_bytes(e.position());
    printf("pinned %.2f MB -> %.2f MB, KV %.2f MB at %d tokens, budget %.2f MB  %s\n", pinned0 / 1e6,
           e.pinned_bytes() / 1e6, e.kv_bytes(e.position()) / 1e6, e.position(), budget / 1e6,
           used <= budget && e.pinned_bytes() < pinned0 ? "OK" : "OVER");
    ok &= used <= budget && e.pinned_bytes() < pinned0;
    const bool same2 = std::vector<int>(out.begin(), out.begin() + 20) == want;
    printf("output while unpinning  %s\n", same2 ? "IDENTICAL" : "DIFFERENT");
    ok &= same2;
    puts(ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
