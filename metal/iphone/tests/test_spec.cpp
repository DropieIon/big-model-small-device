// Speculative decoding must reproduce plain greedy decoding exactly, whatever the drafts are.
#include "../engine/glm_engine.h"
#include <cstdio>
using namespace glm;

// Generates at least n tokens (a speculative step may yield 2; the count actually produced is
// what was fed, so plain runs must match that count before the second turn).
static int g_first_turn = 0;  // tokens produced in the first turn by the last run()
static int g_draft_len = 1;
static std::vector<int> run(const std::string& path, bool spec, std::function<int(int)> hook, int n, Engine::SpecStats* st,
                            bool exact = false) {
    Engine e(path);
    e.speculative = spec;
    e.draft_len = g_draft_len;
    e.draft_hook = hook;
    SampleParams sp;
    sp.temperature = 0;
    e.forward(e.tokenizer().encode(e.chat_prompt("Tell me a story about a robot.", true)));
    std::vector<int> out;
    while ((int)out.size() < n)
        for (int t : e.decode_step(sp)) out.push_back(t);
    if (exact && (int)out.size() != n) { fprintf(stderr, "plain run overshot\n"); exit(2); }
    g_first_turn = (int)out.size();
    // second turn exercises prompt-after-decode bookkeeping
    e.forward(e.tokenizer().encode(e.chat_prompt("And then?", false)));
    for (int k = 0; k < 8;) for (int t : e.decode_step(sp)) if (k < 8) { out.push_back(t); k++; }
    if (st) *st = e.spec_stats;
    return out;
}

int main(int argc, char** argv) {
    const int n = 48;
    auto ref = run(argv[1], false, nullptr, n + 1, nullptr);  // oracle source (first turn)
    int fails = 0;
    struct Case { const char* name; std::function<int(int)> hook; };
    std::vector<Case> cases = {
        {"MTP drafts", nullptr},
        {"oracle drafts (all accepted)", [&](int i) { return i < (int)ref.size() ? ref[i] : 0; }},
        {"alternating right/wrong", [&](int i) { return (i % 2 == 0 && i < (int)ref.size()) ? ref[i] : 7; }},
        {"wrong drafts", [&](int) { return 7; }},
    };
    for (int dl : {1, 2, 3, 4})
    for (auto& c : cases) {
        g_draft_len = dl;
        Engine::SpecStats st;
        auto got = run(argv[1], true, c.hook, n, &st);
        const int m = g_first_turn;  // first-turn tokens the speculative run produced (48 .. 48+k)
        auto plain = run(argv[1], false, nullptr, m, nullptr, true);
        bool ok = got == plain;
        if (!ok) {
            for (size_t i = 0; i < std::min(got.size(), plain.size()); i++)
                if (got[i] != plain[i]) { printf("    first diff at %zu of %zu (first turn = %d): spec %d plain %d\n", i, got.size(), m, got[i], plain[i]); break; }
            if (got.size() != plain.size()) printf("    sizes %zu vs %zu\n", got.size(), plain.size());
        }
        printf("k=%d %-30s %s  passes=%d accepted=%d/%d\n", dl, c.name, ok ? "IDENTICAL" : "MISMATCH", st.passes, st.accepted, st.drafted);
        fails += !ok;
    }
    return fails;
}
