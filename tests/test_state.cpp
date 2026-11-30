// save_state / load_state must resume a conversation exactly, MTP drafts included.
#include "../engine/glm_engine.h"
#include <cstdio>
using namespace glm;

static std::vector<int> turn(Engine& e, const std::string& msg, bool first, int n) {
    SampleParams sp;
    sp.temperature = 0;
    e.forward(e.tokenizer().encode(e.chat_prompt(msg, first)));
    std::vector<int> out;
    while ((int)out.size() < n) for (int t : e.decode_step(sp)) out.push_back(t);
    return out;
}

int main(int argc, char** argv) {
    const std::string path = argv[1], st = std::string(argv[2]);
    Engine a(path);
    turn(a, "Tell me a story about a robot.", true, 24);
    a.save_state(st);
    const auto s0 = a.spec_stats;
    auto want = turn(a, "And then?", false, 24);
    const int wantAcc = a.spec_stats.accepted - s0.accepted;

    Engine b(path);
    turn(b, "Something unrelated first.", true, 5);  // dirty state that load must replace
    if (!b.load_state(st)) { puts("load_state failed"); return 1; }
    const auto s1 = b.spec_stats;
    auto got = turn(b, "And then?", false, 24);
    const int gotAcc = b.spec_stats.accepted - s1.accepted;
    bool ok = got == want && gotAcc == wantAcc;
    printf("resume %s  tokens %zu/%zu  accepted drafts %d vs %d\n", ok ? "IDENTICAL" : "MISMATCH", got.size(), want.size(), gotAcc, wantAcc);
    return ok ? 0 : 1;
}
