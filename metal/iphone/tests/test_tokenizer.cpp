// Prints token ids for each line on stdin (compared against HF tokenizers by tests/check.py).
#include "../engine/model_file.h"
#include "../engine/tokenizer.h"

#include <cstdio>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    glm::ModelFile f(argv[1], 1);
    auto g = f.load("tokenizer");
    glm::Mat m = g->mat("blob");
    glm::Tokenizer tok;
    tok.load(m.data, m.cols);
    std::string line;
    while (std::getline(std::cin, line)) {
        // Lines are JSON-escaped-free; "\n" sequences stand for newlines.
        std::string s;
        for (size_t i = 0; i < line.size(); i++) {
            if (line[i] == '\\' && i + 1 < line.size() && line[i + 1] == 'n') { s += '\n'; i++; }
            else s += line[i];
        }
        auto ids = tok.encode(s);
        for (size_t i = 0; i < ids.size(); i++) printf("%s%d", i ? "," : "", ids[i]);
        printf("\n");
    }
}
