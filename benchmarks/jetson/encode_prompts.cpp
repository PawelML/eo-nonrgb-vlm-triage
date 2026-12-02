// Copied from basal-omni-inference-opt benchmarks/jetson/encode_prompts.cpp (commit e292235), Apache-2.0; adapted for eo-nonrgb-vlm-triage Gate S4.
// S4: encode prompts with TensorRT-Edge-LLM's own tokenizer (the one the runtime applies).
//
// Usage: encode_prompts <tokenizer dir> < prompts > ids
// Input: prompts separated by NUL bytes. Output: one line of space-separated token IDs per prompt.
// Build on the board against the runtime's tokenizer objects; see benchmarks/jetson/README.md.
#include "tokenizer/tokenizer.h"

#include <iostream>
#include <string>

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "usage: encode_prompts <tokenizer dir> < prompts\n";
        return 2;
    }
    trt_edgellm::tokenizer::Tokenizer tokenizer;
    if (!tokenizer.loadFromHF(argv[1], false))
    {
        std::cerr << "cannot load the tokenizer from " << argv[1] << "\n";
        return 1;
    }
    std::string prompt;
    while (std::getline(std::cin, prompt, '\0'))
    {
        char const* separator = "";
        for (auto id : tokenizer.encode(prompt))
        {
            std::cout << separator << id;
            separator = " ";
        }
        std::cout << '\n';
    }
    return 0;
}
