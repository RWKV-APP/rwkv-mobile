#include "weight_layout.hpp"
#include <cstdio>
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    @autoreleasepool {
        try {
            puts(apple_w6::validate(argv[1]) ? "hybrid" : "legacy");
            return 0;
        } catch (const std::exception &e) {
            fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
