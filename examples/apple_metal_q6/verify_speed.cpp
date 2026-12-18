#include "runtime.h"
#include <chrono>
#include <iostream>
#include <stdexcept>

extern "C" int rwkvmobile_apple_q6_mode_v1(int);

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    using namespace rwkvmobile;
    using clock = std::chrono::steady_clock;
    Runtime runtime;
    const int model = runtime.load_model(std::string("rwkv-metal-spec-v1://") + argv[1], "mlx", argv[2], nullptr);
    if (model < 0 || rwkvmobile_apple_q6_mode_v1(model) != 2) throw std::runtime_error("not paired");
    Tensor1D scores;
    runtime.reset_inference_speed_stats(model);
    auto start = clock::now();
    for (int i = 0; i < 128; ++i) {
        if (runtime.eval_logits(model, 1000 + i % 8, scores)) throw std::runtime_error("decode");
    }
    double elapsed = std::chrono::duration<double>(clock::now() - start).count();
    double actual = 128.0 / elapsed, reported = runtime.get_avg_decode_speed(model);
    std::cout << "Clock " << actual << " reported " << reported << std::endl;
    if (!(reported >= actual * .97 && reported <= actual * 1.05)) return 1;
    runtime.release_model(model);
    return rwkvmobile_apple_q6_mode_v1(model) == 0 ? 0 : 1;
}

