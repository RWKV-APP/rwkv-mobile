#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include "backends/metal/metal_backend.h"
#include "backends/mlx/mlx_rwkv_backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <mach/mach.h>

namespace {
using namespace rwkvmobile;
using namespace std;
double tick() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
void require(bool b, const char *msg) {
    if (!b)
        throw runtime_error(msg);
}
string hashBytes(const void *src, size_t n) {
    unsigned char buf[32];
    CC_SHA256(src, (CC_LONG)n, buf);
    ostringstream s;
    for (auto b : buf)
        s << hex << setw(2) << setfill('0') << unsigned(b);
    return s.str();
}
long footprint() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    return task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &n) == KERN_SUCCESS
               ? info.phys_footprint / 1048576
               : -1;
}
int top(const Tensor1D &out) {
    auto a = static_cast<const float *>(out.data_ptr);
    require(a && out.count == 65536 && out.dtype == TensorDType::F32, "no scores");
    return int(max_element(a, a + out.count) - a);
}
void measure(const string &dir, int metal, const vector<int> &prompt, int rounds, int steps, ostream &log,
             const vector<int> &lengths = {7, 16, 32, 64, 116, 512}, bool warmup = true) {
    @autoreleasepool {
        auto model =
            metal ? try_metal_backend(dir) : MetalProvider(new mlx_rwkv_backend, [](execution_provider *p) {
                delete static_cast<mlx_rwkv_backend *>(p);
            });
        auto start = tick();
        require(model && !model->init(nullptr) && !model->load_model(dir, nullptr), "model load failed");
        log << "LOAD " << metal << " " << tick() - start << " " << footprint() << endl;
        Tensor1D output;
        auto run = [&](int n, int trial, int count) {
            require(!model->zero_state(), "zero failed");
            require(n > 0 && size_t(n) <= prompt.size(), "prompt shorter than requested prefix");
            vector<int> input(prompt.begin(), prompt.begin() + n);
            vector<int> ids;
            ids.reserve(count);
            auto t = tick();
            require(model->eval(std::move(input), output) == 0, "prefill failed");
            auto t1 = tick();
            for (int i = 0; i < count; i++) {
                int tok = top(output);
                ids.push_back(tok);
                require(!model->eval(tok, output), "decode failed");
            }
            auto t2 = tick();
            any state;
            require(!model->get_state(state), "state failed");
            auto &data = any_cast<const vector<__fp16> &>(state);
            auto hs = hashBytes(data.data(), data.size() * 2), hl = hashBytes(output.data_ptr, output.bytes);
            require(!model->eval(33, output), "continuation failed");
            auto next = hashBytes(output.data_ptr, output.bytes);
            require(!model->set_state(std::move(state)) && !model->eval(33, output) &&
                        next == hashBytes(output.data_ptr, output.bytes),
                    "restore mismatch");
            log << "ROW " << metal << " " << n << " " << trial << " " << n / (t1 - t) << " "
                << count / (t2 - t1) << " " << footprint() << " "
                << int(NSProcessInfo.processInfo.thermalState) << " " << hl << " " << hs << " " << next
                << " ";
            for (auto id : ids)
                log << id << ",";
            log << endl;
        };
        for (int i = warmup ? -1 : 0; i < rounds; ++i)
            for (int n : lengths)
                run(n, i, i < 0 ? 2 : steps);
        model->release_model();
    }
}
} // namespace
// Exposed only by the dedicated measurement object. It is deliberately
// absent from the normal mobile archive, including Metal-enabled builds.
extern "C" int rwkv_apple_measure(const char *model, const int *ids, int length, const char *dest, int mode,
                                  int rounds, int steps) {
    ofstream log(dest, ios::app);
    if (!log)
        return -2;
    try {
        require(ids && length >= 512 && rounds > 0 && rounds <= 100 && steps > 0 && steps <= 1024 &&
                    mode >= 0 && mode <= 2,
                "bad input");
        require(std::all_of(ids, ids + length, [](int i) { return i >= 0 && i < 65536; }), "bad token");
        vector<int> prompt(ids, ids + length);
        log << "START " << mode << " " << rounds << " " << steps << endl;
        if (mode != 0)
            measure(model, 1, prompt, rounds, steps, log);
        if (mode != 1)
            measure(model, 0, prompt, rounds, steps, log);
        log << "DONE" << endl;
        return 0;
    } catch (const exception &e) {
        log << "ERROR " << e.what() << endl;
        return -1;
    }
}
#include "sustained.inc"

#ifndef RWKV_MOBILE_IOS_BUILD
int main(int argc, char **argv) {
    using namespace std;
    auto parse = [](const string &arg, int maximum) {
        if (arg.empty() || arg.size() > 4 || arg.find_first_not_of("0123456789") != string::npos)
            return 0;
        int n = stoi(arg);
        return n <= maximum ? n : 0;
    };
    if (argc == 6 && string(argv[1]) == "--parity") {
        if (string(argv[5]) != "0" && string(argv[5]) != "1") return 2;
        const int mode = argv[5][0] - '0';
        const vector<int> lengths = {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24, 27, 29, 30, 31, 32, 33,
            47, 48, 49, 63, 64, 65, 80, 81, 83, 95, 96, 97, 115, 116, 117, 127, 128, 129, 159, 160,
            161, 192, 193, 255, 256, 257, 511, 512, 513, 514, 1023, 1024, 1025, 1536, 1921, 2039,
            2047, 2048, 2049, 4096};
        ifstream input(argv[3]);
        vector<int> prompt(lengths.back());
        for (auto &id : prompt) {
            if (!(input >> id) || id < 0 || id >= 65536) {
                cerr << "Expected " << prompt.size() << " valid input IDs" << endl;
                return 2;
            }
        }
        ofstream log(argv[4], ios::app);
        if (!log) return 2;
        log << "PARITY " << mode;
        for (int n : lengths) log << " " << n;
        log << endl;
        try {
            measure(argv[2], mode, prompt, 1, 3, log, lengths, false);
            log << "DONE" << endl;
            return log.good() ? 0 : 1;
        } catch (const exception &e) {
            log << "ERROR " << e.what() << endl;
            return 1;
        }
    }
#if defined(RWKV_METAL_TIMINGS)
    if (argc == 8 && string(argv[1]) == "--sustained") {
        string order(argv[5]);
        if (order.empty() || order.size() > 64 || order.find_first_not_of("01") != string::npos)
            return 2;
        int passes = parse(argv[6], 8), steps = parse(argv[7], 1024);
        if (!passes || !steps || ifstream(argv[4]).good()) {
            cerr << "Invalid workload or log already exists" << endl;
            return 2;
        }
        ifstream in(argv[3]);
        int ids[512];
        for (int &id : ids)
            if (!(in >> id) || id < 0 || id >= 65536)
                return 2;
        for (size_t i = 0; i < order.size(); ++i) {
            int status = rwkv_sustained(argv[2], ids, 512, argv[4], int(i), order[i] - '0', passes, steps);
            if (status) return 1;
        }
        return 0;
    }
#endif
    if (argc != 7) {
        cerr << "Usage: bench MODEL IDS LOG MODE ROUNDS STEPS" << endl;
        cerr << "       bench --parity MODEL IDS LOG MODE" << endl;
#if defined(RWKV_METAL_TIMINGS)
        cerr << "       bench --sustained MODEL IDS NEW_LOG ORDER PASSES STEPS" << endl;
#endif
        return 2;
    }
    ifstream f(argv[2]);
    vector<int> ids;
    int id;
    while (ids.size() < 512 && f >> id)
        ids.push_back(id);
    if (string(argv[4]).size() != 1 || string("012").find(argv[4][0]) == string::npos)
        return 2;
    return rwkv_apple_measure(argv[1], ids.data(), int(ids.size()), argv[3], argv[4][0] - '0',
                              parse(argv[5], 100), parse(argv[6], 1024));
}
#endif
