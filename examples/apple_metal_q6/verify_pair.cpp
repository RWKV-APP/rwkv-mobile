#include "backends/metal/metal_backend.h"
#include <CommonCrypto/CommonDigest.h>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace rwkvmobile;
using namespace std;

static void require(bool valid, const char *reason) {
    if (!valid) throw runtime_error(reason);
}
static string digest(const void *data, size_t size) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, size, hash);
    return string(reinterpret_cast<char *>(hash), sizeof(hash));
}
static vector<string> replay(const string &dir, bool paired) {
    auto provider = try_metal_backend(dir, paired);
    require(provider && !provider->init(nullptr) && !provider->load_model(dir, nullptr), "load");
    Tensor1D out;
    vector<string> hashes;
    auto save = [&] {
        any state;
        require(!provider->get_state(state), "get state");
        auto &data = any_cast<const vector<__fp16> &>(state);
        hashes.push_back(digest(data.data(), data.size() * 2));
        hashes.push_back(digest(out.data_ptr, out.bytes));
        return state;
    };
    auto prompt = vector<int>{103, 251, 851, 2034, 9, 42, 192, 21, 8};
    require(!provider->zero_state() && !provider->eval(prompt, out), "prefill");
    any base = save();
    for (int j = 0; j < 3; ++j) {
        for (int id : prompt) {
            // Force a rejection at the end of a matched suffix.
            if (j == 1 && id == 9) id = 15;
            require(!provider->eval(id, out), "eval");
            save();
        }
    }
    require(!provider->set_state(base), "restore");
    for (int id : {1, 1, 1, 1, 1}) require(!provider->eval(id, out), "repeat");
    require(!provider->set_state(base) && !provider->eval(1, out), "replace pending");
    save();
    require(!provider->set_state_on_batch_slot(1, base), "restore slot 1");
    require(!provider->set_state(base), "slot 0");
    require(!provider->eval_batch({{9}, {71}}, out), "batch");
    require(out.count == 2 * 65536, "batch shape");
    string first = digest(out.data_ptr, out.bytes / 2);
    string second = digest(static_cast<float *>(out.data_ptr) + 65536, out.bytes / 2);
    any slot;
    require(!provider->get_state_on_batch_slot(1, slot), "read second state");
    auto other = any_cast<vector<__fp16>>(slot);
    require(!provider->set_state(base) && !provider->eval(9, out) &&
            first == digest(out.data_ptr, out.bytes), "wrong first score");
    require(!provider->set_state(base) && !provider->eval(71, out) &&
            second == digest(out.data_ptr, out.bytes), "wrong second score");
    any expected = save();
    auto ref = any_cast<vector<__fp16>>(expected);
    require(ref.size() == other.size() && !memcmp(ref.data(), other.data(), ref.size()*2), "mixed state");
    require(!provider->zero_state() && !provider->eval(prompt, out), "reset");
    auto t = chrono::steady_clock::now();
    for (int j = 0; j < 16; ++j)
        for (int id : prompt) require(!provider->eval(id, out), "repeated decode");
    cout << "paired=" << paired << " copy tok/s="
         << 16 * prompt.size() / chrono::duration<double>(chrono::steady_clock::now() - t).count() << endl;
    save();
    provider->release_model();
    return hashes;
}
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    auto single = replay(argv[1], false);
    auto paired = replay(argv[1], true);
    for (size_t i = 0; i < single.size(); ++i)
        if (single[i] != paired.at(i)) {
            cerr << "Mismatch at step " << i/2 << (i%2 ? " scores" : " state") << endl;
            return 1;
        }
    cout << single.size()/2 << " state + full-logit checks passed" << endl;
}

