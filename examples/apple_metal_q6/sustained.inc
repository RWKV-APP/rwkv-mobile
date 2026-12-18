#if defined(RWKV_METAL_TIMINGS)
#include <atomic>
#include <thread>
namespace {
std::atomic<bool> stop_requested{false};
thread_local double encode_seconds, gpu_seconds, submit_seconds;
void ready_to_measure() {
    require(!stop_requested.load(), "cancelled");
    auto system = NSProcessInfo.processInfo;
    require(system.thermalState < NSProcessInfoThermalStateSerious, "thermal stop");
    require(!system.lowPowerModeEnabled, "low power mode");
}
struct Profile {
    std::ostream &stream;
    int index;
    int provider;
    int pass;
    double start;
    void emit(const char *phase, int n, int offset, double begin, double finish, double cpu) {
        stream << "SEG " << index << ' ' << provider << ' ' << pass << ' ' << phase << ' ' << n << ' ' << offset
               << ' ' << finish - start << ' ' << finish - begin << ' ' << gpu_seconds << ' ' << encode_seconds
               << ' ' << submit_seconds << ' ' << cpu << ' ' << footprint() << ' '
               << int(NSProcessInfo.processInfo.thermalState) << endl;
        encode_seconds = gpu_seconds = submit_seconds = 0;
    }
};
double cpu_time() {
    return double(clock()) / CLOCKS_PER_SEC;
}
void sustained(const char *dir, const int *prompt, int index, int mode, int passes,
               int steps, std::ostream &log) {
    @autoreleasepool {
        ready_to_measure();
        auto t0 = tick();
        auto model = mode ? try_metal_backend(dir) : MetalProvider(new mlx_rwkv_backend, [](execution_provider *p) {
            delete static_cast<mlx_rwkv_backend *>(p);
        });
        require(model && !model->init(nullptr) && !model->load_model(dir, nullptr), "model load failed");
        struct Release {
            execution_provider *p;
            ~Release() { p->release_model(); }
        } cleanup{model.get()};
        log << "OPEN " << index << " " << mode << " " << tick()-t0 << " " << footprint() << endl;
        Profile stats{log, index, mode, -1, tick()};
        Tensor1D out;
        for (int pass=-1; pass<passes; ++pass) {
            stats.pass = pass;
            // Rotate lengths, leaving a constant 116-token context before every Decode.
            int lens[] = {32, 64, 512};
            for (int j=0;j<4;++j) {
                ready_to_measure();
                int n = j == 3 ? 116 : lens[(j+pass+1)%3];
                require(!model->zero_state(), "zero failed");
                vector<int> ids(prompt,prompt+n);
                encode_seconds = gpu_seconds = submit_seconds = 0;
                double c = cpu_time();
                auto t=tick();
                require(!model->eval(std::move(ids),out), "prefill failed");
                stats.emit("pp", n, j, t, tick(), cpu_time()-c);
                log << "PPHASH " << index << " " << pass << " " << n << " " << hashBytes(out.data_ptr,out.bytes) << endl;
            }
            vector<int> ids;
            int count = pass < 0 ? 8 : steps;
            ids.reserve(count);
            double t=tick(), c=cpu_time();
            for (int i=0;i<count;++i) {
                if (!(i%8)) ready_to_measure();
                int id=top(out);
                ids.push_back(id);
                require(!model->eval(id,out), "decode failed");
                if ((i+1)%32==0 || i+1==count) {
                    int base=i-i%32;
                    stats.emit("dc", i+1-base, base, t, tick(), cpu_time()-c);
                    t=tick(); c=cpu_time();
                }
            }
            any state;
            require(!model->get_state(state),"state failed");
            auto &raw = any_cast<const vector<__fp16>&>(state);
            log << "OUTPUT " << index << ' ' << pass << ' ' << hashBytes(out.data_ptr,out.bytes) << ' '
                << hashBytes(raw.data(),raw.size()*2) << ' ';
            for(int id:ids) log << id << ',';
            log << endl;
        }
    }
}
}
extern "C" void rwkv_test_time(double encode, double gpu, double submit) {
    encode_seconds+=encode;
    gpu_seconds+=gpu;
    submit_seconds+=submit;
}
extern "C" void rwkv_cancel_sustained() { stop_requested.store(true); }
extern "C" int rwkv_sustained(const char *dir, const int *ids, int length, const char *dest, int index, int mode,
                             int passes, int steps) {
    ofstream log(dest,ios::app);
    if(!log) return -2;
    try {
        require(ids && length==512 && steps>0 && steps<=1024 && passes>=1 && passes<=8 && (mode==0 || mode==1),
                "invalid shape");
        require(all_of(ids,ids+length,[](int i){return i>=0 && i<65536;}),"invalid token");
        log << setprecision(10) << "BEGIN " << index << ' ' << mode << ' ' << passes << ' ' << steps << ' '
            << NSProcessInfo.processInfo.systemUptime << endl;
        sustained(dir,ids,index,mode,passes,steps,log);
        log << "CLOSE " << index << ' ' << NSProcessInfo.processInfo.systemUptime << endl;
        return 0;
    } catch(const exception &e) {
        log << "ERROR " << index << ' ' << e.what() << endl;
        return -1;
    }
}
#endif
