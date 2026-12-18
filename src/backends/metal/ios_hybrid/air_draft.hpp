// G1D proposal-only program. A confirmed pair takes a single command buffer.
// All scratch and immutable bindings are retained between submissions.
struct AirDraft : DecodeReplay {
    static constexpr size_t dim = 768, blocks = 12, bytes = 2 * blocks * dim * 66;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    Weights weights;
    Buffer tokens, logits;
    array<Buffer,3> state;
    vector<Dispatch> commands[2];
    size_t slot = 0;
    int64_t pairs = 0;
    Buffer alloc(size_t count) {
        auto p = [device newBufferWithLength:2*count options:MTLResourceStorageModeShared];
        check(p != nil, "draft allocation");
        return p;
    }
    AirDraft(NSString *dir, void *owner, MatrixView view) {
        check(queue && device.hasUnifiedMemory, "draft device");
        weights.read(device,dir,owner,view,true);
        tokens = alloc(4);
        for (auto &s : state) s = alloc(bytes/2);
        logits = alloc(vocab);
        enableReplay = enableReplay && [device supportsFamily:MTLGPUFamilyApple7];
        for (unsigned n : {1u,2u}) build(n);
        for (int i = 0; enableReplay && i < 2; ++i)
            prepareReplay(device, weights, state, commands[i], i);
    }
    void build(unsigned n) {
        constexpr char code[] =
#include "metal_shader.inc"
        ;
        auto opts = [MTLCompileOptions new];
        if (@available(iOS 18, macOS 15, *)) opts.mathMode = MTLMathModeSafe;
        else throw runtime_error("unsupported draft GPU");
        opts.preprocessorMacros = @{@"NT":@(n), @"PREFILL":@0, @"AIR_DRAFT":@1,
                                   @"MLX_MATH":@1, @"INTERLEAVE":@0};
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:code] options:opts error:&err];
        if (!lib) throw runtime_error(err.localizedDescription.UTF8String);
        map<string,Pipeline> cache;
        auto dispatch = [&](string name, size_t threads, initializer_list<Binding> args, size_t group=128) {
            auto &p = cache[name];
            if (!p) {
                auto fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
                check(fn != nil, "missing draft kernel " + name);
                if (enableReplay) p = indirectPipeline(device, fn);
                if (!p) p = [device newComputePipelineStateWithFunction:fn error:&err];
                if (!p) throw runtime_error(err.localizedDescription.UTF8String);
            }
            check(p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=group && !(threads%group),
                  "invalid draft grid " + name);
            commands[n-1].push_back({p,args,threads/group,group,false});
        };
        auto get = [&](string name, vector<size_t> shape = {dim}, bool packed=false) {
            return weights.get(name,shape,packed);
        };
        size_t m=n*dim;
        Buffer x=alloc(m), z=alloc(m), h=alloc(m), tmp=alloc(m);
        Buffer xr=alloc(m), xk=alloc(m), xv=alloc(m), xa=alloc(m), xw=alloc(m), xg=alloc(m);
        Buffer r=alloc(m), k=alloc(m), v=alloc(m), v0=alloc(m), key=alloc(m), w=alloc(m);
        Buffer lw=alloc(n*64), la=alloc(n*64), lg=alloc(n*128), lv=alloc(n*32);
        Buffer a=alloc(2*m), b=alloc(2*m), gate=alloc(m), alpha=alloc(m), decay=alloc(m), vs=alloc(m);
        Buffer ffn=alloc(m*4);
        auto norm = [&](string name, Buffer in, Buffer out) {
            dispatch("norm",96*n,{in,get(name+".weight"),get(name+".bias"),out},96);
        };
        auto q = [&](string name, Buffer in, Buffer out, size_t rows, size_t cols=dim,
                     string fn="draftLinear") {
            dispatch(fn,rows*32,{in,get(name+".weight",{rows,cols/4},true),
                get(name+".scales",{rows,cols/64}),get(name+".biases",{rows,cols/64}),out});
        };
        dispatch("draftEmbed",m,{get("model.embeddings.weight",{vocab,144},true),
                 get("model.embeddings.scales",{vocab,12}),get("model.embeddings.biases",{vocab,12}),tokens,z});
        norm("model.layers.0.pre_norm",z,x);
        for (size_t l=0;l<blocks;++l) {
            string layer="model.layers."+to_string(l)+".", t=layer+"attn.";
            size_t off=l*bytes/blocks, mat=off+2*dim, tail=mat+2*64*dim;
            auto mix = [&](string s) { return get(t+"x_"+s,{1,1,dim}); };
            auto head = [&](string s) { return get(t+s,{12,64}); };
            norm(layer+"attn_norm",x,z);
            dispatch("timeMix",m,{z,{0,off},{1,off},{2,off},mix("r"),mix("k"),mix("v"),
                                  mix("a"),mix("w"),mix("g"),xr,xk,xv,xa,xw,xg});
            Buffer value=l?v:v0;
            q(t+"r_proj",xr,r,dim);
            q(t+"k_proj",xk,k,dim);
            q(t+"v_proj",xv,value,dim);
            q(t+"w_lora.lora.0",xw,lw,64);
            q(t+"a_lora.lora.0",xa,la,64);
            q(t+"g_lora.lora.0",xg,lg,128);
            dispatch("draftAct",128*n,{lw,lg});
            auto up = [&](string kind, size_t size, Buffer in, Buffer out) {
                string path=t+kind+"_lora.lora.2";
                Buffer bias=size==64 ? get(path+".bias") : in;
                dispatch("draft"+to_string(size),dim*32,{in,get(path+".weight",{dim,size}),bias,out});
            };
            up("w",64,lw,decay);
            up("a",64,la,alpha);
            up("g",128,lg,gate);
            if (l) {
                q(t+"v_lora.lora.0",xv,lv,32);
                up("v",32,lv,vs);
                dispatch("blend",m,{v,v0,vs,get(t+"v_lora.lora.2.bias")});
            }
            dispatch("prepare",m/2,{k,head("k_k"),head("k_a"),alpha,decay,key,a,b,w});
            dispatch("recurrent",dim*4,{r,w,key,value,a,b,{0,mat},{1,mat},{2,mat},h});
            dispatch("post",m/2,{h,r,key,head("r_k"),value,gate,head("g_norm.weight"),head("g_norm.bias"),z});
            q(t+"o_proj",z,x,dim,dim,"draftOut");
            norm(layer+"ffn_norm",x,z);
            dispatch("channelMix",m,{z,{0,tail},{1,tail},{2,tail},get(layer+"ffn.x_k"),tmp});
            q(layer+"ffn.key",tmp,ffn,4*dim,dim,"draftKey");
            q(layer+"ffn.value",ffn,x,dim,4*dim,"draftValue");
        }
        norm("model.norm",x,z);
        dispatch("draftHead",vocab*32,{z,get("lm_head.weight",{vocab,144},true),
                 get("lm_head.scales",{vocab,12}),get("lm_head.biases",{vocab,12}),logits});
    }
    void reset() {
        slot=0;
        memset(state[0].contents,0,bytes);
    }
    void run(const int *ids, size_t n, vector<float> &out) {
        check(n==1 || n==2,"draft width");
        for (size_t i=0;i<n;++i) check(unsigned(ids[i])<vocab,"draft token");
        memcpy(tokens.contents,ids,n*sizeof(int));
        @autoreleasepool {
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            check(enc != nil,"draft encoder");
            if (enableReplay) {
                replayProgram(enc, n-1, slot, commands[n-1].size());
            } else for (const auto &op : commands[n-1]) {
                [enc setComputePipelineState:op.pipeline];
                NSUInteger ix=0;
                for (const auto &b:op.bindings) {
                    Buffer buf=b.slot<0 ? b.fixed : state[(slot+b.slot)%state.size()];
                    [enc setBuffer:buf offset:b.offset atIndex:ix++];
                }
                [enc dispatchThreadgroups:MTLSizeMake(op.groups,1,1)
                    threadsPerThreadgroup:MTLSizeMake(op.width,1,1)];
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            check(cmd.status==MTLCommandBufferStatusCompleted,"draft command failed");
        }
        slot=(slot+n)%state.size();
        pairs += n==2;
        const __fp16 *p=static_cast<const __fp16 *>(logits.contents);
        out.assign(p,p+vocab);
    }
};

