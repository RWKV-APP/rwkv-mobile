# Convert FP32 activations using the pinned Q8_K rounding rule.
# This does not change the weight representation.
function(rwkv_pair_q8k variable)
    set(source "${${variable}}")
    set(needle [==[void quantize_row_q8_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_K_ref(x, y, k);]==])
    set(replacement [==[#include "q8k_activation.h"
void quantize_row_q8_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
#if defined(__AVX2__) || (defined(__aarch64__) && defined(__ARM_NEON))
    rwkv_quantize_q8k(x,(block_q8_K *)y,k);
#else
    quantize_row_q8_K_ref(x, y, k);
#endif]==])
    string(FIND "${source}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Q8_K activation entry changed in pinned ggml")
    endif()
    string(REPLACE "${needle}" "${replacement}" source "${source}")
    set(${variable} "${source}" PARENT_SCOPE)
endfunction()

# Verification retains the confirmed recurrent prefix. Keep llama.cpp unmodified on
# disk so switching the option off also removes the capture code.
function(rwkv_enable_cpu_pair)
    if (BUILD_SHARED_LIBS OR GGML_BACKEND_DL OR GGML_CPU_ALL_VARIANTS)
        message(FATAL_ERROR "CPU verification needs a single static llama.cpp / ggml CPU implementation")
    endif()
    set(pair_dir "${CMAKE_CURRENT_BINARY_DIR}/rwkv-cpu-pair")
    set(inc "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/llama_cpp")
    set(ll "${llama_cpp_SOURCE_DIR}")
    set(cpu "${ll}/ggml/src/ggml-cpu")
    target_include_directories(llama PRIVATE "${inc}" "${ll}/src/models")
    target_include_directories(ggml-cpu PRIVATE "${inc}" "${cpu}" "${cpu}/arch/arm")
    set(input "${ll}/src/models/rwkv7.cpp")
    file(READ "${input}" code)
    string(REPLACE "\r\n" "\n" code "${code}")
    set(needle [==[#include "models.h"

llm_build_rwkv7::llm_build_rwkv7(const llama_model & model, const llm_graph_params & params) :]==])
    set(replacement [==[#include "row_capture.h"
#include "models.h"

llm_build_rwkv7::llm_build_rwkv7(const llama_model & model, const llm_graph_params & params) :]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Unexpected pinned rwkv7.cpp layout. Disable RWKV_MOBILE_CPU_PAIR or revalidate the capture hook.")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    set(needle [==[                                  ggml_view_3d(ctx0, ffn_norm, n_embd, 1, n_seqs, ffn_norm->nb[1], ffn_norm->nb[2],
                                               (n_seq_tokens - 1) * n_embd * ggml_element_size(ffn_norm)),
                                  1);
        ggml_build_forward_expand(gf, build_rwkv_token_shift_store(token_shift, ubatch, il));

        ffn_inp  = ggml_reshape_2d(ctx0, ffn_inp, n_embd, n_tokens);]==])
    set(replacement [==[                                  ggml_view_3d(ctx0, ffn_norm, n_embd, 1, n_seqs, ffn_norm->nb[1], ffn_norm->nb[2],
                                               (n_seq_tokens - 1) * n_embd * ggml_element_size(ffn_norm)),
                                  1);
        PrefixRows::mark(token_shift,il,n_seq_tokens,n_seqs);
        ggml_build_forward_expand(gf, build_rwkv_token_shift_store(token_shift, ubatch, il));

        ffn_inp  = ggml_reshape_2d(ctx0, ffn_inp, n_embd, n_tokens);]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Unexpected pinned rwkv7.cpp layout. Disable RWKV_MOBILE_CPU_PAIR or revalidate the capture hook.")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    if (RWKV_MOBILE_HAS_VERIFY4)
        set(needle [==[    ggml_build_forward_expand(gf, cur);
}]==])
        set(replacement [==[    ggml_build_forward_expand(gf, cur);
    // Graphs are reusable. Attach the descriptor during construction
    // but check the current verification width on every execution.
    if (n_tokens == 4 && PrefixRows::binding()) {
        for (int i=0; i<ggml_graph_n_nodes(gf); ++i) {
            auto * op=ggml_graph_node(gf,i);
            if (op->op==GGML_OP_MUL_MAT && op->src[0]->type==GGML_TYPE_Q4_K)
                PrefixRows::mark(op,0,4,1);
        }
    }
}]==])
        string(FIND "${code}" "${needle}" offset)
        if (offset LESS 0)
            message(FATAL_ERROR "Pinned RWKV7 graph layout changed")
        endif()
        string(REPLACE "${needle}" "${replacement}" code "${code}")
    endif()
    file(CONFIGURE OUTPUT "${pair_dir}/rwkv7.cpp" CONTENT "${code}" @ONLY NEWLINE_STYLE LF)
    set_source_files_properties("${input}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(llama PRIVATE "${pair_dir}/rwkv7.cpp")

    set(input "${ll}/src/models/rwkv7-base.cpp")
    file(READ "${input}" code)
    string(REPLACE "\r\n" "\n" code "${code}")
    set(needle [==[#include "models.h"

#include "llama-memory-recurrent.h"]==])
    set(replacement [==[#include "row_capture.h"
#include "models.h"

#include "llama-memory-recurrent.h"]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Unexpected pinned rwkv7-base.cpp layout. Disable RWKV_MOBILE_CPU_PAIR or revalidate the capture hook.")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    set(needle [==[    ggml_tensor * wkv_state = build_rs(inp, mctx_cur->get_s_l(il), hparams.n_embd_s(), n_seqs);

    ggml_tensor * wkv_output = ggml_rwkv_wkv7(ctx0, r, w, k, v, ggml_neg(ctx0, kk), ggml_mul(ctx0, kk, a), wkv_state);
    cur                      = ggml_view_1d(ctx0, wkv_output, n_embd * n_tokens, 0);
    wkv_state = ggml_view_1d(ctx0, wkv_output, n_embd * head_size * n_seqs, n_embd * n_tokens * sizeof(float));
]==])
    set(replacement [==[    ggml_tensor * wkv_state = build_rs(inp, mctx_cur->get_s_l(il), hparams.n_embd_s(), n_seqs);

    ggml_tensor * wkv_output = ggml_rwkv_wkv7(ctx0, r, w, k, v, ggml_neg(ctx0, kk), ggml_mul(ctx0, kk, a), wkv_state);
    PrefixRows::mark(wkv_output,il,n_tokens,n_seqs);
    cur                      = ggml_view_1d(ctx0, wkv_output, n_embd * n_tokens, 0);
    wkv_state = ggml_view_1d(ctx0, wkv_output, n_embd * head_size * n_seqs, n_embd * n_tokens * sizeof(float));
]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Unexpected pinned rwkv7-base.cpp layout. Disable RWKV_MOBILE_CPU_PAIR or revalidate the capture hook.")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    file(CONFIGURE OUTPUT "${pair_dir}/rwkv7-base.cpp" CONTENT "${code}" @ONLY NEWLINE_STYLE LF)
    set_source_files_properties("${input}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(llama PRIVATE "${pair_dir}/rwkv7-base.cpp")

    set(input "${ll}/ggml/src/ggml-cpu/ops.cpp")
    file(READ "${input}" code)
    string(REPLACE "\r\n" "\n" code "${code}")
    set(needle [==[#include "ops.h"

#include "ggml-cpu.h"]==])
    set(replacement [==[#include "row_capture.h"
#include "ops.h"

#include "ggml-cpu.h"]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Unexpected pinned ops.cpp layout. Disable RWKV_MOBILE_CPU_PAIR or revalidate the capture hook.")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    set(needle [==[
    const ggml_tensor * src0 = dst->src[0];

    if (rwkv_cpu_concat_contiguous(params, dst)) return;

    switch (src0->type) {]==])
    set(replacement [==[
    const ggml_tensor * src0 = dst->src[0];

    if(params->ith==0 && dst->op_params[2]==0x25524b56) {
        const auto bytes=size_t(src0->ne[0])*sizeof(float);
        const auto n=int(src0->view_offs/bytes)+1;
        auto * c=PrefixRows::get(dst,n);
        if(c && src0->type==GGML_TYPE_F32 && dst->src[1]->type==GGML_TYPE_F32 &&
           src0->view_offs==dst->src[1]->view_offs && src0->view_offs==(n-1)*bytes &&
           c->shift.size()*sizeof(float)>=2*(n-1)*bytes){
            for(int t=0;t<n-1;++t)for(int j=0;j<2;++j)
                memcpy((char*)c->shift.data()+(2*t+j)*bytes,(char*)dst->src[j]->data-(n-1-t)*bytes,bytes);
            c->seen_shift=n;
        }
    }
    if (rwkv_cpu_concat_contiguous(params, dst)) return;

    switch (src0->type) {]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Unexpected pinned ops.cpp layout. Disable RWKV_MOBILE_CPU_PAIR or revalidate the capture hook.")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    # Android may install a scoped FPCR guard before these dimensions.
    set(needle [==[    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[6]->ne[1];]==])
    set(replacement [==[    const int64_t T = dst->src[1]->ne[2];
    auto * save = PrefixRows::get(dst,int(T));
    if(save && params->ith==0)save->seen_recurrent=int(T);
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[6]->ne[1];]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Unexpected pinned ops.cpp layout. Disable RWKV_MOBILE_CPU_PAIR or revalidate the capture hook.")
    endif()
    string(FIND "${code}" "${needle}" last_offset REVERSE)
    if (NOT offset EQUAL last_offset)
        message(FATAL_ERROR "Multiple RWKV7 capture points in ops.cpp")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    set(needle [==[            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = state + state_offset;
                float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;]==])
    set(replacement [==[            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = save && t+1<T ? save->recurrent.data()+t*head_size*C : state + state_offset;
                float * state_prev = t % (T / n_seqs) ? (save ? save->recurrent.data()+(t-1)*head_size*C : state_cur) : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Unexpected pinned ops.cpp layout. Disable RWKV_MOBILE_CPU_PAIR or revalidate the capture hook.")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    set(needle [==[        for (int64_t t = 0; t < T; t++) {
            int64_t t_offset = t * t_stride;
            int64_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                int64_t h_offset = h * h_stride;]==])
    set(replacement [==[        for (int64_t t = 0; t < T; t++) {
            int64_t t_offset = t * t_stride;
            int64_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = save && t+1<T ? save->recurrent.data()+t*head_size*C : state + state_offset;
            float * state_prev = t % (T / n_seqs) ? (save ? save->recurrent.data()+(t-1)*head_size*C : state_cur) : (float*)dst->src[6]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                int64_t h_offset = h * h_stride;]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Unexpected pinned ops.cpp layout. Disable RWKV_MOBILE_CPU_PAIR or revalidate the capture hook.")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    file(CONFIGURE OUTPUT "${pair_dir}/ops.cpp" CONTENT "${code}" @ONLY NEWLINE_STYLE LF)
    set_source_files_properties("${input}" TARGET_DIRECTORY ggml-cpu PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(ggml-cpu PRIVATE "${pair_dir}/ops.cpp")

    if (NOT ANDROID AND GGML_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        set(input "${cpu}/arch/x86/quants.c")
        file(READ "${input}" code)
        string(REPLACE "\r\n" "\n" code "${code}")
        rwkv_pair_q8k(code)
        file(CONFIGURE OUTPUT "${pair_dir}/quants.c" CONTENT "${code}" @ONLY NEWLINE_STYLE LF)
        set_source_files_properties("${input}" TARGET_DIRECTORY ggml-cpu PROPERTIES HEADER_FILE_ONLY TRUE)
        target_include_directories(ggml-cpu PRIVATE "${cpu}/arch/x86")
        target_sources(ggml-cpu PRIVATE "${pair_dir}/quants.c")
    endif()

    if (NOT ANDROID OR NOT ANDROID_ABI STREQUAL "arm64-v8a")
        return()
    endif()
    set(input "${ll}/ggml/src/ggml-cpu/ggml-cpu.c")
    file(READ "${input}" code)
    string(REPLACE "\r\n" "\n" code "${code}")
    set(needle [==[#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC
]==])
    set(replacement [==[#include <sys/auxv.h>
#include <asm/hwcap.h>
#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC
]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Unexpected pinned ggml-cpu.c layout. Disable RWKV_MOBILE_CPU_PAIR or revalidate the capture hook.")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    set(needle [==[
        // dot kernels can handle 1 row and col at a time, but mmla kernels can process 2 rows and cols
        int64_t num_rows_per_vec_dot = vec_dot_num_rows;

        // these checks are needed to avoid crossing dim1 boundaries
        // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity]==])
    set(replacement [==[
        // dot kernels can handle 1 row and col at a time, but mmla kernels can process 2 rows and cols
        int64_t num_rows_per_vec_dot = vec_dot_num_rows;
#if defined(__ANDROID__) && defined(__aarch64__) && !defined(__ARM_FEATURE_MATMUL_INT8)
        if ((ne11>=2 && ne11%2==0) && (src0->type==GGML_TYPE_Q4_K || src0->type==GGML_TYPE_Q6_K) && (getauxval(AT_HWCAP)&HWCAP_ASIMDDP)) num_rows_per_vec_dot=2;
#endif

        // these checks are needed to avoid crossing dim1 boundaries
        // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Unexpected pinned ggml-cpu.c layout. Disable RWKV_MOBILE_CPU_PAIR or revalidate the capture hook.")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    # Resolve CPU capability once per chunk. Dispatching from every dot
    # product adds overhead and prevents specialization by row count.
    set(needle [==[    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;]==])
    set(replacement [==[    ggml_vec_dot_t vec_dot = type_traits_cpu[type].vec_dot;
#if defined(__ANDROID__) && defined(__aarch64__) && !defined(__ARM_FEATURE_MATMUL_INT8)
    if (num_rows_per_vec_dot == 1 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) &&
        (getauxval(AT_HWCAP) & HWCAP_ASIMDDP)) {
        extern void rwkv_q4k_single(int, float *, size_t, const void *, size_t, const void *, size_t, int);
        extern void rwkv_q6k_single(int, float *, size_t, const void *, size_t, const void *, size_t, int);
        vec_dot = type == GGML_TYPE_Q4_K ? rwkv_q4k_single : rwkv_q6k_single;
    }
#endif]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "ARM dot product entry changed in pinned ggml")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    file(CONFIGURE OUTPUT "${pair_dir}/ggml-cpu.c" CONTENT "${code}" @ONLY NEWLINE_STYLE LF)
    set_source_files_properties("${input}" TARGET_DIRECTORY ggml-cpu PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(ggml-cpu PRIVATE "${pair_dir}/ggml-cpu.c")

    set(input "${ll}/ggml/src/ggml-cpu/arch/arm/quants.c")
    file(READ "${input}" code)
    string(REPLACE "\r\n" "\n" code "${code}")
    set(needle [==[}
#endif

void ggml_vec_dot_q4_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#ifdef __ARM_FEATURE_MATMUL_INT8
    assert((nrc == 2) || (nrc == 1));]==])
    set(replacement [==[}
#endif

#include "arm_k_dot.h"

void ggml_vec_dot_q4_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
#if defined(__ANDROID__) && defined(__aarch64__) && !defined(__ARM_FEATURE_MATMUL_INT8)
    if(nrc==2) { rwkv_q4k_two_cols(n,s,bs,vx,bx,vy,by);return; }
#endif
    assert(n % QK_K == 0);
#ifdef __ARM_FEATURE_MATMUL_INT8
    assert((nrc == 2) || (nrc == 1));]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Unexpected pinned quants.c layout. Disable RWKV_MOBILE_CPU_PAIR or revalidate the capture hook.")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    set(needle [==[void ggml_vec_dot_q6_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {]==])
    set(replacement [==[void ggml_vec_dot_q6_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
#if defined(__ANDROID__) && defined(__aarch64__) && !defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) { rwkv_q6k_rows(n,s,bs,vx,bx,vy,by); return; }
#endif]==])
    string(FIND "${code}" "${needle}" offset)
    if (offset LESS 0)
        message(FATAL_ERROR "Q6_K ARM entry changed in pinned ggml")
    endif()
    string(REPLACE "${needle}" "${replacement}" code "${code}")
    rwkv_pair_q8k(code)
    file(CONFIGURE OUTPUT "${pair_dir}/quants.c" CONTENT "${code}" @ONLY NEWLINE_STYLE LF)
    set_source_files_properties("${input}" TARGET_DIRECTORY ggml-cpu PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(ggml-cpu PRIVATE "${pair_dir}/quants.c")

endfunction()
