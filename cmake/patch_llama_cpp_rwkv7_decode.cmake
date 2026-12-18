# The view and its graph-reuse guard must be installed together. Verify both
# pinned inputs and both replacement hashes before writing either source.
function(rwkv_mobile_patch_llama_cpp_rwkv7_decode source_dir)
    set(write0 FALSE)
    set(write1 FALSE)
    set(path0 "${source_dir}/llama-graph.cpp")
    file(READ "${path0}" code0)
    string(REPLACE "\r\n" "\n" code0 "${code0}")
    string(SHA256 before "${code0}")
    if(before STREQUAL "e010dfb85df9610e3d76f972277eec0bc87d216d98b5880a8932528661381b3f")
        string(REPLACE [=[    res &= rs_z == mctx->get_rs_z();]=]
            [=[    res &= rs_z == mctx->get_rs_z();

    // A directly viewed WKV state cannot follow a later slot remap.
    // Keep the normal graph when the source is dynamic or newly cleared.
    if (res && params.arch == LLM_ARCH_RWKV7 && params.ubatch.n_tokens == 1 &&
        mctx->get_n_rs() == 1 && rs_z < 0) {
        res = mctx->get_head() < mctx->get_size() &&
              mctx->s_copy(0) == static_cast<int32_t>(mctx->get_head());
    }]=] code0 "${code0}")
        string(REPLACE [=[    return build_rs(s, inp->s_copy_main, inp->s_copy_extra, state_size, n_seqs,]=]
            [=[    // A single resident FP32 matrix can feed WKV7 directly. Its writeback
    // depends on this read. Token shifts must still be snapshotted, because
    // their writeback can precede the channel mix in the scheduled graph.
    if (arch == LLM_ARCH_RWKV7 && ubatch.n_tokens == 1 && n_seqs == 1 &&
        state_size == static_cast<int32_t>(hparams.n_embd_s()) &&
        state_size != static_cast<int32_t>(hparams.n_embd_r()) &&
        s->type == GGML_TYPE_F32 && s->ne[0] == state_size && ggml_is_contiguous(s) &&
        kv_state->get_n_rs() == 1 && kv_state->get_rs_z() < 0 &&
        kv_state->get_head() < kv_state->get_size() &&
        kv_state->s_copy(0) == static_cast<int32_t>(kv_state->get_head())) {
        return ggml_view_2d(ctx0, s, state_size, 1, s->nb[1], kv_state->get_head() * s->nb[1]);
    }

    return build_rs(s, inp->s_copy_main, inp->s_copy_extra, state_size, n_seqs,]=] code0 "${code0}")
        set(write0 TRUE)
    endif()
    string(SHA256 after "${code0}")
    if(NOT after STREQUAL "5a6ab7c6b0168caf27e39e787b1d70ec3b1441a6a6aee91ac063fe5ec39d31e8")
        message(FATAL_ERROR "Unexpected pinned llama.cpp llama-graph.cpp for RWKV7 decode")
    endif()

    set(path1 "${source_dir}/models/rwkv7.cpp")
    file(READ "${path1}" code1)
    string(REPLACE "\r\n" "\n" code1 "${code1}")
    string(SHA256 before "${code1}")
    if(before STREQUAL "7253d6e97b7df5c3df393aabd3c4c5574b85903f248705288550cc0f81774ec8")
        string(REPLACE [=[        ggml_tensor * x_prev = ggml_concat(]=]
            [=[        // At decode there is no prefix to append to either one-token shift.
        ggml_tensor * x_prev = n_seq_tokens == 1 && n_seqs == 1 ? att_shift : ggml_concat(]=] code1 "${code1}")
        string(REPLACE [=[        x_prev = ggml_concat(]=]
            [=[        x_prev = n_seq_tokens == 1 && n_seqs == 1 ? ffn_shift : ggml_concat(]=] code1 "${code1}")
        set(write1 TRUE)
    endif()
    string(SHA256 after "${code1}")
    if(NOT after STREQUAL "78a1ae99e8e3d32207e78173c91f2ab7e221acdd971d2e9d62dd933ea81bd00f")
        message(FATAL_ERROR "Unexpected pinned llama.cpp models/rwkv7.cpp for RWKV7 decode")
    endif()

    foreach(i RANGE 0 1)
        if(write${i})
            file(CONFIGURE OUTPUT "${path${i}}" CONTENT "${code${i}}" @ONLY NEWLINE_STYLE LF)
        endif()
    endforeach()
endfunction()
