# ggml's x86 Q6_K dot product normally handles one pair of vectors.
# Compile a private copy of its dispatcher with an optional multi-row path.
# Never modify a caller's llama.cpp checkout or cache.
function(rwkv_mobile_enable_q6k_avx2)
    if(NOT TARGET ggml-cpu OR NOT GGML_CPU_REPACK OR NOT GGML_AVX2 OR
       NOT GGML_FMA OR NOT GGML_F16C OR GGML_NATIVE OR GGML_AVX512 OR
       GGML_CPU_ALL_VARIANTS OR GGML_BACKEND_DL OR GGML_CUDA OR GGML_VULKAN OR
       RWKV_MOBILE_LLAMACPP_SELECTIVE_AVX512)
        return()
    endif()
    get_target_property(ggml_dir ggml-cpu SOURCE_DIR)
    if(NOT CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$")
        return()
    endif()
    set(cpu "${ggml_dir}/ggml-cpu")
    set(hashes
        fe414eacf8731d362c90be8eb284de18f6b599ebd64f9d0e62ce3be39ccb9a8c
        e17d07fd1e99daa77ca070286b8c984d69043c06de347c314ae92a80a7285294
        33667042e675da25d8ea0c6d5d0999506f1edfce2b7d97c2d78830ac5fb3fa46)
    foreach(file IN ITEMS ggml-cpu.c arch/x86/quants.c ../ggml-common.h)
        list(POP_FRONT hashes expected)
        if(NOT EXISTS "${cpu}/${file}")
            return()
        endif()
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${cpu}/${file}")
        file(READ "${cpu}/${file}" contents)
        string(REPLACE "\r\n" "\n" contents "${contents}")
        string(SHA256 digest "${contents}")
        if(NOT digest STREQUAL expected)
            message(STATUS "Using upstream Q6_K kernels: unrecognized ${file}")
            return()
        endif()
        if(file STREQUAL "ggml-cpu.c")
            set(dispatch "${contents}")
        endif()
    endforeach()

    # First occurrence belongs to mul_mat. Leave mul_mat_id untouched.
    set(loop "    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {")
    string(FIND "${dispatch}" "${loop}" offset)
    if(offset LESS 0)
        return()
    endif()
    string(SUBSTRING "${dispatch}" 0 ${offset} before)
    string(LENGTH "${loop}" width)
    math(EXPR offset "${offset}+${width}")
    string(SUBSTRING "${dispatch}" ${offset} -1 after)
    string(REPLACE "static void ggml_compute_forward_mul_mat_one_chunk("
        "#include \"q6k_avx2.h\"\n\nstatic void ggml_compute_forward_mul_mat_one_chunk("
        before "${before}")
    set(hook [=[
    int64_t first_token = ir1_start;
    if (type == GGML_TYPE_Q6_K && vec_dot_type == GGML_TYPE_Q8_K && num_rows_per_vec_dot == 1 &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 && ne00 % QK_K == 0 &&
        ne00 > 0 && ne00 <= INT_MAX && nb0 == sizeof(float) && nb1 % sizeof(float) == 0 &&
        src1_col_stride == (ne00 / QK_K) * sizeof(block_q8_K) &&
        nb01 == (ne00 / QK_K) * sizeof(block_q6_K)) {
        first_token = rwkv_q6_compute((int)(ne00 / QK_K), src0->data, wdata, dst->data,
                                      nb1 / sizeof(float), ir0_start, ir0_end, ir1_start, ir1_end, ne1);
    }
    for (int64_t iir1 = first_token; iir1 < ir1_end; iir1 += blck_1) {]=])
    set(generated "${CMAKE_CURRENT_BINARY_DIR}/rwkv-kernels/ggml-cpu.c")
    set(kernels "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/backends/llama_cpp")
    file(CONFIGURE OUTPUT "${generated}" CONTENT "${before}${hook}${after}" @ONLY NEWLINE_STYLE LF)
    set_source_files_properties("${cpu}/ggml-cpu.c" DIRECTORY "${ggml_dir}" PROPERTIES HEADER_FILE_ONLY TRUE)
    target_include_directories(ggml-cpu PRIVATE "${kernels}")
    target_sources(ggml-cpu PRIVATE "${generated}")
    if(BUILD_EXAMPLES)
        add_executable(test_q6k_avx2 EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../examples/test_q6k_avx2.cpp")
        target_include_directories(test_q6k_avx2 PRIVATE "${kernels}" "${cpu}" "${ggml_dir}" "${ggml_dir}/../include")
        target_compile_options(test_q6k_avx2 PRIVATE -mavx2 -mfma -mf16c)
        target_link_libraries(test_q6k_avx2 PRIVATE ggml-cpu)
    endif()
    message(STATUS "Enabled exact AVX2 Q6_K tiles")
endfunction()
