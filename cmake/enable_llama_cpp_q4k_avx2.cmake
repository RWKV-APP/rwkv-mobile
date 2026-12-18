# Redirect only the two callers in ggml's repack dispatch translation unit.
# Keep the stock functions available for differential tests and fallback.
function(rwkv_mobile_enable_q4k_avx2)
    if (NOT TARGET ggml-cpu OR NOT GGML_CPU_REPACK OR NOT GGML_AVX2 OR
        NOT GGML_FMA OR NOT GGML_F16C OR GGML_NATIVE OR GGML_AVX512 OR
        GGML_CPU_ALL_VARIANTS OR GGML_BACKEND_DL OR GGML_CUDA OR GGML_VULKAN OR
        RWKV_MOBILE_LLAMACPP_SELECTIVE_AVX512 OR
        NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
        return()
    endif()

    get_target_property(ggml_dir ggml-cpu SOURCE_DIR)
    set(cpu "${ggml_dir}/ggml-cpu")
    # A different packing contract or FP accumulation order must be re-tested.
    set(hashes
        b3a1d6953fc61f2a4088337384166fb5102db617afe37a4b92f7cf07992a9f8a
        c69735f83caf854172cac78eed2cbc022ef81c077e5f6aca55a49d3404a02331
        fe472315b4106400d7890fca308659c74bcdedad1b011a9ba60c02dcd5bef57b)
    foreach(file IN ITEMS repack.cpp arch/x86/repack.cpp repack.h)
        list(POP_FRONT hashes expected)
        if (NOT EXISTS "${cpu}/${file}")
            return()
        endif()
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${cpu}/${file}")
        file(READ "${cpu}/${file}" contents)
        string(REPLACE "\r\n" "\n" contents "${contents}")
        string(SHA256 digest "${contents}")
        if (NOT digest STREQUAL expected)
            message(STATUS "Using upstream Q4_K kernels: unrecognized ${file}")
            return()
        endif()
        if(file STREQUAL "repack.cpp")
            set(repack "${contents}")
        endif()
    endforeach()

    set(dispatch "${cpu}/repack.cpp")
    if (RWKV_MOBILE_CPU_PAIR)
        set(RWKV_MOBILE_HAS_VERIFY4 TRUE PARENT_SCOPE)
        add_compile_definitions(RWKV_CPU_HAS_Q4K_VERIFY4)
        set(hook [==[        // If there are more than three rows in src1, use gemm; otherwise, use gemv.]==])
        string(FIND "${repack}" "${hook}" pos)
        if (pos LESS 0)
            message(FATAL_ERROR "The pinned Q4_K dispatch has changed")
        endif()
        string(REPLACE "${hook}" [==[        if (nrows == 2 && std::is_same<BLOC_TYPE, block_q4_K>::value && INTER_SIZE == 8 && NB_COLS == 8 && PARAM_TYPE == GGML_TYPE_Q8_K &&
            nb0 == sizeof(float) && ne00 % QK_K == 0 && ncols % 8 == 0 &&
            src1_col_stride == (size_t) (ne00 / QK_K) * sizeof(block_q8_K)) {
            rwkv_q4k_verify_two(ne00, (float *) dst_ptr + src0_start, nb1 / nb0,
                                src0_ptr + src0_start * nb01, src1_ptr, ncols);
            return;
        }
        if (nrows == 3 && std::is_same<BLOC_TYPE, block_q4_K>::value && INTER_SIZE == 8 && NB_COLS == 8 && PARAM_TYPE == GGML_TYPE_Q8_K &&
            nb0 == sizeof(float) && ne00 % QK_K == 0 && ncols % 8 == 0 &&
            src1_col_stride == (size_t) (ne00 / QK_K) * sizeof(block_q8_K)) {
            rwkv_q4k_verify_three(ne00, (float *) dst_ptr + src0_start, nb1 / nb0,
                                src0_ptr + src0_start * nb01, src1_ptr, ncols);
            return;
        }
        if (nrows == 4 && ne11 == 4 && PrefixRows::get(dst,4) && std::is_same<BLOC_TYPE, block_q4_K>::value && INTER_SIZE == 8 && NB_COLS == 8 && PARAM_TYPE == GGML_TYPE_Q8_K &&
            nb0 == sizeof(float) && ne00 % QK_K == 0 && ncols % 8 == 0 &&
            src1_col_stride == (size_t) (ne00 / QK_K) * sizeof(block_q8_K)) {
            if (rwkv_verify_four(ne00, (float *) dst_ptr + src0_start, nb1 / nb0,
                                src0_ptr + src0_start * nb01, src1_ptr, ncols))
                return;
        }
        // If there are more than three rows in src1, use gemm; otherwise, use gemv.]==] repack "${repack}")
        string(PREPEND repack [==[#include <type_traits>
#include <cstddef>
#include "row_capture.h"
extern "C" bool rwkv_verify_four(int,float *,size_t,const void *,const void *,int);
extern "C" void rwkv_q4k_verify_two(int,float *,size_t,const void *,const void *,int);
extern "C" void rwkv_q4k_verify_three(int,float *,size_t,const void *,const void *,int);
]==])
        set(dispatch "${CMAKE_CURRENT_BINARY_DIR}/rwkv-kernels/repack.cpp")
        set_source_files_properties("${cpu}/repack.cpp" DIRECTORY "${ggml_dir}" PROPERTIES HEADER_FILE_ONLY TRUE)
        file(CONFIGURE OUTPUT "${dispatch}" CONTENT "${repack}" @ONLY NEWLINE_STYLE LF)
    endif()
    set(kernel "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/backends/llama_cpp/q4k_avx2.cpp")
    if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 14)
        # Only change how the existing eight-column trait stores the nibbles.
        # Q8_K activations, scales and the original ggml source stay intact.
        set(writer "return repack_q4_K_to_q4_K_8_bl(t, 8, data, data_size);")
        string(FIND "${repack}" "${writer}" pos)
        if(pos LESS 0)
            return()
        endif()
        string(REPLACE "${writer}"
            "return repack_q4_K_to_q4_K_8_bl(t, rwkv_q4k_interleave(), data, data_size);"
            repack "${repack}")
        set(dispatch "${CMAKE_CURRENT_BINARY_DIR}/rwkv-kernels/repack.cpp")
        file(CONFIGURE OUTPUT "${dispatch}" CONTENT
            "extern \"C\" int rwkv_q4k_interleave();\n${repack}" @ONLY NEWLINE_STYLE LF)
        set_source_files_properties("${cpu}/repack.cpp" DIRECTORY "${ggml_dir}" PROPERTIES HEADER_FILE_ONLY TRUE)
        set_property(SOURCE "${kernel}" DIRECTORY "${ggml_dir}" APPEND PROPERTY COMPILE_DEFINITIONS RWKV_Q4K_PACK4)
    endif()

    set_property(SOURCE "${dispatch}" DIRECTORY "${ggml_dir}" APPEND PROPERTY
        COMPILE_DEFINITIONS ggml_gemv_q4_K_8x8_q8_K=rwkv_q4k_gemv ggml_gemm_q4_K_8x8_q8_K=rwkv_q4k_gemm)
    if(NOT dispatch STREQUAL "${cpu}/repack.cpp")
        target_sources(ggml-cpu PRIVATE "${dispatch}")
    endif()
    target_sources(ggml-cpu PRIVATE "${kernel}")
    if (BUILD_EXAMPLES)
        add_executable(test_q4k_avx2 EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../examples/test_q4k_avx2.cpp")
        target_include_directories(test_q4k_avx2 PRIVATE "${cpu}" "${ggml_dir}" "${ggml_dir}/../include")
        target_link_libraries(test_q4k_avx2 PRIVATE ggml-cpu)
        if (RWKV_MOBILE_CPU_PAIR)
            add_executable(test_q4k_verify_two EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../examples/test_q4k_verify_two.cpp")
            target_include_directories(test_q4k_verify_two PRIVATE "${cpu}" "${ggml_dir}" "${ggml_dir}/../include")
            target_link_libraries(test_q4k_verify_two PRIVATE ggml-cpu)
        endif()
    endif()
    message(STATUS "Enabled exact AVX2 Q4_Kx8 kernels")
endfunction()
