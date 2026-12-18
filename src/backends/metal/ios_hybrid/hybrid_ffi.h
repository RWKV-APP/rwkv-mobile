#pragma once
#include <stdint.h>
extern "C" {
int rwkv_air_mlx_initialize(void);
void *rwkv_air_mlx_model_load(const char *path);
void rwkv_air_mlx_model_release(void *handle);
int rwkv_air_mlx_model_get_config(
    void *handle,
    int32_t *vocab_size,
    int32_t *hidden_size,
    int32_t *head_dim,
    int32_t *num_layers
);
int rwkv_air_mlx_model_eval(
    void *handle,
    const int32_t *ids,
    int32_t ids_length,
    float *logits
);
int32_t rwkv_air_mlx_cache_get_size(void *handle);
int32_t rwkv_air_mlx_cache_read_slot(
    void *handle,
    int32_t slot,
    void *buffer,
    int32_t buffer_size
);
int rwkv_air_mlx_cache_write_slot(
    void *handle,
    int32_t slot,
    const void *buffer,
    int32_t buffer_size
);
int rwkv_air_mlx_cache_zero_slot(
    void *handle,
    int32_t slot
);
int32_t rwkv_mlx_draft_pairs_v1(void *);
int64_t rwkv_air_pair_count(void *);
void *rwkv_mlx_matrix_view_v1(void *, const char *, int64_t, int64_t, int32_t);
}
