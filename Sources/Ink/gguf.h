// Minimal GGUF v3 reader: header, metadata (scalars and strings kept, arrays skipped
// except their location) and the tensor directory. Tensor data stays in the mmap.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    GGUF_TYPE_F32 = 0, GGUF_TYPE_F16 = 1, GGUF_TYPE_Q4_0 = 2, GGUF_TYPE_Q4_1 = 3,
    GGUF_TYPE_Q5_0 = 6, GGUF_TYPE_Q5_1 = 7, GGUF_TYPE_Q8_0 = 8, GGUF_TYPE_Q8_1 = 9,
    GGUF_TYPE_Q2_K = 10, GGUF_TYPE_Q3_K = 11, GGUF_TYPE_Q4_K = 12, GGUF_TYPE_Q5_K = 13,
    GGUF_TYPE_Q6_K = 14, GGUF_TYPE_Q8_K = 15, GGUF_TYPE_IQ2_XXS = 16, GGUF_TYPE_IQ4_NL = 20,
    GGUF_TYPE_BF16 = 30, GGUF_TYPE_Q2_0 = 42, GGUF_TYPE_TQ1_5 = 43,
};

typedef struct {
    char name[96];
    uint32_t n_dims;
    uint64_t ne[4];      // ne[0] is the fastest-varying (row length)
    uint32_t type;
    uint64_t offset;     // from the start of the file
    uint64_t size;       // bytes
} gguf_tensor;

typedef struct {
    char key[96];
    uint32_t type;       // GGUF value type (8 = string, 9 = array, ...)
    union { uint64_t u; int64_t i; double f; } v;
    const char *str;     // for strings: points into the mmap (not NUL-terminated)
    uint64_t str_len;
    uint32_t arr_type;   // for arrays
    uint64_t arr_len;
    const uint8_t *arr_data;  // first element, in the mmap
} gguf_kv;

typedef struct {
    int fd;
    const uint8_t *base;
    size_t size;
    uint64_t n_tensors, n_kv;
    gguf_tensor *tensors;
    gguf_kv *kvs;
    uint64_t data_offset;
} gguf_file;

int gguf_open(gguf_file *f, const char *path, char *err, size_t errlen);
void gguf_close(gguf_file *f);
const gguf_tensor *gguf_find(const gguf_file *f, const char *name);
const gguf_kv *gguf_find_kv(const gguf_file *f, const char *key);
const char *gguf_type_name(uint32_t type);
// Bytes per row of ne0 elements, or 0 for unsupported types.
uint64_t gguf_row_bytes(uint32_t type, uint64_t ne0);

#ifdef __cplusplus
}
#endif
