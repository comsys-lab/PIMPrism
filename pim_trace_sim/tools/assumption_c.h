#ifndef ASSUMPTION_C_H
#define ASSUMPTION_C_H
#include "pim_function.h"

enum CFormat { C_MXINT8, C_E4M3, C_E5M2, C_E2M3, C_E3M2, C_E2M1,
               C_NVFP4, C_INT8, C_FORMAT_COUNT };
typedef struct {
    enum CFormat format;
    int bits, elements_per_column, element_columns, blocks_per_column;
    int size, size_per_bank, mode, row, rows, metadata_row;
} CSource;

int c_source_alloc(PIM_MANAGER *manager, CSource *source,
                   enum CFormat format, int size, int mode);
uint64_t c_element_address(const CSource *source, int bank, int element);
uint64_t c_scale_address(const CSource *source, int bank, int element);
uint64_t c_bf16_address(const PIM_BUFFER *buffer, int bank, int element);
uint16_t c_decode_bf16(enum CFormat format, unsigned code,
                       unsigned scale, float global_scale);
int c_convert(PIM_MANAGER *manager, const CSource *source,
              const PIM_BUFFER *destination);
#if defined(C_FAST_CONVERT) && C_FAST_CONVERT
uint16_t c_decode_bf16_fast(enum CFormat format, unsigned code,
                            unsigned scale, float global_scale);
#endif
#endif
