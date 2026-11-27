/*
 * Low-bit format codec and conversion path for PIM (Assumption C / M3).
 *
 * Transfers the 8 low-bit formats (MXINT8, MXFP8-E4M3, MXFP8-E5M2,
 * MXFP6-E2M3, MXFP6-E3M2, MXFP4-E2M1, NVFP4, INT8) onto the guest library.
 * Supports double-precision arithmetic decode, integer fast decode,
 * and lookup-table decode.
 */

#ifndef __GEM5_PIM_PIM_CODEC_H__
#define __GEM5_PIM_PIM_CODEC_H__

#include <stdint.h>
#include <stddef.h>

#include <gem5/pim/pim_layout.h>

#ifdef __cplusplus
extern "C" {
#endif

enum pim_cformat {
    PIM_C_MXINT8 = 0,
    PIM_C_E4M3 = 1,
    PIM_C_E5M2 = 2,
    PIM_C_E2M3 = 3,
    PIM_C_E3M2 = 4,
    PIM_C_E2M1 = 5,
    PIM_C_NVFP4 = 6,
    PIM_C_INT8 = 7,
    PIM_C_FORMAT_COUNT = 8,
};

typedef struct pim_csource {
    enum pim_cformat format;
    int bits;
    int elements_per_column;
    int element_columns;
    int blocks_per_column;
    int epc_shift;
    int epc_mask;
    int size;
    int size_per_bank;
    int mode; /* 0: all 16 banks, 2: bank 0 */
    int row;
    int rows;
    int metadata_row;
} pim_csource_t;

/* Layout properties per format */
int pim_c_format_bits(enum pim_cformat format);
int pim_c_elements_per_column(enum pim_cformat format);
int pim_c_element_columns(enum pim_cformat format);
int pim_c_blocks_per_column(enum pim_cformat format);

/* Source allocator / layout initializer */
int pim_c_source_init(pim_csource_t *s, enum pim_cformat format, int size,
                      int mode, int start_row, int *next_row);

/* Physical byte offset generators (relative to pim_region_base()) */
uint64_t pim_c_bank_offset(int bank, int row, int col);
uint64_t pim_c_element_offset(const pim_csource_t *s, int bank, int element);
uint64_t pim_c_scale_offset(const pim_csource_t *s, int bank, int element);
uint64_t pim_c_bf16_offset(uint32_t row_idx, int bank, int element);

/* Decode one element code to BF16 (arithmetic double-precision reference) */
uint16_t pim_c_decode_bf16(enum pim_cformat format, unsigned code,
                           unsigned scale, float global_scale);

/* Decode one element code to BF16 (fast integer arithmetic) */
uint16_t pim_c_decode_bf16_fast(enum pim_cformat format, unsigned code,
                                unsigned scale, float global_scale);

/* Conversion routine: converts source to destination BF16 row.
 * bank_begin .. bank_end specifies the bank range (M3-4).
 * If bank_end <= 0, converts all banks for s->mode (0..16 or 0..1). */
int pim_c_convert_range(uint8_t *base, const pim_csource_t *s, uint32_t dst_row,
                        int bank_begin, int bank_end);
int pim_c_convert(uint8_t *base, const pim_csource_t *s, uint32_t dst_row);

/* Extended conversion routine with decode method selection (M6-1, M7-3).
 * lut_mode == 0: fast arithmetic decode
 * lut_mode == 1: LUT table lookup decode
 * lut_mode == 2: RVV 1.0 vector accelerated decode */
int pim_c_convert_range_ext(uint8_t *base, const pim_csource_t *s, uint32_t dst_row,
                            int bank_begin, int bank_end, int lut_mode);

/* RVV 1.0 vector accelerated conversion routine (M7).
 * Converts source low-bit operands to destination BF16 row across bank_begin..bank_end.
 * If bank_end <= 0, converts all banks for s->mode (0..16 or 0..1). */
int pim_c_convert_range_rvv(uint8_t *base, const pim_csource_t *s, uint32_t dst_row,
                            int bank_begin, int bank_end);

/* Pre-build LUT tables for format and global scale (M6-1). */
void pim_c_lut_build(enum pim_cformat format, float global_scale);


#ifdef __cplusplus
}
#endif

#endif /* __GEM5_PIM_PIM_CODEC_H__ */
