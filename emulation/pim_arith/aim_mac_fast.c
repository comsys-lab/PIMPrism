/*
 * Bit-exact C/OpenMP accelerator for AiM bank_mac, matrix multiplication,
 * and MX / NVFP4 block quantization + BF16 conversion.
 * Matches emulation/pim_arith/aim_mac.py, mx_codec.py, and assumption_c.py bit-for-bit.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef __int128 int128_t;
typedef unsigned __int128 uint128_t;

static inline int bit_length_u128(uint128_t x) {
    if (x == 0) return 0;
    uint64_t hi = (uint64_t)(x >> 64);
    if (hi != 0) {
        return 128 - __builtin_clzll(hi);
    }
    uint64_t lo = (uint64_t)x;
    return 64 - __builtin_clzll(lo);
}

static inline void round_to_width(
    int128_t sig, int32_t exp, int width, int to_nearest_even,
    int64_t *out_sig, int32_t *out_exp
) {
    if (sig == 0) {
        *out_sig = 0;
        *out_exp = exp;
        return;
    }
    int sign = (sig < 0) ? -1 : 1;
    uint128_t mag = (sig < 0) ? (uint128_t)(-sig) : (uint128_t)sig;
    int bl = bit_length_u128(mag);
    int excess = bl - width;
    if (excess <= 0) {
        *out_sig = (int64_t)sig;
        *out_exp = exp;
        return;
    }
    if (to_nearest_even) {
        uint128_t mask = (((uint128_t)1) << excess) - 1;
        uint128_t dropped = mag & mask;
        mag >>= excess;
        uint128_t half = ((uint128_t)1) << (excess - 1);
        if (dropped > half || (dropped == half && (mag & 1))) {
            mag += 1;
        }
    } else {
        mag >>= excess;
    }
    int64_t res = (int64_t)mag;
    *out_sig = (sign < 0) ? -res : res;
    *out_exp = exp + excess;
}

static inline void aim_add(
    int64_t am, int32_t ae,
    int64_t tm, int32_t te,
    int width, int to_nearest_even,
    int64_t *out_m, int32_t *out_e
) {
    if (am == 0) {
        round_to_width((int128_t)tm, te, width, to_nearest_even, out_m, out_e);
        return;
    }
    if (tm == 0) {
        *out_m = am;
        *out_e = ae;
        return;
    }
    int32_t diff = ae - te;
    if (diff >= 0) {
        if (diff <= 64) {
            int128_t total = (((int128_t)am) << diff) + (int128_t)tm;
            round_to_width(total, te, width, to_nearest_even, out_m, out_e);
        } else {
            int32_t sticky = (tm < 0) ? -1 : 1;
            int128_t total = (((int128_t)am) << 64) + (int128_t)sticky;
            int64_t rm;
            int32_t re;
            round_to_width(total, ae - 64, width, to_nearest_even, &rm, &re);
            *out_m = rm;
            *out_e = re;
        }
    } else {
        int32_t rdiff = -diff;
        if (rdiff <= 64) {
            int128_t total = (int128_t)am + (((int128_t)tm) << rdiff);
            round_to_width(total, ae, width, to_nearest_even, out_m, out_e);
        } else {
            int32_t sticky = (am < 0) ? -1 : 1;
            int128_t total = (((int128_t)tm) << 64) + (int128_t)sticky;
            int64_t rm;
            int32_t re;
            round_to_width(total, te - 64, width, to_nearest_even, &rm, &re);
            *out_m = rm;
            *out_e = re;
        }
    }
}

void bank_mac_predecoded_one(
    const int8_t *sa, const int32_t *ma, const int32_t *ea,
    const int8_t *sb, const int32_t *mb, const int32_t *eb,
    const int32_t *scale_log2,
    int K, int lanes, int tree_mantissa_bits, int accumulators,
    int acc_mantissa_bits, int rne,
    int64_t *out_sig, int32_t *out_exp
) {
    int64_t acc_m[8] = {0};
    int32_t acc_e[8] = {0};
    int n_passes = (K + lanes - 1) / lanes;

    int64_t prod_m[64];
    int32_t prod_e[64];

    for (int p = 0; p < n_passes; ++p) {
        int lo = p * lanes;
        int hi = lo + lanes;
        if (hi > K) hi = K;
        int count = hi - lo;

        int has_nz = 0;
        int32_t ex_max = -2147483647;
        for (int i = 0; i < count; ++i) {
            int idx = lo + i;
            int64_t m = (int64_t)ma[idx] * (int64_t)mb[idx];
            if (m != 0) {
                if (sa[idx] ^ sb[idx]) m = -m;
                int32_t e = ea[idx] + eb[idx];
                prod_m[i] = m;
                prod_e[i] = e;
                if (!has_nz || e > ex_max) {
                    ex_max = e;
                    has_nz = 1;
                }
            } else {
                prod_m[i] = 0;
                prod_e[i] = 0;
            }
        }

        int64_t total = 0;
        int32_t base = 0;
        if (has_nz) {
            base = ex_max - tree_mantissa_bits;
            for (int i = 0; i < count; ++i) {
                int64_t m = prod_m[i];
                if (m == 0) continue;
                int32_t e = prod_e[i];
                if (e >= base) {
                    total += (m << (e - base));
                } else {
                    int shift = base - e;
                    if (shift < 63) {
                        int64_t mag = (m < 0) ? -m : m;
                        mag >>= shift;
                        total += (m < 0) ? -mag : mag;
                    }
                }
            }
        }
        if (scale_log2 != NULL) {
            base += scale_log2[p];
        }
        int slot = p % accumulators;
        aim_add(acc_m[slot], acc_e[slot], total, base, acc_mantissa_bits, rne,
                &acc_m[slot], &acc_e[slot]);
    }

    int64_t final_m = 0;
    int32_t final_e = 0;
    for (int a = 0; a < accumulators; ++a) {
        aim_add(final_m, final_e, acc_m[a], acc_e[a], acc_mantissa_bits, rne,
                &final_m, &final_e);
    }
    *out_sig = final_m;
    *out_exp = final_e;
}

static inline void bank_mac_signed_one(
    const int32_t *sma, const int32_t *ea,
    const int32_t *smb, const int32_t *eb,
    int K, int lanes, int tree_mantissa_bits, int accumulators,
    int acc_mantissa_bits, int rne,
    int64_t *out_sig, int32_t *out_exp
) {
    int64_t acc_m[8] = {0};
    int32_t acc_e[8] = {0};
    int n_passes = (K + lanes - 1) / lanes;

    int64_t prod_m[64];
    int32_t prod_e[64];

    for (int p = 0; p < n_passes; ++p) {
        int lo = p * lanes;
        int hi = lo + lanes;
        if (hi > K) hi = K;
        int count = hi - lo;

        int has_nz = 0;
        int32_t ex_max = -2147483647;
        for (int i = 0; i < count; ++i) {
            int idx = lo + i;
            int64_t m = (int64_t)sma[idx] * (int64_t)smb[idx];
            prod_m[i] = m;
            if (m != 0) {
                int32_t e = ea[idx] + eb[idx];
                prod_e[i] = e;
                if (!has_nz || e > ex_max) {
                    ex_max = e;
                    has_nz = 1;
                }
            }
        }

        int64_t total = 0;
        int32_t base = 0;
        if (has_nz) {
            base = ex_max - tree_mantissa_bits;
            for (int i = 0; i < count; ++i) {
                int64_t m = prod_m[i];
                if (m == 0) continue;
                int32_t e = prod_e[i];
                if (e >= base) {
                    total += (m << (e - base));
                } else {
                    int shift = base - e;
                    if (shift < 63) {
                        int64_t mag = (m < 0) ? -m : m;
                        mag >>= shift;
                        total += (m < 0) ? -mag : mag;
                    }
                }
            }
        }
        int slot = p % accumulators;
        aim_add(acc_m[slot], acc_e[slot], total, base, acc_mantissa_bits, rne,
                &acc_m[slot], &acc_e[slot]);
    }

    int64_t final_m = 0;
    int32_t final_e = 0;
    for (int a = 0; a < accumulators; ++a) {
        aim_add(final_m, final_e, acc_m[a], acc_e[a], acc_mantissa_bits, rne,
                &final_m, &final_e);
    }
    *out_sig = final_m;
    *out_exp = final_e;
}

void aim_linear_codes_batch(
    const uint16_t *A, const uint16_t *W,
    const int8_t *lut_sign, const int32_t *lut_man, const int32_t *lut_exp,
    int B, int N, int K,
    int lanes, int tree_mantissa_bits, int accumulators, int acc_mantissa_bits, int rne,
    int64_t *out_sig, int32_t *out_exp, float *out_fp32
) {
    int32_t *sma = (int32_t *)malloc((size_t)B * K * sizeof(int32_t));
    int32_t *ea  = (int32_t *)malloc((size_t)B * K * sizeof(int32_t));

    int32_t *smw = (int32_t *)malloc((size_t)N * K * sizeof(int32_t));
    int32_t *ew  = (int32_t *)malloc((size_t)N * K * sizeof(int32_t));

    #pragma omp parallel for
    for (size_t i = 0; i < (size_t)B * K; ++i) {
        uint16_t c = A[i];
        int32_t m = lut_man[c];
        sma[i] = lut_sign[c] ? -m : m;
        ea[i] = lut_exp[c];
    }

    #pragma omp parallel for
    for (size_t i = 0; i < (size_t)N * K; ++i) {
        uint16_t c = W[i];
        int32_t m = lut_man[c];
        smw[i] = lut_sign[c] ? -m : m;
        ew[i] = lut_exp[c];
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < B; ++b) {
        for (int n = 0; n < N; ++n) {
            int64_t sig = 0;
            int32_t exp = 0;
            bank_mac_signed_one(
                sma + (size_t)b * K, ea + (size_t)b * K,
                smw + (size_t)n * K, ew + (size_t)n * K,
                K, lanes, tree_mantissa_bits, accumulators, acc_mantissa_bits, rne,
                &sig, &exp
            );
            size_t idx = (size_t)b * N + n;
            if (out_sig) out_sig[idx] = sig;
            if (out_exp) out_exp[idx] = exp;
            if (out_fp32) {
                out_fp32[idx] = __builtin_ldexpf((float)sig, exp);
            }
        }
    }

    free(sma); free(ea);
    free(smw); free(ew);
}

/*
 * Fast OpenMP MX block quantizer + BF16 converter in C.
 * Matches torch_codec.quantize_mx_numpy bit-for-bit.
 */
static inline uint16_t encode_one_fast_c(
    double val,
    int width, int exponent_bits,
    const uint16_t *u_codes, const double *mids, const uint8_t *tie_up, int n_mids
) {
    if (val == 0.0) return 0;
    uint16_t sign = (val < 0.0) ? 1 : 0;
    double mag = (val < 0.0) ? -val : val;

    /* Binary search on mids[0 .. n_mids-1] */
    int lo = 0, hi = n_mids;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (mids[mid] < mag) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    int idx = lo;
    if (idx < n_mids && mag == mids[idx]) {
        if (tie_up[idx]) idx += 1;
    }
    uint16_t pos_code = u_codes[idx];
    if (exponent_bits == 0) {
        if (sign && pos_code != 0) {
            return (uint16_t)((-(int32_t)pos_code) & ((1 << width) - 1));
        }
        return pos_code;
    } else {
        return (uint16_t)((sign << (width - 1)) | pos_code);
    }
}

void quantize_mx_batch_c(
    const float *in_f32, size_t n_elems, int block_size,
    int width, int exponent_bits, int max_exp,
    const uint16_t *u_codes, const double *mids, const uint8_t *tie_up, int n_mids,
    const double *dec_lut, const uint16_t *conv_lut,
    uint16_t *out_bf16_codes, float *out_bf16_f32, float *out_dequant_f32,
    const float *bf16_dec_lut_f32
) {
    size_t n_blocks = n_elems / (size_t)block_size;

    #pragma omp parallel for schedule(static)
    for (size_t b = 0; b < n_blocks; ++b) {
        const float *blk = in_f32 + b * block_size;
        double peak = 0.0;
        for (int i = 0; i < block_size; ++i) {
            double a = fabs((double)blk[i]);
            if (a > peak) peak = a;
        }
        int32_t scale_exp = 0;
        double inv_unit = 0.0;
        double unit = 1.0;
        if (peak > 0.0) {
            int fexp = 0;
            frexp(peak, &fexp);
            int32_t raw_exp = (fexp - 1) - max_exp;
            if (raw_exp < -127) raw_exp = -127;
            if (raw_exp > 127) raw_exp = 127;
            scale_exp = raw_exp;
            unit = ldexp(1.0, scale_exp);
            inv_unit = ldexp(1.0, -scale_exp);
        }
        int biased_sc = scale_exp + 127;
        size_t base_idx = b * block_size;
        for (int i = 0; i < block_size; ++i) {
            double scaled = (peak > 0.0) ? ((double)blk[i] * inv_unit) : 0.0;
            uint16_t c = encode_one_fast_c(scaled, width, exponent_bits, u_codes, mids, tie_up, n_mids);
            uint16_t bf16_c = conv_lut[((size_t)c << 8) | (size_t)biased_sc];
            if (out_bf16_codes) out_bf16_codes[base_idx + i] = bf16_c;
            if (out_bf16_f32) out_bf16_f32[base_idx + i] = bf16_dec_lut_f32[bf16_c];
            if (out_dequant_f32) out_dequant_f32[base_idx + i] = (float)(dec_lut[c] * unit);
        }
    }
}

static inline uint16_t f32_to_bf16_rne_c(float val) {
    uint32_t u32;
    memcpy(&u32, &val, sizeof(uint32_t));
    uint32_t exp = (u32 >> 23) & 0xFF;
    uint32_t man = u32 & 0x7FFFFF;
    if (exp == 0xFF) {
        if (man != 0) return 0x7FC0;
        return (uint16_t)(((u32 >> 16) & 0x8000) | 0x7F80);
    }
    uint32_t bias = 0x7FFFU + ((u32 >> 16) & 1U);
    return (uint16_t)((u32 + bias) >> 16);
}

void quantize_nvfp4_batch_c(
    const float *in_f32, size_t n_elems, int block_size,
    const uint16_t *e4m3_u_codes, const double *e4m3_mids, const uint8_t *e4m3_tie_up, int e4m3_n_mids,
    const double *e4m3_dec_lut,
    const uint16_t *e2m1_u_codes, const double *e2m1_mids, const uint8_t *e2m1_tie_up, int e2m1_n_mids,
    const double *e2m1_dec_lut,
    const float *nvfp4_local_lut,
    const float *bf16_dec_lut_f32,
    uint16_t *out_bf16_codes, float *out_bf16_f32, float *out_dequant_f32
) {
    double peak = 0.0;
    #pragma omp parallel for reduction(max:peak) schedule(static)
    for (size_t i = 0; i < n_elems; ++i) {
        double a = fabs((double)in_f32[i]);
        if (a > peak) peak = a;
    }
    if (peak == 0.0) {
        if (out_bf16_codes) memset(out_bf16_codes, 0, n_elems * sizeof(uint16_t));
        if (out_bf16_f32) memset(out_bf16_f32, 0, n_elems * sizeof(float));
        if (out_dequant_f32) memset(out_dequant_f32, 0, n_elems * sizeof(float));
        return;
    }
    float encode_scale_f32 = (float)((double)(6 * 448) / peak);
    double encode_scale = (double)encode_scale_f32;
    float global_scale_f32 = 1.0f / encode_scale_f32;
    double global_scale = (double)global_scale_f32;

    size_t n_blocks = n_elems / (size_t)block_size;
    #pragma omp parallel for schedule(static)
    for (size_t b = 0; b < n_blocks; ++b) {
        const float *blk = in_f32 + b * block_size;
        double top = 0.0;
        for (int i = 0; i < block_size; ++i) {
            double a = fabs((double)blk[i]);
            if (a > top) top = a;
        }
        uint16_t sc_code = encode_one_fast_c(
            top * encode_scale / 6.0, 8, 4, e4m3_u_codes, e4m3_mids, e4m3_tie_up, e4m3_n_mids
        );
        double sc_val = e4m3_dec_lut[sc_code];
        size_t base_idx = b * block_size;
        for (int i = 0; i < block_size; ++i) {
            uint16_t c = 0;
            if (sc_val > 0.0) {
                c = encode_one_fast_c(
                    (double)blk[i] * encode_scale / sc_val, 4, 2,
                    e2m1_u_codes, e2m1_mids, e2m1_tie_up, e2m1_n_mids
                );
            }
            float local_prod = nvfp4_local_lut[((size_t)c << 8) | (size_t)sc_code];
            float prod_f32 = local_prod * global_scale_f32;
            uint16_t bf16_c = f32_to_bf16_rne_c(prod_f32);
            if (out_bf16_codes) out_bf16_codes[base_idx + i] = bf16_c;
            if (out_bf16_f32) out_bf16_f32[base_idx + i] = bf16_dec_lut_f32[bf16_c];
            if (out_dequant_f32) out_dequant_f32[base_idx + i] = (float)(e2m1_dec_lut[c] * sc_val * global_scale);
        }
    }
}

void quantize_int8_batch_c(
    const float *in_f32, size_t n_rows, size_t row_len,
    const float *bf16_dec_lut_f32,
    uint16_t *out_bf16_codes, float *out_bf16_f32, float *out_dequant_f32
) {
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < n_rows; ++r) {
        const float *row = in_f32 + r * row_len;
        double peak = 0.0;
        for (size_t i = 0; i < row_len; ++i) {
            double a = fabs((double)row[i]);
            if (a > peak) peak = a;
        }
        float g_f32 = (peak > 0.0) ? (float)(peak / 127.0) : 1.0f;
        if (g_f32 == 0.0f) g_f32 = 1.0f;
        double g_f64 = (double)g_f32;
        size_t base_idx = r * row_len;
        for (size_t i = 0; i < row_len; ++i) {
            double scaled = (double)row[i] / g_f64;
            double rounded = rint(scaled);
            if (rounded < -128.0) rounded = -128.0;
            if (rounded > 127.0) rounded = 127.0;
            int32_t q_int = (int32_t)rounded;
            float prod_f32 = (float)q_int * g_f32;
            uint16_t bf16_c = f32_to_bf16_rne_c(prod_f32);
            if (out_bf16_codes) out_bf16_codes[base_idx + i] = bf16_c;
            if (out_bf16_f32) out_bf16_f32[base_idx + i] = bf16_dec_lut_f32[bf16_c];
            if (out_dequant_f32) out_dequant_f32[base_idx + i] = (float)((double)q_int * g_f64);
        }
    }
}
