#ifndef FUNCTION_H
#define FUNCTION_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include "def.h"
void rmsnorm(const uint16_t *, uint16_t *, float);
void qkv_generation(const uint16_t*, const uint16_t *, const uint16_t *, const uint16_t *, uint16_t *, uint16_t *, uint16_t *);
void rmsnorm_qk(uint16_t *, uint16_t *, float);
void softmax(const uint16_t *, int, uint16_t *);
void apply_rope_qk(uint16_t *, uint16_t *, int);
void output_projection(const uint16_t *, const uint16_t *, uint16_t *);
void residual_add_inplace(uint16_t *, const uint16_t *);
void up_projection(const uint16_t *, const uint16_t *, uint16_t *);
void swiglu(const uint16_t *, uint16_t *);
void down_projection(const uint16_t *, const uint16_t *, uint16_t *);

/* bring a run of PIM results back into a block-scaled format on the
 * host.  Declared only when the format has a block scale, so that a build without one
 * is unchanged. */
#if SCALE_BITS_
void requantize_blocks(const uint16_t *, int, uint8_t *, uint16_t *);
#endif

#endif // FUNCTION_H