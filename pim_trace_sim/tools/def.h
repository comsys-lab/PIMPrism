#ifndef DEF_H
#define DEF_H

/* PIM_SIM and TRACE_MODE can be overridden with -D at compile time.  The values here are
   the defaults used if no -D is given.

     measurement build : -DPIM_SIM=1 -DTRACE_MODE=0   inserts SIM_START and SIM_STOP and
                                                      accesses the real PIM addresses
     trace build       : (default)                    prints the address computation only
                                                      and does not access memory

   To build both at once, use tools/build_kernels.sh. */
#ifndef PIM_SIM
#define PIM_SIM 0
#endif
#ifndef TRACE_MODE
#define TRACE_MODE 1
#endif

// the full-system configuration.

/* Must match the host side's PIM address map. */
#define PIM_BASE_ADDR 0x480000000000
#define PIM_SIZE 0x1000000000 /* 64GB */

#define LOAD_MASK 0x3
#define STORE_MASK 0x23
#define FLOAD_MASK 0x07
#define FSTORE_MASK 0x27
#define AIM_CUSTOM_0_MASK 0x07
#define AIM_CUSTOM_1_MASK 0x2b

// Memory Config.
/* the seven field widths below used to be a second, hand-kept copy of the
 * device organization, and nothing compared it with the configuration file. They
 * are now generated from that file by tools/gen_org_def.py, which build_kernels.sh
 * runs before compiling. org_def.h also carries PIM_SIZE_GENERATED, checked
 * against PIM_SIZE above. */
#include "org_def.h"

/* the check is an inequality, not an equality.  The guest must not be able to
 * address outside the window the host backs, but a device smaller than the window is
 * legitimate -- HBM3-AiM is 32 GB against the 64 GB window LPDDR5-AiM fills.  The part
 * that has to agree exactly is the seven field widths, and those are generated from the
 * device configuration file rather than compared with it. */
#if PIM_SIZE_GENERATED > PIM_SIZE
#error "The device's address space does not fit in the PIM window - regenerate tools/org_def.h, and raise PIM_BASE_ADDR/PIM_SIZE here and on the host side to match."
#endif

/* elements per column access.  The element width is no longer fixed
 * here: ELEMENT_BITS_ comes from the device configuration file through
 * org_def.h, so the one place that decides it is that file.  The generator works the
 * count out, because a format whose elements do not divide a column access evenly
 * carries one whole block per access instead. */
#define WORD_SIZE ELEMS_PER_ACCESS_
/* the block scale.  SCALE_BITS_ is 0 for a format without a shared
 * scale, and then nothing below is defined and the guest issues no scale access.
 *
 * A column access holds BLOCKS_PER_ACCESS whole blocks (the generator refuses a
 * configuration where it would not) and SCALES_PER_ACCESS scales.  One scale
 * access therefore covers MAC_PER_SCALE_ACCESS compute commands.  Note that this
 * number falls as the element width falls: the number of blocks is set by the
 * element count, which does not change with the width, while the number of
 * compute commands does. */
#if SCALE_BITS_
#define BLOCKS_PER_ACCESS (WORD_SIZE / BLOCK_SIZE_)
#define SCALES_PER_ACCESS (((1 << NUM_OFFSET_BIT_) * 8) / SCALE_BITS_)
#define MAC_PER_SCALE_ACCESS (SCALES_PER_ACCESS / BLOCKS_PER_ACCESS)
#if MAC_PER_SCALE_ACCESS < 1
#error "one column access of scales does not cover a whole compute command."
#endif
#endif

/* how the guest writes host data into one column access.  The
 * element width used to be fixed at 2 bytes here through sizeof(uint16_t).
 *
 * For an element of a byte or wider, one store moves one element.  For an element
 * narrower than a byte, the elements share bytes, so a run is written byte by byte
 * and RUN_BYTES says how many bytes that is. */
#if ELEMENT_BITS_ >= 8
#define STORE_BYTES (ELEMENT_BITS_ / 8)
#else
#define STORE_BYTES 1
#endif
/* Bytes a run of n elements occupies.  For an element narrower than a byte this is
 * where the packing shows: 32 elements of 6 bits are 24 bytes, not 32. */
#define RUN_BYTES(n) ((long)(n) * ELEMENT_BITS_ / 8)

#define NUM_ROWS (1 << NUM_ROW_BIT_)
#define NUM_COLS (1 << NUM_COL_BIT_)
#define NUM_BANKS (1 << NUM_BANK_BIT_)
#define NUM_BGS (1 << NUM_BG_BIT_)
#define NUM_CHS (1 << NUM_CH_BIT_)
#define BL (1 << NUM_OFFSET_BIT_) / WORD_SIZE
/* element columns per row.  When the block scales sit in columns of
 * the same row as the elements (placement 2), those columns cannot hold elements, so a
 * row holds fewer of them and a buffer needs more rows.  Solving
 * S = ceil(E * blocks_per_column / SCALES_PER_ACCESS) with E + S = NUM_COLS gives the
 * closed form below.  Every other case leaves all NUM_COLS columns to the elements. */
#if SCALE_BITS_ && !SCALE_IN_ACCESS_ && SCALE_PLACEMENT_ == 2
#define ELEM_COLS ((NUM_COLS * SCALES_PER_ACCESS) \
                   / (SCALES_PER_ACCESS + BLOCKS_PER_ACCESS))
#else
#define ELEM_COLS NUM_COLS
#endif
#define ROW_SIZE (WORD_SIZE * ELEM_COLS)

// Kernel Config.

#define IN_DIM 1024
#define OUT_DIM 128

#define hidden_dim 4096
#define q_heads 32
#define kv_heads 4
#define seq_len 1024
#define intermediate_dim 25600
#define batch 1

// Sim. Macro

#define SIM_START() asm("csrs 0x800,zero")
#define SIM_STOP() asm("csrs 0x801,zero")

#endif /* DEF_H */