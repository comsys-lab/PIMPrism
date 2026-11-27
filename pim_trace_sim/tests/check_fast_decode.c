/* Host-side exhaustive comparison of the reference and the integer decode. */
#include "assumption_c.h"
#include <stdio.h>
#include <math.h>

static const char *name[] = { "MXINT8", "MXFP8-E4M3", "MXFP8-E5M2",
                              "MXFP6-E2M3", "MXFP6-E3M2", "MXFP4-E2M1",
                              "NVFP4", "INT8" };

int main(void)
{
    /* Tensor scales: the fixture value, plus values that drive the product
     * into the BF16 subnormal range, to binary32 overflow and to the rounding
     * tie. c_convert rejects non-finite and non-positive tensor scales. */
    static const float globals[] = {
        1.0f, 0.5f, 3.0f, 1.0f / 3.0f, 0.1f, 1e-30f, 1e-38f, 1.4e-45f,
        1e30f, 3.4e38f, 1.9375f, 1.0078125f, 1.00390625f, 65504.0f,
        7.0f / 128.0f, 1.0f / 1024.0f, 2.3283064e-10f, 1.1754944e-38f,
        -1.0f, -0.1f, -3.4e38f, 0.0f, -0.0f,
    };
    long long checked = 0, bad = 0;
    for (int format = 0; format < C_FORMAT_COUNT; ++format) {
        int bits = (format == C_E2M3 || format == C_E3M2) ? 6 :
                   (format == C_E2M1 || format == C_NVFP4) ? 4 : 8;
        int codes = 1 << bits;
        int uses_global = format == C_NVFP4 || format == C_INT8;
        int scales = format == C_INT8 ? 1 : 256;
        size_t global_count = uses_global ?
            sizeof globals / sizeof *globals : 1;
        for (int code = 0; code < codes; ++code)
            for (int scale = 0; scale < scales; ++scale)
                for (size_t g = 0; g < global_count; ++g) {
                    float global = uses_global ? globals[g] : 1.0f;
                    uint16_t want = c_decode_bf16(format, code, scale, global);
                    uint16_t got = c_decode_bf16_fast(format, code, scale, global);
                    ++checked;
                    if (want != got && ++bad <= 10)
                        printf("MISMATCH %s code=%d scale=%d global=%.9g "
                               "reference=%04x integer=%04x\n",
                               name[format], code, scale, global, want, got);
                }
    }
    printf("%s: %lld combinations, %lld mismatches\n",
           bad ? "FAIL" : "PASS", checked, bad);
    return bad != 0;
}
