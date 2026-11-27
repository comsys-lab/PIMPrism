#!/usr/bin/env python3
"""Golden verification of low-bit format codec (M3-G1).

Verifies bit-identical match between libpim C codec (both arithmetic
reference and fast integer decode) and the Python reference model in
emulation/pim_arith/assumption_c.py across all 8 low-bit formats.
"""

import ctypes as ct
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "emulation/pim_arith"))
from assumption_c import PROFILES, convert_code, fp32

PIM_ROOT = ROOT / "gem5_aim"


def build_codec_shared(out_dir: Path) -> ct.CDLL:
    so_path = out_dir / "libpim_codec.so"
    cmd = [
        "gcc", "-O2", "-Wall", "-Wextra", "-shared", "-fPIC",
        f"-I{PIM_ROOT}/include",
        "-DPIM_STD=gddr6",
        str(PIM_ROOT / "libpim/src/codec.c"),
        str(PIM_ROOT / "libpim/src/codec_rvv.c"),
        "-o", str(so_path),
        "-lm",
    ]
    subprocess.run(cmd, check=True)
    lib = ct.CDLL(str(so_path))
    lib.pim_c_decode_bf16.argtypes = [ct.c_int, ct.c_uint, ct.c_uint, ct.c_float]
    lib.pim_c_decode_bf16.restype = ct.c_uint16
    lib.pim_c_decode_bf16_fast.argtypes = [ct.c_int, ct.c_uint, ct.c_uint, ct.c_float]
    lib.pim_c_decode_bf16_fast.restype = ct.c_uint16
    return lib


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        lib = build_codec_shared(Path(tmpdir))

        total_checked = 0
        for fmt, name in enumerate(PROFILES):
            width = 6 if fmt in (3, 4) else 4 if fmt in (5, 6) else 8
            scales = (
                (0, 1, 63, 126, 127, 128, 190, 254, 255)
                if fmt < 6
                else range(256)
                if fmt == 6
                else (127,)
            )
            globals_ = (
                (0x3F800000,)
                if fmt < 6
                else (0x3F800000, 0x3EAAAAAB, 0x00000001, 0x7F7FFFFF, 0x3F808001)
                if fmt == 7
                else (
                    0x3F800000,
                    0x3EAAAAAB,
                    0x00000001,
                    0x7F7FFFFF,
                    0x80000000,
                    0x7FC12345,
                    0x7F800000,
                )
            )

            fmt_cases = 0
            for code in range(1 << width):
                for scale in scales:
                    for g_bits in globals_:
                        want = convert_code(name, code, scale, g_bits)
                        got_ref = lib.pim_c_decode_bf16(fmt, code, scale, fp32(g_bits))
                        got_fast = lib.pim_c_decode_bf16_fast(fmt, code, scale, fp32(g_bits))

                        if got_ref != want:
                            print(
                                f"MISMATCH REF: fmt={name} code={code} scale={scale} "
                                f"global={hex(g_bits)} got={hex(got_ref)} want={hex(want)}",
                                file=sys.stderr,
                            )
                            return 1
                        if got_fast != want:
                            print(
                                f"MISMATCH FAST: fmt={name} code={code} scale={scale} "
                                f"global={hex(g_bits)} got={hex(got_fast)} want={hex(want)}",
                                file=sys.stderr,
                            )
                            return 1
                        fmt_cases += 1
            total_checked += fmt_cases
            print(f"PASS {name}: {fmt_cases} numeric cases bit-identical")

        print(f"PASS: total {total_checked} cases verified bit-identical (M3-G1)")
        return 0


if __name__ == "__main__":
    sys.exit(main())
