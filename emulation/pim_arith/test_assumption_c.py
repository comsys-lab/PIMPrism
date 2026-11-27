#!/usr/bin/env python3
import unittest
from fractions import Fraction

import aim_mac
from assumption_c import convert_code, bf16_dot, ieee_bits


class ConversionContract(unittest.TestCase):
    def test_int8_is_not_mxint8(self):
        self.assertEqual(convert_code("INT8", 128), 0xc300)
        self.assertEqual(convert_code("MXINT8", 128), 0xc000)
        for bits in (0, 0xbf800000, 0x7f800000, 0x7fc00000):
            with self.assertRaises(ValueError):
                convert_code("INT8", 1, global_bits=bits)

    def test_rounding_and_signed_zero(self):
        self.assertEqual(ieee_bits(Fraction(257, 256), 8), 0x3f80)
        self.assertEqual(ieee_bits(Fraction(259, 256), 8), 0x3f82)
        self.assertEqual(ieee_bits(Fraction(1, 2**134), 8), 0)
        self.assertEqual(ieee_bits(Fraction(3, 2**134), 8), 2)
        self.assertEqual(convert_code("E2M1", 8), 0x8000)
        self.assertEqual(convert_code("E5M2", 0x7c), 0x7f80)
        self.assertEqual(convert_code("E4M3", 0x7f), 0x7fc0)
        self.assertEqual(convert_code("E2M1", 0, 255), 0x7fc0)

    def test_nvfp4_both_scales(self):
        # E2M1(7)=6; E4M3(0x40)=2; FP32 global=0.5.
        self.assertEqual(convert_code("NVFP4", 7, 0x40, 0x3f000000), 0x40c0)
        self.assertEqual(convert_code("E2M1", 7, 128), 0x4140)

    def test_preconverted_dot(self):
        a = [convert_code("MXINT8", 64, 127 + i // 32) for i in range(64)]
        b = [convert_code("MXINT8", 64) for _ in range(64)]
        self.assertEqual(aim_mac.to_fraction(bf16_dot(a, b)), 96)
        self.assertEqual(bf16_dot([0x7fc0], [0x3f80]), aim_mac.NAN)
        self.assertEqual(bf16_dot([0x7f80], [0]), aim_mac.NAN)
        self.assertEqual(bf16_dot([0x7f80, 0xff80], [0x3f80]*2), aim_mac.NAN)


if __name__ == "__main__":
    unittest.main()
