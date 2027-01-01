#pragma once
// Two FP4 (E2M1) values in one byte -> two FP16 values, without `cvt.rn.f16x2.e2m1x2`
// (that instruction needs compute capability 10.0). Low nibble -> low half, high nibble -> high half.
//
// Put the 3 magnitude bits (e1 e0 m) at bits 9..11 of an FP16 and the sign at bit 15. Read as FP16 this is
// value * 2^-14 for every code, the subnormal code 1 (0.5) included, because both formats use the same
// "exponent 0 = subnormal" rule. One exact FP16 multiply by 2^14 gives the value.
//
// The header is plain C++ so that tests/test_fp4_decode.cpp checks the same formula on the host.
#include <cstdint>

#if defined(__CUDACC__)
#define NC_FP4_HD __host__ __device__ __forceinline__
#else
#define NC_FP4_HD inline
#endif

namespace nc {

constexpr uint32_t FP4_SPREAD_SCALE_HALF2 = 0x74007400u; // {16384.0, 16384.0} as FP16

NC_FP4_HD uint32_t fp4x2_spread_to_half2(uint32_t byte) {
    // The two shifted copies in each product do not overlap (byte <= 255), so there are no carries.
    return ((byte * 0x00200200u) & 0x0E000E00u) | ((byte * 0x01001000u) & 0x80008000u);
}

#if defined(__CUDACC__)
__device__ __forceinline__ uint32_t fp4x2_to_half2_bits(uint8_t byte) {
    uint32_t r;
    // No .ftz: PTX mul.f16x2 keeps subnormal inputs, which code 1 (0.5) needs.
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(fp4x2_spread_to_half2(byte)), "r"(FP4_SPREAD_SCALE_HALF2));
    return r;
}
#endif

} // namespace nc
