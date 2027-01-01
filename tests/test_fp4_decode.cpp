// Host test for include/nc_fp4_decode.h: all 256 bytes, raw FP16 bit patterns, both nibbles,
// against the FP4 E2M1 definition and (when the CUDA headers are there) against NVIDIA's own host conversion.
#include "nc_fp4_decode.h"

#include <cmath>
#include <cstdio>
#include <cstring>

#if defined(__has_include)
#if __has_include(<cuda_fp4.h>)
#include <cuda_fp4.h>
#define HAVE_CUDA_FP4 1
#endif
#endif

namespace {

// FP16 -> double, exact, subnormals included
double half_value(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    const double v = (e == 0) ? std::ldexp(static_cast<double>(m), -24)
                              : std::ldexp(static_cast<double>(1024 + m), e - 25);
    return s ? -v : v;
}

// double -> FP16 for values that FP16 holds exactly; sets ok=false otherwise
uint16_t half_bits_exact(double v, bool& ok) {
    const uint16_t s = std::signbit(v) ? 0x8000u : 0u;
    const double a = std::fabs(v);
    for (uint32_t h = 0; h < 0x7C00u; ++h)
        if (half_value(static_cast<uint16_t>(h)) == a) return static_cast<uint16_t>(s | h);
    ok = false;
    return 0;
}

} // namespace

int main() {
    const double def[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}; // E2M1 magnitudes
    int bad_def = 0, bad_nv = 0;
    bool ok = true;
    for (int b = 0; b < 256; ++b) {
        // the formula: spread, then an exact FP16 multiply by 2^14
        const uint32_t x = nc::fp4x2_spread_to_half2(static_cast<uint32_t>(b));
        const double k_lo = half_value(static_cast<uint16_t>(nc::FP4_SPREAD_SCALE_HALF2 & 0xFFFFu));
        const double k_hi = half_value(static_cast<uint16_t>(nc::FP4_SPREAD_SCALE_HALF2 >> 16));
        const uint16_t got_lo = half_bits_exact(half_value(static_cast<uint16_t>(x & 0xFFFFu)) * k_lo, ok);
        const uint16_t got_hi = half_bits_exact(half_value(static_cast<uint16_t>(x >> 16)) * k_hi, ok);
        // the definition: low nibble first; bit 3 is the sign, and code 8 is -0.0
        const int lo = b & 15, hi = b >> 4;
        const uint16_t want_lo = half_bits_exact((lo & 8) ? -def[lo & 7] : def[lo & 7], ok);
        const uint16_t want_hi = half_bits_exact((hi & 8) ? -def[hi & 7] : def[hi & 7], ok);
        if (got_lo != want_lo || got_hi != want_hi) {
            if (bad_def++ < 4)
                std::printf("byte 0x%02x: got %04x %04x, want %04x %04x\n", b, got_lo, got_hi, want_lo, want_hi);
        }
#ifdef HAVE_CUDA_FP4
        const __half2_raw r = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(b), __NV_E2M1);
        if (r.x != got_lo || r.y != got_hi) ++bad_nv;
#endif
    }
#ifdef HAVE_CUDA_FP4
    const char* nv = "compared";
#else
    const char* nv = "not compared (no CUDA headers)";
#endif
    std::printf("test_fp4_decode: 256 bytes, mismatches vs definition %d, vs CUDA header %d (%s), all exact: %s\n",
                bad_def, bad_nv, nv, ok ? "yes" : "NO");
    return (bad_def == 0 && bad_nv == 0 && ok) ? 0 : 1;
}
