// repro_gdp.cu — GDP fused conv+WY OOB repro (issue MiaAI-Lab/NemoChonk-Engine#100)
// usage: ./repro_gdp <T> [decay_lb] ; exit 0 = OK, 2 = cuda error
#include "nc_kernels.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "ERR %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); return 2; } } while (0)
int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 513;
    constexpr int n_heads = 24, H = 24, K = 128, V = 64;
    constexpr int qkvg_d = H * (K + 3 * K + 3 * V), db_d = H * 4;
    std::vector<__nv_bfloat16> hq(size_t(T) * qkvg_d), hdb(size_t(T) * db_d), hcw(qkvg_d * 4),
        hcs(qkvg_d * 3), hA(H, __float2bfloat16(-1.5f)), hdt(H, __float2bfloat16(-2.0f));
    std::vector<float> hS0(size_t(H) * V * K);
    for (auto& x : hq)  x = __float2bfloat16(0.01f);
    for (auto& x : hdb) x = __float2bfloat16(0.01f);
    for (auto& x : hcw) x = __float2bfloat16(0.01f);
    for (auto& x : hcs) x = __float2bfloat16(0.01f);
    for (auto& x : hS0) x = 0.01f;
    __nv_bfloat16 *dq, *ddb, *dcw, *dcs, *dA, *ddt, *dout; float *dS;
    CK(cudaMalloc(&dq, hq.size()*2));  CK(cudaMemcpy(dq, hq.data(), hq.size()*2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&ddb, hdb.size()*2)); CK(cudaMemcpy(ddb, hdb.data(), hdb.size()*2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dcw, hcw.size()*2)); CK(cudaMemcpy(dcw, hcw.data(), hcw.size()*2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dcs, hcs.size()*2)); CK(cudaMemcpy(dcs, hcs.data(), hcs.size()*2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dA, hA.size()*2));  CK(cudaMemcpy(dA, hA.data(), hA.size()*2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&ddt, hdt.size()*2)); CK(cudaMemcpy(ddt, hdt.data(), hdt.size()*2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dS, hS0.size()*4)); CK(cudaMemcpy(dS, hS0.data(), hS0.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dout, size_t(T)*H*V*2));
    nc::warmup_gdp_wy_workspace();
    float decay_lb = argc > 2 ? (float)std::atof(argv[2]) : -20.0f;
    nc::launch_gdp_fused_conv_wy(dq, qkvg_d, dcw, dcs, ddb, dA, ddt, dS, dout, T, 0, 0, -1, n_heads, decay_lb);
    CK(cudaStreamSynchronize(0));
    std::printf("T=%d OK\n", T);
    return 0;
}
