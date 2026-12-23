/* demo-meta
{
  "id": "sm90.combination.matrix.fp8_per_tensor_gemm",
  "title": "Per-tensor scaled FP8 GEMM epilogue",
  "stage": "sm90",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_90",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A single product of tensor scales corrects the accumulated FP8 dot product before BF16 output conversion."
  ],
  "prerequisites": [
    "sm90.cuda.numeric.fp8_conversion",
    "sm80.combination.matrix.splitk_reduce"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void fp8_per_tensor_gemm_kernel(const float* A, const float* B, float scale_A, float scale_B, float* out) {
    int i = threadIdx.x;
    int st_gmem_C_r = i / 8;
    int st_gmem_C_c = i % 8;
    // 一个 warp 计算 C[4][8], 每个 lane 对应逻辑坐标 r=i/8,c=i%8, A[4][4]*B[4][8].
    // 量化域中 A[r][k]=FP8(r+k+1), B[k][c]=FP8(c%4+k+1), 所有示例整数都能精确表示.
    float sum = 0;
    for (int k = 0; k < 4; ++k) {
        int ld_gmem_A_r = st_gmem_C_r, ld_gmem_A_c = k;
        int ld_gmem_B_r = k, ld_gmem_B_c = st_gmem_C_c;
        float a = float(__nv_fp8_e4m3(A[ld_gmem_A_r * 4 + ld_gmem_A_c]));
        float b = float(__nv_fp8_e4m3(B[ld_gmem_B_r * 8 + ld_gmem_B_c]));
        sum += a * b;
    }
    // A/B 的反量化 scale 是整个 tensor 共用的常量 0.5 和 0.25.
    // C=sum((a*0.5)*(b*0.25))=sum(a*b)*0.125, 因此两个 scale 可以合并到最后的输出计算.
    // 例如 T0 计算 C[0][0]: sum=1*1+2*2+3*3+4*4=30, 反量化为 3.75, 转 BF16 后仍为 3.75.
    // 此处由各 lane 用 FP32 循环累加量化域乘积, 最后转 BF16 再扩展为 FP32 回传验证.
    out[st_gmem_C_r * 8 + st_gmem_C_c] = __bfloat162float(__float2bfloat16(sum * scale_A * scale_B));
}
int main() {
    float host[32]{}, *device = nullptr;
    float host_A[16];
    for (int i = 0; i < 16; ++i) host_A[i] = i / 4 + i % 4 + 1;
    float* device_A = nullptr;
    CUDA_CHECK(cudaMalloc(&device_A, sizeof(host_A)));
    CUDA_CHECK(cudaMemcpy(device_A, host_A, sizeof(host_A), cudaMemcpyHostToDevice));
    float host_B[32];
    for (int i = 0; i < 32; ++i) host_B[i] = i / 8 + i % 4 + 1;
    float* device_B = nullptr;
    CUDA_CHECK(cudaMalloc(&device_B, sizeof(host_B)));
    CUDA_CHECK(cudaMemcpy(device_B, host_B, sizeof(host_B), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fp8_per_tensor_gemm_kernel<<<1, 32>>>(device_A, device_B, .5f, .25f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        float s = 0;
        for (int k = 0; k < 4; ++k) s += (i / 8 + k + 1) * (i % 4 + k + 1);
        return std::abs(host[i] - s / 8) < 0.04f;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_A));
    CUDA_CHECK(cudaFree(device_B));
}
