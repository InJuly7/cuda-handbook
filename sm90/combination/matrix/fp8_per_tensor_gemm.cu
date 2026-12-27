/* demo-meta
{
  "id": "sm90.combination.matrix.fp8_per_tensor_gemm",
  "title": "Per-tensor scaled FP8 GEMM epilogue",
  "stage": "sm90",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_90",
  "learned": true,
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

// CUDA_CHECK(call) 检查 CUDA Runtime API 调用结果.
// 执行一次 call, 失败时打印文件名, 行号和错误信息后退出.
// call 返回 cudaError_t 的表达式.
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
    // 一个 warp 计算 A[4][4] * B[4][8] = C[4][8]. lane i 负责 C[r][c], r = i / 8, c = i % 8.
    // 每个 lane 读取 A 的第 r 行和 B 的第 c 列, 沿 k 累加 A[r][k] * B[k][c].
    // A[r][k] = r + k + 1, B[k][c] = k + c + 1. 输入整数 1 到 11 均可用 FP8 E4M3 精确表示.
    float sum = 0;
    for (int k = 0; k < 4; ++k) {
        int ld_gmem_A_r = i / 8;
        int ld_gmem_A_c = k;
        int ld_gmem_B_r = k;
        int ld_gmem_B_c = i % 8;
        float a = float(__nv_fp8_e4m3(A[ld_gmem_A_r * 4 + ld_gmem_A_c]));
        float b = float(__nv_fp8_e4m3(B[ld_gmem_B_r * 8 + ld_gmem_B_c]));
        sum += a * b;
    }
    // A 和 B 各自共用一个反量化系数. FP32 累加结束后, C[r][c] = sum * 0.5 * 0.25 = sum / 8.
    // T4 计算 C[0][4]: sum = 1 * 5 + 2 * 6 + 3 * 7 + 4 * 8 = 70, 缩放后得到 8.75.
    // T31 计算 C[3][7]: 最大点积 sum = 4 * 8 + 5 * 9 + 6 * 10 + 7 * 11 = 214, 缩放后得到 26.75.
    // 每个 lane 将结果转为 BF16, 再扩展为 FP32 写回供 Host 验证.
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
    for (int i = 0; i < 32; ++i) host_B[i] = i / 8 + i % 8 + 1;
    float* device_B = nullptr;
    CUDA_CHECK(cudaMalloc(&device_B, sizeof(host_B)));
    CUDA_CHECK(cudaMemcpy(device_B, host_B, sizeof(host_B), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fp8_per_tensor_gemm_kernel<<<1, 32>>>(device_A, device_B, .5f, .25f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) {
        int r = i / 8, c = i % 8;
        float sum = 0;
        for (int k = 0; k < 4; ++k) sum += host_A[r * 4 + k] * host_B[k * 8 + c];
        // 最大点积为 214, 所有点积除以 8 后都能用 BF16 精确表示.
        return host[i] == sum / 8;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_A));
    CUDA_CHECK(cudaFree(device_B));
}
