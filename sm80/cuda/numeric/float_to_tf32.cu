/* demo-meta
{
  "id": "sm80.cuda.numeric.float_to_tf32",
  "title": "float to tf32",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__float_to_tf32"
  ],
  "variants": [],
  "knowledge_points": [
    "WMMA TF32 conversion reduces FP32 precision while retaining float storage; two inputs round to adjacent TF32 values."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.8.2/cuda-c-programming-guide/index.html#alternate-floating-point"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <mma.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void float_to_tf32_kernel(const float* in, float* out) {
    // TF32 = Tensor Float 32, 用于 Tensor Core 矩阵运算.
    // __float_to_tf32(float a): 输入和返回类型都是 float, 返回值的数值精度降低到 TF32.
    // FP32 有 1 位符号, 8 位指数, 23 位尾数. SM80 的 TF32 有 10 位尾数精度, 指数宽度与 FP32 相同.
    // 在 [1.0, 2.0) 范围内, FP32 的相邻数值间隔为 2^-23, TF32 为 2^-10 = 1 / 1024.
    // 将 TF32 间隔换算为 4 / 4096, 得到相邻两个可表示值 1.0 + 0 / 4096 和 1.0 + 4 / 4096.
    // 两者的中点是 1.0 + 2 / 4096, 此值无法用 10 位尾数精确表示.
    // 以下两个输入都无法用 10 位尾数精确表示, 分别向较小值和较大值舍入.
    float input = in[threadIdx.x];

    // 观察转换前后 float 的编码 (符号 | 指数 | 尾数高 10 位 | 尾数低 13 位):
    // lane 0~15: 1.0 + 1 / 4096 = 1.000244140625, 更接近下方的 1.0 + 0 / 4096 = 1.0.
    // 输入:  0 | 01111111 | 0000000000 | 0100000000000 (0x3f800800).
    // 输出:  0 | 01111111 | 0000000000 | 0000000000000 (0x3f800000).
    // lane 16~31: 1.0 + 3 / 4096 = 1.000732421875, 更接近上方的 1.0 + 4 / 4096 = 1.0009765625.
    // 输入:  0 | 01111111 | 0000000000 | 1100000000000 (0x3f801800).
    // 输出:  0 | 01111111 | 0000000001 | 0000000000000 (0x3f802000).
    float tf32_value = nvcuda::wmma::__float_to_tf32(input);

    // WMMA 接口用 float 存储 TF32 精度的数值, 因此可以直接写回 float 类型的 out.
    out[threadIdx.x] = tf32_value;
}

int main() {
    float* device = nullptr;
    float host[32]{};
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = 1.0f + (i < 16 ? 1.0f : 3.0f) / 4096.0f;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    float_to_tf32_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i < 16 ? 1.0f : 1.0f + 1.0f / 1024.0f; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
