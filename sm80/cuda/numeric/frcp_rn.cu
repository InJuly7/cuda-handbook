/* demo-meta
{
  "id": "sm80.cuda.numeric.frcp_rn",
  "title": "frcp rn",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__frcp_rn"
  ],
  "variants": [],
  "knowledge_points": [
    "Round-to-nearest reciprocal."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void frcp_rn_kernel(float input, float* out) {
    // rcp = Reciprocal (倒数), _rn 表示最近偶数舍入.
    // __frcp_rn(x) 接收一个 FP32 参数, 计算 1 / x 并进行最近偶数舍入, 返回 float.
    // x = 4.0f, 倒数 0.25f 可精确表示.
    // 常用于计算归一化系数, 如均值的 1 / N.
    out[threadIdx.x] = __frcp_rn(input);
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    frcp_rn_kernel<<<1, 32>>>(4.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0.25f);
    CUDA_CHECK(cudaFree(device));
}
