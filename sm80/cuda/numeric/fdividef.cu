/* demo-meta
{
  "id": "sm80.cuda.numeric.fdividef",
  "title": "fdividef",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__fdividef"
  ],
  "variants": [],
  "knowledge_points": [
    "Fast division returns exact representable results for these inputs."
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

__global__ void fdividef_kernel(float a, float b, float* out) {
    // __fdividef(x, y) 快速计算 FP32 除法 x / y, 返回 float.
    // x: 被除数 (3.0f). y: 除数 (2.0f).
    // 采用快速近似除法, 一般输入的结果存在精度限制.
    // 3.0 / 2.0 = 1.5f, 可精确表示.
    out[threadIdx.x] = __fdividef(a, b);
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    fdividef_kernel<<<1, 32>>>(3.0f, 2.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1.5f);
    CUDA_CHECK(cudaFree(device));
}
