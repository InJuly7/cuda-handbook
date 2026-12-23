/* demo-meta
{
  "id": "sm80.cuda.numeric.cosf",
  "title": "__cosf",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__cosf"
  ],
  "variants": [],
  "knowledge_points": [
    "Approximate cosine intrinsic is checked against a host reference within a tolerance."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ],
  "pmpp_pdf_pages": [
    419,
    420,
    428,
    431
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void cosf_kernel(float input, float* out) {
    // __cosf(x): CUDA device 快速近似余弦函数, x 和返回值均为 float, x 的单位为弧度.
    // 每个 lane 传入 x=0.5f, cos(0.5) 约为 0.87758256, T0~T31 均得到相同结果.
    // host 使用 std::cos(0.5f) 和 1e-6f 容差验证近似结果.
    out[threadIdx.x] = __cosf(input);
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    cosf_kernel<<<1, 32>>>(0.5f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_near(host, std::cos(0.5f), 1e-6f);
    CUDA_CHECK(cudaFree(device));
}
