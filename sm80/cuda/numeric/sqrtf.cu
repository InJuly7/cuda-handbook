/* demo-meta
{
  "id": "sm80.cuda.numeric.sqrtf",
  "title": "sqrtf",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "sqrtf"
  ],
  "variants": [],
  "knowledge_points": [
    "Square root of an exactly representable square returns its root."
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

__global__ void sqrtf_kernel(float input, float* out) {
    // sqrtf(x): 计算 float 类型 x 的非负平方根, 返回 float.
    // 每个 lane 传入 x=9.0f, 3.0f*3.0f=9.0f, 因此输出 3.0f.
    // 3.0f 可精确表示, host 对 32 个结果执行精确相等验证.
    out[threadIdx.x] = sqrtf(input);
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    sqrtf_kernel<<<1, 32>>>(9.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 3.0f);
    CUDA_CHECK(cudaFree(device));
}
