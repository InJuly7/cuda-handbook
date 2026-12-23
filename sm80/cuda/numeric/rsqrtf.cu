/* demo-meta
{
  "id": "sm80.cuda.numeric.rsqrtf",
  "title": "rsqrtf",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "rsqrtf"
  ],
  "variants": [],
  "knowledge_points": [
    "Reciprocal square root is useful in distance calculations."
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

__global__ void rsqrtf_kernel(float input, float* out) {
    // rsqrtf(x): 计算 float 类型 x 的平方根的倒数 1/sqrt(x), 返回 float.
    // 所有 lane 输入 x=4.0f, sqrt(4)=2, 因此 rsqrtf(4.0f)=1/2=0.5f.
    // 向量归一化常用 x * rsqrtf(sum_of_squares) 代替逐元素除以向量长度.
    out[threadIdx.x] = rsqrtf(input);
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    rsqrtf_kernel<<<1, 32>>>(4.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_near(host, 0.5f, 1e-6f);
    CUDA_CHECK(cudaFree(device));
}
