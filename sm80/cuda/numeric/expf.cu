/* demo-meta
{
  "id": "sm80.cuda.numeric.expf",
  "title": "expf",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__expf"
  ],
  "variants": [],
  "knowledge_points": [
    "Fast exponential maps zero to one."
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

__global__ void expf_kernel(float input, float* out) {
    // __expf(x) 计算 e^x 的快速近似值, 返回 float.
    // x: 指数, e 为自然常数. x = 0.0f, e^0 = 1.0f.
    // 该 intrinsic 采用快速近似计算, 一般输入可能产生近似误差.
    // 常用于 softmax 等指数计算.
    out[threadIdx.x] = __expf(input);
}

int main() {
    float* device = nullptr;
    float host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    expf_kernel<<<1, 32>>>(0.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1.0f);
    CUDA_CHECK(cudaFree(device));
}
