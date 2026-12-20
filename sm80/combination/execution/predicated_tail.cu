/* demo-meta
{
  "id": "sm80.combination.execution.predicated_tail",
  "title": "Bounds checked launch",
  "stage": "sm80",
  "kind": "combination",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A ceiling-divided launch covers all logical elements and guards surplus threads."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    60,
    68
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

__global__ void predicated_tail_kernel(int* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // 最后一个 block 可能包含多余线程, 通过元素数量限制写入范围.
    if (i < 37) out[i] = i + 1;
}
int main() {
    int host[64]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    predicated_tail_kernel<<<2, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i < 37 ? i + 1 : 0); });
    CUDA_CHECK(cudaFree(device));
}
