/* demo-meta
{
  "id": "sm80.cuda.execution.device_fire_forget",
  "title": "Independent device child streams",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaStreamFireAndForget"
  ],
  "variants": [],
  "knowledge_points": [
    "CDP2 fire-and-forget child launches do not impose ordering on other work; distinct children therefore write disjoint ranges."
  ],
  "prerequisites": [
    "sm80.cuda.execution.device_launch"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/dynamic-parallelism.html"
  ],
  "pmpp_pdf_pages": [
    484,
    486,
    498
  ],
  "rdc": true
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

__global__ void device_fire_forget_child_kernel(int* p, int offset) { p[offset + threadIdx.x] = offset + threadIdx.x + 1; }
__global__ void device_fire_forget_parent_kernel(int* p) {
    if (threadIdx.x == 0) {
        // Fire-and-forget 子 kernel 的执行顺序没有保证, 因此让它们写入不同的输出区间.
        device_fire_forget_child_kernel<<<1, 32, 0, cudaStreamFireAndForget>>>(p, 0);
        device_fire_forget_child_kernel<<<1, 32, 0, cudaStreamFireAndForget>>>(p, 32);
    }
}
int main() {
    int host[64]{}, *p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    CUDA_CHECK(cudaMemset(p, 0, sizeof(host)));
    device_fire_forget_parent_kernel<<<1, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 1; });
    CUDA_CHECK(cudaFree(p));
}
