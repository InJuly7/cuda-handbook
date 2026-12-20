/* demo-meta
{
  "id": "sm80.cuda.execution.device_tail_launch",
  "title": "CDP2 tail launch",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaStreamTailLaunch"
  ],
  "variants": [],
  "knowledge_points": [
    "A tail-launch child executes after prior child work completes; it can safely consume global memory written by those children."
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
    496,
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

__global__ void device_tail_launch_produce_kernel(int* p) { p[threadIdx.x] = threadIdx.x + 1; }
__global__ void device_tail_launch_consume_kernel(int* p) { p[32 + threadIdx.x] = p[threadIdx.x] * 3; }
__global__ void device_tail_launch_parent_kernel(int* p) {
    if (threadIdx.x == 0) {
        device_tail_launch_produce_kernel<<<1, 32>>>(p);
        // tail 子 kernel 在 parent 及此前的子任务完成后执行.
        device_tail_launch_consume_kernel<<<1, 32, 0, cudaStreamTailLaunch>>>(p);
    }
}
int main() {
    int host[64]{}, *p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    device_tail_launch_parent_kernel<<<1, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return host[i] == i + 1 && host[32 + i] == 3 * (i + 1); });
    CUDA_CHECK(cudaFree(p));
}
