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
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void produce(int* p) {
    p[threadIdx.x] = threadIdx.x + 1;
}
__global__ void consume(int* p) {
    p[32 + threadIdx.x] = p[threadIdx.x] * 3;
}
__global__ void parent(int* p) {
    if (threadIdx.x == 0) {
        produce<<<1, 32>>>(p);
        consume<<<1, 32, 0, cudaStreamTailLaunch>>>(p);
    }
}
int main() {
    int host[64]{}, *p = nullptr;
    check(cudaMalloc(&p, sizeof(host)));
    parent<<<1, 32>>>(p);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i)
        assert(host[i] == i + 1 && host[32 + i] == 3 * (i + 1));
    check(cudaFree(p));
}
