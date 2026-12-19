/* demo-meta
{
  "id": "sm80.cuda.synchronization.cooperative_block",
  "title": "Cooperative thread block",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cooperative_groups::this_thread_block",
    "thread_block::sync"
  ],
  "variants": [],
  "knowledge_points": [
    "A thread block group reports rank and size; its sync makes preceding shared writes visible to other members."
  ],
  "prerequisites": [
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    513
  ]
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

#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__global__ void demo(int* out) {
    __shared__ int tile[32];
    auto block = cg::this_thread_block();
    unsigned rank = block.thread_rank();
    tile[rank] = rank + 1;
    block.sync();
    out[rank] = tile[(rank + 1) % block.size()];
}
int main() {
    int host[32]{}, *p = nullptr;
    check(cudaMalloc(&p, sizeof(host)));
    demo<<<1, 32>>>(p);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i)
        assert(host[i] == (i + 1) % 32 + 1);
    check(cudaFree(p));
}
