/* demo-meta
{
  "id": "sm80.combination.warp.warp_divergence",
  "title": "Divergent and converged warp branches",
  "stage": "sm80",
  "kind": "combination",
  "topic": "warp",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Lanes may take distinct control paths; reconvergence permits a subsequent full-warp collective."
  ],
  "prerequisites": [
    "sm80.cuda.warp.shfl_sync",
    "sm80.cuda.synchronization.syncwarp"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    102,
    105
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

__global__ void demo(int* out) {
    int t = threadIdx.x;
    int value = t % 2 == 0 ? t + 10 : t - 10;
    out[t] = __shfl_sync(0xffffffff, value, 1) + value;
}
int main() {
    int host[32]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i)
        assert(host[i] == (i % 2 == 0 ? i + 1 : i - 19));
    check(cudaFree(device));
}
