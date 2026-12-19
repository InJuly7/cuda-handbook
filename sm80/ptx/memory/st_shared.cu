/* demo-meta
{
  "id": "sm80.ptx.memory.st_shared",
  "title": "Shared store",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "st.shared"
  ],
  "variants": [
    "st.shared.u32"
  ],
  "knowledge_points": [
    "st.shared writes to a shared-memory byte address."
  ],
  "prerequisites": [
    "sm80.ptx.memory.ld_shared"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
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


__global__ void demo(unsigned* out) {
    __shared__ unsigned data[32];
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(data + threadIdx.x));
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(address), "r"(threadIdx.x + 1) : "memory");
    __syncwarp();
    out[threadIdx.x] = data[threadIdx.x ^ 1];
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i) {
        assert(host[i] == unsigned((i^1)+1));
    }
    check(cudaFree(device));
}
