/* demo-meta
{
  "id": "sm80.ptx.async.cp_async_cg",
  "title": "cp.async.cg",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cp.async.wait_all"
  ],
  "variants": [
    "cp.async.cg.shared.global.L2::128B",
    "cp.async.wait_all"
  ],
  "knowledge_points": [
    "A .cg 16-byte copy with L2 prefetch hint becomes readable after wait_all."
  ],
  "prerequisites": [
    "sm80.ptx.async.cp_async"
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

__global__ void demo(const int* input, int* output) {
    __shared__ __align__(16) int tile[128];
    unsigned offset = threadIdx.x * 4;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(tile + offset));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(address), "l"(input + offset) : "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncwarp();
    for (int j = 0; j < 4; ++j)
        output[offset + j] = tile[offset + j];
}
int main() {
    int host[128], result[128]{};
    for (int i = 0; i < 128; ++i) host[i] = 2 * i + 1;
    int *input = nullptr, *output = nullptr;
    check(cudaMalloc(&input, sizeof(host)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, host, sizeof(host), cudaMemcpyHostToDevice));
    demo<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 128; ++i) assert(result[i] == host[i]);
    check(cudaFree(input));
    check(cudaFree(output));
}
