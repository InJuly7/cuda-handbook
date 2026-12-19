/* demo-meta
{
  "id": "sm80.ptx.async.cp_async",
  "title": "cp.async",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cp.async",
    "cp.async.commit_group",
    "cp.async.wait_group"
  ],
  "variants": [
    "cp.async.ca.shared.global",
    "cp.async.commit_group",
    "cp.async.wait_group",
    "cp.async.ca.shared.global.L2::128B"
  ],
  "knowledge_points": [
    "Each lane submits a 4-byte global-to-shared copy; committing and waiting exposes its result."
  ],
  "prerequisites": [
    "sm80.cuda.memory.cvta_generic_to_shared",
    "sm80.cuda.synchronization.syncwarp",
    "sm80.cuda.runtime.memcpy"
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
    __shared__ __align__(16) int tile[32];
    unsigned offset = threadIdx.x * 1;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(tile + offset));
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 4;" :: "r"(address), "l"(input + offset) : "memory");
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    for (int j = 0; j < 1; ++j)
        output[offset + j] = tile[offset + j];
}
int main() {
    int host[32], result[32]{};
    for (int i = 0; i < 32; ++i) host[i] = 2 * i + 1;
    int *input = nullptr, *output = nullptr;
    check(cudaMalloc(&input, sizeof(host)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, host, sizeof(host), cudaMemcpyHostToDevice));
    demo<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i) assert(result[i] == host[i]);
    check(cudaFree(input));
    check(cudaFree(output));
}
