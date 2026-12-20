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

#define CP_ASYNC_CG(dst, src, bytes) asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2;" ::"r"(dst), "l"(src), "n"(bytes) : "memory")
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;" ::: "memory")

__global__ void cp_async_cg_kernel(const int* input, int* output) {
    __shared__ __align__(16) int tile[128];
    unsigned offset = threadIdx.x * 4;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(tile + offset));
    // .cg 的 16 字节拷贝经过 L2 并绕过 L1, L2::128B 是预取大小 hint.
    CP_ASYNC_CG(address, input + offset, 16);
    CP_ASYNC_WAIT_ALL();
    __syncwarp();
    for (int j = 0; j < 4; ++j) output[offset + j] = tile[offset + j];
}
int main() {
    int host[128], result[128]{};
    for (int i = 0; i < 128; ++i) host[i] = 2 * i + 1;
    int *input = nullptr, *output = nullptr;
    CUDA_CHECK(cudaMalloc(&input, sizeof(host)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, host, sizeof(host), cudaMemcpyHostToDevice));
    cp_async_cg_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, host);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
