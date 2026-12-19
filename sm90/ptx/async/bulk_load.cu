/* demo-meta
{
  "id": "sm90.ptx.async.bulk_load",
  "title": "Bulk global to shared copy",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "cp.async.bulk.shared::cta.global",
    "mbarrier.arrive.expect_tx",
    "fence.proxy.async.shared::cta"
  ],
  "variants": [
    "mbarrier.arrive.expect_tx.shared::cta.b64"
  ],
  "knowledge_points": [
    "One thread initiates a bulk copy; the transaction barrier completes only after expected bytes arrive."
  ],
  "prerequisites": [
    "sm90.ptx.synchronization.mbarrier_parity",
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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__device__ unsigned init_barrier(unsigned long long* barrier) {
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(barrier));
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(address) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    return address;
}
__device__ void wait_barrier(unsigned address) {
    unsigned done;
    do {
        asm volatile(
            "{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0;"
            " selp.u32 %0, 1, 0, p; }"
            : "=r"(done)
            : "r"(address)
            : "memory");
    } while (!done);
}

__global__ void bulk_load_kernel(const int* input, int* output) {
    __shared__ __align__(16) int s[32];
    __shared__ __align__(8) unsigned long long barrier;
    if (threadIdx.x == 0) {
        unsigned addr = init_barrier(&barrier);
        unsigned dest = static_cast<unsigned>(__cvta_generic_to_shared(s));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 128;" ::"r"(addr) : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];" ::"r"(dest), "l"(input), "r"(addr)
                     : "memory");
        wait_barrier(addr);
    }
    __syncthreads();
    output[threadIdx.x] = s[threadIdx.x];
}

int main() {
    int source[32], result[32]{};
    for (int i = 0; i < 32; ++i) source[i] = i * 3 + 1;
    int *input = nullptr, *output = nullptr;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));

    bulk_load_kernel<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, source);
    check(cudaFree(input));
    check(cudaFree(output));
}
