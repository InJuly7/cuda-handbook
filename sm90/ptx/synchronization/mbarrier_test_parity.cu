/* demo-meta
{
  "id": "sm90.ptx.synchronization.mbarrier_test_parity",
  "title": "Nonblocking mbarrier.test_wait parity",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "mbarrier.test_wait.parity"
  ],
  "variants": [],
  "knowledge_points": [
    "Test-wait can observe an unfinished phase without blocking and then report the completed phase after arrival."
  ],
  "prerequisites": [
    "sm90.ptx.synchronization.mbarrier_parity"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes) : "memory")
#define MBARRIER_WAIT(done, addr, phase)                                                               \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" \
                 : "=r"(done)                                                                          \
                 : "r"(addr), "r"(phase)                                                               \
                 : "memory")
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define MBARRIER_TEST(done, addr, phase)                                                                     \
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" \
                 : "=r"(done)                                                                                \
                 : "r"(addr), "r"(phase)                                                                     \
                 : "memory")
#define MBARRIER_ARRIVE(addr) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(addr) : "memory")
__global__ void mbarrier_test_parity_kernel(int* out) {
    __shared__ __align__(8) unsigned long long b;
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(&b));
    int i = threadIdx.x;
    if (i == 0) {
        MBARRIER_INIT(a, 1);
        unsigned done;
        MBARRIER_TEST(done, a, 0);
        out[0] = done;
        MBARRIER_ARRIVE(a);
        do {
            MBARRIER_TEST(done, a, 0);
        } while (!done);
        out[1] = done;
    }
}
int main() {
    int host[2]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    mbarrier_test_parity_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    const int ref[] = {0, 1};
    verify::equal(host, ref);

    CUDA_CHECK(cudaFree(device));
}
