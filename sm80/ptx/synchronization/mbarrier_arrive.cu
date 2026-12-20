/* demo-meta
{
  "id": "sm80.ptx.synchronization.mbarrier_arrive",
  "title": "mbarrier arrival and state",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "mbarrier.init",
    "mbarrier.arrive",
    "mbarrier.test_wait",
    "mbarrier.inval"
  ],
  "variants": [
    "mbarrier.init.shared.b64",
    "mbarrier.arrive.shared.b64",
    "mbarrier.test_wait.shared.b64"
  ],
  "knowledge_points": [
    "One arrival per lane completes the phase; test_wait on the state waits for all shared writes."
  ],
  "prerequisites": [
    "sm80.ptx.synchronization.bar_sync",
    "sm80.cuda.memory.cvta_generic_to_shared"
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

#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
#define MBARRIER_ARRIVE(state, addr) asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(addr) : "memory")
#define MBARRIER_TEST_WAIT(done, addr, state)                        \
    asm volatile(                                                    \
        "{ .reg .pred p; mbarrier.test_wait.shared.b64 p, [%1], %2;" \
        " selp.u32 %0, 1, 0, p; }"                                   \
        : "=r"(done)                                                 \
        : "r"(addr), "l"(state)                                      \
        : "memory")
#define MBARRIER_INVAL(addr) asm volatile("mbarrier.inval.shared.b64 [%0];" ::"r"(addr) : "memory")

__global__ void mbarrier_arrive_kernel(int* out) {
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ int shared[32];
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    // 初始化 shared memory 中的 barrier, 期望到达次数为 32.
    if (threadIdx.x == 0) MBARRIER_INIT(address, 32);
    __syncwarp();
    shared[threadIdx.x] = threadIdx.x + 1;
    unsigned long long state;
    // 每次 arrive 减少当前 phase 的到达计数, 并返回 state token.
    MBARRIER_ARRIVE(state, address);
    unsigned done;
    do {
        // 使用 arrive 返回的 token 检查对应 phase 是否完成, 然后读取其他 lane 的数据.
        MBARRIER_TEST_WAIT(done, address, state);
    } while (!done);
    out[threadIdx.x] = shared[threadIdx.x ^ 1];
    __syncwarp();
    if (threadIdx.x == 0) MBARRIER_INVAL(address);
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    mbarrier_arrive_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i ^ 1) + 1; });
    CUDA_CHECK(cudaFree(device));
}
