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

// mbarrier.init.shared.b64 初始化一个 8 字节对齐的 shared barrier, 设置每 phase 的 arrival count.
// "r" 为 32 位 shared 地址, "n" 为立即数 count.
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
// mbarrier.arrive.expect_tx 将 pending arrival 减 1, 同时将预期事务字节数加入 tx-count.
// phase 完成须 arrival count 和 tx-count 同时归零; _ 表示丢弃 state token.
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes) : "memory")
// mbarrier.try_wait.parity 检查给定 parity 的 phase 完成状态, 可短暂挂起调用线程; selp 将谓词转换为 0/1.
// "=r" 为 32 位结果, "r" 为 shared 地址及 phase parity.
#define MBARRIER_WAIT(done, addr, phase)                                                               \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" \
                 : "=r"(done)                                                                          \
                 : "r"(addr), "r"(phase)                                                               \
                 : "memory")
// fence.proxy.async.shared::cta 建立 CTA shared 的 generic/async proxy 访问顺序, memory clobber 约束编译器重排.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// mbarrier.test_wait.parity p,[addr],phase 非阻塞查询指定 parity 的阶段是否完成, p 为谓词返回值.
// "=r" 结合 selp 将谓词转 0/1, "r" 传入 32 位 shared 地址及 phase parity.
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
        // 首次查询 phase 0 时仍有一次 pending arrival, 故返回 0; arrive 后再查询应返回 1.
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
