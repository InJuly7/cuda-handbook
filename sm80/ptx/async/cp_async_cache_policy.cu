/* demo-meta
{
  "id": "sm80.ptx.async.cp_async_cache_policy",
  "title": "cp.async with explicit L2 policy",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "createpolicy.fractional",
    "cp.async.cg.shared.global.L2::cache_hint"
  ],
  "variants": [],
  "knowledge_points": [
    "A cache-policy descriptor can be supplied to cp.async while preserving a 16-byte copy."
  ],
  "prerequisites": [
    "sm80.ptx.async.cp_async_cg"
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

// createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 policy, fraction 生成 64 位 L2 缓存策略.
// fraction=1.0 表示使用 primary eviction priority 的比例为 100%, evict_last 提示尽量晚驱逐; "=l" 为 64 位输出.
#define CREATE_L2_POLICY(policy) asm volatile("createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 %0, 1.0;" : "=l"(policy))
// cp.async.cg.shared.global.L2::cache_hint [dst],[src],16,policy 引用该策略作为缓存提示.
// "r" 为 shared 32 位地址, 两个 "l" 分别为 global 64 位地址和 64 位 policy; 提示不改变数据语义.
#define CP_ASYNC_HINT(dst, src, policy) \
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(policy) : "memory")
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;" ::: "memory")
__global__ void cp_async_cache_policy_kernel(int* out) {
    __shared__ __align__(16) int tile[128];
    int i = threadIdx.x;
    int* src = out + 128 + 4 * i;
    for (int k = 0; k < 4; ++k) src[k] = 4 * i + k + 7;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(tile + 4 * i));
    unsigned long long policy;
    // 创建 L2 eviction 优先级 hint, 将 descriptor 作为 cp.async 的额外操作数.
    CREATE_L2_POLICY(policy);
    CP_ASYNC_HINT(addr, src, policy);
    CP_ASYNC_WAIT_ALL();
    __syncwarp();
    for (int k = 0; k < 4; ++k) out[4 * i + k] = tile[4 * i + k];
}
int main() {
    int host[256]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cp_async_cache_policy_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(128, [&](int i) { return host[i] == i + 7; });

    CUDA_CHECK(cudaFree(device));
}
