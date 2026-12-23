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

// createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 policy, fraction
// 生成 64 位的 L2 缓存驱逐策略描述符, 用于后续带 .L2::cache_hint 的访存指令.
// evict_last 是主优先级 (提示尽量晚从 L2 驱逐), evict_unchanged 是次优先级 (保留原驱逐优先级).
// fractional 按 fraction 指定的概率使用主优先级, 其余访问使用次优先级.
// 本例 fraction=1.0, 即所有访问都提示 evict_last; "=l" 指定 64 位 policy 输出寄存器.
#define CREATE_L2_POLICY(policy) asm volatile("createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 %0, 1.0;" : "=l"(policy))
// cp.async.cg.shared.global.L2::cache_hint [dst],[src],16,policy: 从 global 向 shared 发起 16 字节异步拷贝.
// .cg 提示数据只在 L2 缓存 (绕过 L1), .L2::cache_hint 表示最后的 policy 操作数提供 L2 驱逐策略.
// %0=dst ("r", 32 位 shared 地址), %1=src ("l", 64 位 global 地址), %2=policy ("l", 64 位描述符).
// 这些都是缓存性能提示, 硬件可以忽略; 拷贝数据和同步语义保持不变.
#define CP_ASYNC_HINT(dst, src, policy) \
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(policy) : "memory")
// wait_all 等价于 commit_group 再 wait_group 0, 等待本线程此前所有 cp.async 完成.
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;" ::: "memory")
__global__ void cp_async_cache_policy_kernel(const int* in, int* out) {
    __shared__ __align__(16) int tile[128];
    int i = threadIdx.x;
    const int* src = in + 4 * i;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(tile + 4 * i));
    unsigned long long policy;
    // 每个 lane 复制 4 个 int (16 字节), shared tile 按 16 字节对齐, 起始地址也按 16 字节递增.
    // T0: in[0..3]=[7,8,9,10] -> tile[0..3]
    // T1: in[4..7]=[11,12,13,14] -> tile[4..7], 依次直到 T31.
    // __cvta_generic_to_shared 把通用指针转换为 PTX shared 地址, 作为拷贝的 dst 参数.
    CREATE_L2_POLICY(policy);
    CP_ASYNC_HINT(addr, src, policy);
    // wait_all 等待自己的拷贝完成, __syncwarp 让全部 lane 在此处汇合.
    CP_ASYNC_WAIT_ALL();
    __syncwarp();
    // 每个 lane 只读取自己拷入的 4 项, 此处仅 wait_all 已足以保证这些数据准备好.
    for (int k = 0; k < 4; ++k) out[4 * i + k] = tile[4 * i + k];
}
int main() {
    int host[128]{}, *device = nullptr;
    int host_in[128];
    for (int i = 0; i < 128; ++i) host_in[i] = i + 7;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cp_async_cache_policy_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(128, [&](int i) { return host[i] == i + 7; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
