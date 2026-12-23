/* demo-meta
{
  "id": "sm80.ptx.async.cp_async_ca_zero_fill",
  "title": "4-byte cp.async zero fill",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cp.async.ca source-size"
  ],
  "variants": [],
  "knowledge_points": [
    "Source size zero suppresses the source read and writes a zero into the destination."
  ],
  "prerequisites": [
    "sm80.ptx.async.cp_async"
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

// cp.async.ca.shared.global [dst],[src],cp-size,src-size: 发起 global -> shared 异步拷贝.
// .ca 提示允许使用各级缓存 (包括 L1/L2),
// cp-size 必须为立即数 4/8/16, 指定写入 dst 的总字节数.
// src-size 指定真正从 src 拷贝的字节数 (0<=src-size<=cp-size), 剩余 cp-size-src-size 字节写为 0.
// 本例 cp-size=4, src-size=0 时写入 4 个零字节, src-size=4 时原样拷贝全部 4 字节.
// %0=dst ("r", 32 位 shared 地址), %1=src ("l", 64 位 global 地址), %2=bytes ("r", 32 位字节数).
#define CP_ASYNC_CA_ZFILL(dst, src, bytes) asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory")
// wait_all 等价于 commit_group 再 wait_group 0, 等待本线程此前所有 cp.async 完成.
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;" ::: "memory")
__global__ void cp_async_ca_zero_fill_kernel(const unsigned* in, unsigned* out) {
    __shared__ unsigned tile[32];
    int i = threadIdx.x;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(tile + i));
    // 每个 lane 的源数据在 in[i], 目的地址为 tile[i], 写入总字节数固定为 4.
    // lane:         T0  T1  T2  T3  T4  T5 ...
    // src 值:       17  18  19  20  21  22 ...
    // src-size:      0   4   0   4   0   4 ... (字节)
    // tile 结果:     0  18   0  20   0  22 ...
    CP_ASYNC_CA_ZFILL(addr, in + i, i % 2 ? 4 : 0);
    // cp.async 是异步指令, wait_all 返回后才保证本线程的 tile[i] 已写入完成.
    CP_ASYNC_WAIT_ALL();
    // 此调用等待其他 lane 也完成自己的 wait_all, 本例只读本 lane 的 tile[i], 单独 wait_all 即可保证其就绪.
    __syncwarp();
    out[i] = tile[i];
}
int main() {
    unsigned host[32]{}, *device = nullptr;
    unsigned host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i + 17;
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cp_async_ca_zero_fill_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return host[i] == (i % 2 ? unsigned(i + 17) : 0u); });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
