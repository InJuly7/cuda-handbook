/* demo-meta
{
  "id": "sm80.ptx.async.cp_async",
  "title": "cp.async",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_80",
  "learned": true,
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

// cp.async.ca.shared.global.L2::128B [dst], [src], bytes: 异步从 GMem 拷贝到 SMem.
// dst 为 32 位 shared 字节地址, src 为 64 位 global 字节地址.
// PTX 的第三个操作数 bytes 为每个线程单条指令实际拷贝的字节数, .ca 只允许编译期常量 4, 8, 16.
// .ca 要求源地址和目标地址均按 bytes 字节对齐.
// hint (performance hint, 性能提示): 向硬件提供性能优化建议, 硬件可以根据实际情况决定是否采纳.
// 即使硬件忽略 hint, 拷贝的字节数, 结果及同步语义也必须保持一致.
// .ca (cache at all levels) 是缓存策略 hint, 表示允许 L1 和 L2 缓存.
// .L2::128B 是 L2 预取大小 hint, 可选 64B, 128B, 256B.
// 每条 .ca 指令实际拷贝到 shared memory 的大小为 4, 8 或 16 字节, 由第三个操作数 bytes 指定.
#define CP_ASYNC_CA(dst, src, bytes) asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], %2;" ::"r"(dst), "l"(src), "n"(bytes) : "memory")

// commit_group: 将当前线程此前发起但尚未提交的 cp.async 归入一个 group, 无参数.
#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;" ::: "memory")

// wait_group(n): 最多允许最近的 n 个已提交 group 尚未完成, 更早的 group 必须完成.
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;" ::"n"(n) : "memory")

__global__ void cp_async_kernel(const int* input, int* output) {
    // int 默认按 4 字节对齐, __align__(16) 强制 tile 数组的起始地址按 16 字节对齐.
    __shared__ __align__(16) int tile[32];
    unsigned offset = threadIdx.x;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(tile + offset));
    // 每个 lane 拷贝 1 个 int (4 字节), 无需中间数据寄存器, 发起后可继续执行其他指令.
    CP_ASYNC_CA(address, input + offset, 4);
    CP_ASYNC_COMMIT_GROUP();
    // n = 0 表示等待当前线程的所有已提交 group 完成, 此时本线程可读取其拷贝的数据.
    CP_ASYNC_WAIT_GROUP(0);
    // 各 lane 等待自己的拷贝完成后同步 warp, 使整个 tile 可供 warp 内线程使用.
    __syncwarp();
    // 每个 lane 将自己拷贝到 shared memory 的一个 int 写回 global memory.
    output[offset] = tile[offset];
}
int main() {
    int host[32], result[32]{};
    for (int i = 0; i < 32; ++i) host[i] = 2 * i + 1;
    int *input = nullptr, *output = nullptr;
    CUDA_CHECK(cudaMalloc(&input, sizeof(host)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, host, sizeof(host), cudaMemcpyHostToDevice));
    cp_async_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, host);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
